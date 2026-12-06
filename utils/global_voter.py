"""
GlobalVoter — CLS-token-based sample-level anomaly classifier.

Fully independent from the Glocal Refiner pipeline. Attaches per-layer mapper + learnable
prototypes on top of selected ViT CLS tokens.  Uses cosine similarity scoring:
logits = [n_sim/τ, a_sim/τ] → softmax → anomaly probability.

Mapper variants (controlled by ``mapper_dims``):
    None / []   → Identity (output_dim = input_dim = 1024)
    [D]         → Linear(input_dim → D)
    [D1, D2, …] → FlexibleMLP([input_dim, D1, D2, …])

Optional multi-layer fusion with independent freeze/unfreeze schedule.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .glocal_refiner import FlexibleMLP


class GlobalVoter(nn.Module):
    """Multi-layer CLS classification voter (cosine similarity scoring).

    Parameters
    ----------
    voter_layers : list[int]
        ViT layer indices from which CLS tokens are taken (default [24]).
    input_dim : int
        Dimensionality of the CLS token (1024 for ViT-L/14).
    mapper_dims : list[int] or None
        Mapper architecture.  ``None`` or ``[]`` = identity (output_dim=input_dim).
        ``[D]`` = single Linear.  ``[D1, D2, …]`` = FlexibleMLP.
    dropout : float
        Dropout rate for FlexibleMLP (only when mapper_dims has ≥3 entries).
    use_learnable_layer_fusion : bool
        If True, learn per-layer scalar fusion weights via softmax(logits)*L.
    temperature : float
        Temperature τ for cosine similarity logits.
    """

    def __init__(
        self,
        voter_layers=(24,),
        input_dim=1024,
        mapper_dims=None,
        dropout=0.1,
        use_learnable_layer_fusion=False,
        temperature=1.0,
    ):
        super().__init__()
        self.voter_layers = list(voter_layers)
        self.input_dim = input_dim
        self.use_learnable_layer_fusion = use_learnable_layer_fusion
        self.temperature = temperature

        if mapper_dims is None or len(mapper_dims) == 0:
            self.mapper_type = "identity"
            self.mapper_dims = None
            output_dim = input_dim
        elif len(mapper_dims) == 1:
            self.mapper_type = "linear"
            self.mapper_dims = list(mapper_dims)
            output_dim = mapper_dims[0]
        else:
            self.mapper_type = "mlp"
            self.mapper_dims = list(mapper_dims)
            output_dim = mapper_dims[-1]

        self.output_dim = output_dim

        if self.mapper_type == "identity":
            self.mappers = None
        elif self.mapper_type == "linear":
            self.mappers = nn.ModuleDict({
                f'layer_{layer_id}': nn.Linear(input_dim, output_dim)
                for layer_id in self.voter_layers
            })
            self._init_linears()
        else:
            full_dims = [input_dim] + self.mapper_dims
            self.mappers = nn.ModuleDict({
                f'layer_{layer_id}': FlexibleMLP(full_dims, dropout=dropout)
                for layer_id in self.voter_layers
            })

        scale = output_dim ** -0.5
        self.prototypes = nn.ModuleDict({
            f'layer_{layer_id}': self._make_prototype_pair(output_dim, scale)
            for layer_id in self.voter_layers
        })

        if use_learnable_layer_fusion:
            self.layer_fusion_logits = nn.Parameter(
                torch.zeros(len(self.voter_layers))
            )

    @staticmethod
    def _make_prototype_pair(dim, scale):
        """Create a lightweight Module holding one n/a prototype pair."""
        pair = nn.Module()
        pair.register_parameter(
            "normal_prototype",
            nn.Parameter(scale * torch.randn(dim) * 0.1),
        )
        pair.register_parameter(
            "anomaly_prototype",
            nn.Parameter(scale * torch.randn(dim) * 0.1),
        )
        return pair

    def _init_linears(self):
        for module in self.mappers.values():
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)


    def layer_fusion_weights(self):
        """Return per-layer fusion weights [L]."""
        num_layers = len(self.voter_layers)
        if self.use_learnable_layer_fusion:
            return F.softmax(self.layer_fusion_logits, dim=0) * num_layers
        if num_layers == 1:
            return torch.ones(1, device=self._device())
        device = self._device()
        return torch.ones(num_layers, device=device)

    def fuse_scores(self, per_layer_scores):
        """Weighted sum of per-layer logits.

        Parameters
        ----------
        per_layer_scores : list[Tensor]
            List of [B, 2] classification logits.

        Returns
        -------
        Tensor [B, 2]
        """
        if not per_layer_scores:
            raise ValueError("per_layer_scores must not be empty")
        stacked = torch.stack(per_layer_scores, dim=0)
        weights = self.layer_fusion_weights().to(
            device=stacked.device, dtype=stacked.dtype
        )
        weight_tensor = weights.view(weights.shape[0], 1, 1)
        return (stacked * weight_tensor).sum(dim=0)


    def forward(self, cls_tokens_by_layer):
        """Compute per-layer and fused classification logits.

        Parameters
        ----------
        cls_tokens_by_layer : dict[int, Tensor]
            {layer_id: [B, input_dim]} CLS tokens.

        Returns
        -------
        per_layer_scores : list[Tensor[B, 2]]
            Per-layer classification logits.
        fused_score : Tensor[B, 2]
            Fused classification logits.
        """
        per_layer_scores = []
        tau = self.temperature

        for layer_id in self.voter_layers:
            cls_token = cls_tokens_by_layer[layer_id]

            if self.mapper_type == "identity":
                feat = cls_token
            else:
                feat = self.mappers[f'layer_{layer_id}'](cls_token)

            feat = F.normalize(feat, dim=-1, eps=1e-8)

            proto_pair = self.prototypes[f'layer_{layer_id}']
            n_proto = F.normalize(
                proto_pair.normal_prototype.view(1, -1), dim=-1, eps=1e-8,
            )
            a_proto = F.normalize(
                proto_pair.anomaly_prototype.view(1, -1), dim=-1, eps=1e-8,
            )

            n_sim = (feat * n_proto).sum(dim=-1)
            a_sim = (feat * a_proto).sum(dim=-1)
            logits = torch.stack([n_sim, a_sim], dim=-1) / tau

            per_layer_scores.append(logits)

        if len(self.voter_layers) > 1:
            fused_score = self.fuse_scores(per_layer_scores)
        else:
            fused_score = per_layer_scores[0]

        return per_layer_scores, fused_score


    def _device(self):
        """Return the device of the first parameter."""
        for proto in self.prototypes.values():
            return proto.normal_prototype.device
        return next(self.parameters()).device

    def anomaly_probability(self, fused_score):
        """Convert fused classification logits to anomaly probability [B]."""
        return torch.softmax(fused_score, dim=-1)[:, 1]


def build_global_voter(
    voter_layers=(24,),
    input_dim=1024,
    mapper_dims=None,
    dropout=0.1,
    use_learnable_layer_fusion=False,
    temperature=1.0,
):
    """Build a GlobalVoter with validated config."""
    if not voter_layers:
        raise ValueError("voter_layers must not be empty")
    for layer in voter_layers:
        if layer < 1 or layer > 24:
            raise ValueError(f"Global Voter layer index must be in [1, 24], got {layer}")
    return GlobalVoter(
        voter_layers=list(voter_layers),
        input_dim=input_dim,
        mapper_dims=mapper_dims,
        dropout=dropout,
        use_learnable_layer_fusion=use_learnable_layer_fusion,
        temperature=temperature,
    )
