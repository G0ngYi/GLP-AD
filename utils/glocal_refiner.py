"""
Per-layer Glocal Refiner modules with learnable prototypes and prototype update.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .prototype_update import PrototypeUpdate


def validate_glocal_config(glocal_layers, glocal_dims, input_dim=1024, max_layer=24):
    if not glocal_layers:
        raise ValueError("glocal_layers must not be empty")
    if len(glocal_dims) < 2:
        raise ValueError("glocal_dims must contain at least input and output dimensions")
    if glocal_dims[0] != input_dim:
        raise ValueError(f"glocal_dims[0] must be {input_dim}, got {glocal_dims[0]}")
    for layer in glocal_layers:
        if layer < 1 or layer > max_layer:
            raise ValueError(f"Glocal Refiner layer index must be in [1, {max_layer}], got {layer}")


class FlexibleMLP(nn.Module):
    def __init__(self, dims, dropout=0.1):
        super().__init__()
        if len(dims) < 2:
            raise ValueError("dims must contain at least input and output sizes")

        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))
            else:
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        return self.net(x)


class LayerGlocalRefiner(nn.Module):
    """Single-layer Glocal Refiner: MLP transform + per-layer prototypes + prototype update."""

    def __init__(self, glocal_dims, dropout=0.1):
        super().__init__()
        self.mlp = FlexibleMLP(glocal_dims, dropout=dropout)
        output_dim = glocal_dims[-1]
        scale = output_dim ** -0.5
        self.global_prototype = nn.Parameter(scale * torch.randn(output_dim) * 0.1)
        self.local_prototype = nn.Parameter(scale * torch.randn(output_dim) * 0.1)

    def _score_from_prototypes(self, transformed, local_proto, global_proto):
        local_sim = torch.einsum('bnd,bnd->bn', transformed, local_proto)
        global_sim = torch.einsum('bnd,bnd->bn', transformed, global_proto)
        return local_sim - global_sim

    def forward(self, patch_tokens, cls_token, image_size, update=None):
        transformed = self.mlp(patch_tokens)
        transformed = F.normalize(transformed, dim=-1, eps=1e-8)

        if update is None:
            local_proto = F.normalize(
                self.local_prototype.view(1, 1, -1), dim=-1, eps=1e-8,
            ).expand_as(transformed)
            global_proto = F.normalize(
                self.global_prototype.view(1, 1, -1), dim=-1, eps=1e-8,
            ).expand_as(transformed)
            anomaly_score = self._score_from_prototypes(
                transformed, local_proto, global_proto,
            )
        else:
            cls_mu = F.normalize(self.mlp(cls_token), dim=-1, eps=1e-8)
            global_proto, local_proto = update(
                self.global_prototype,
                self.local_prototype,
                transformed,
                cls_mu,
            )
            anomaly_score = self._score_from_prototypes(
                transformed, local_proto, global_proto,
            )

        batch_size = anomaly_score.shape[0]
        patch_side = int(np.sqrt(anomaly_score.shape[1]))
        anomaly_map = anomaly_score.reshape(batch_size, patch_side, patch_side)
        anomaly_map = F.interpolate(
            anomaly_map.unsqueeze(1),
            size=(image_size, image_size),
            mode='bilinear',
            align_corners=False,
        ).squeeze(1)
        return anomaly_map

    def contrastive_loss(self, margin=0.5):
        global_proto = F.normalize(self.global_prototype.unsqueeze(0), dim=1, eps=1e-8)
        local_proto = F.normalize(self.local_prototype.unsqueeze(0), dim=1, eps=1e-8)
        similarity = F.cosine_similarity(local_proto, global_proto, dim=1)
        return torch.clamp(similarity + margin, min=0).mean()


class MultiLayerGlocalRefiner(nn.Module):
    def __init__(
        self,
        glocal_layers,
        glocal_dims,
        dropout=0.1,
        update_eps_global_init=0.1,
        update_eps_local_init=0.1,
        update_use_projection=True,
        update_use_eps_global=True,
        update_use_eps_local=True,
        use_learnable_layer_fusion=False,
        use_update=True,
    ):
        super().__init__()
        self.glocal_layers = list(glocal_layers)
        self.glocal_dims = list(glocal_dims)
        self.use_update = use_update
        self.use_learnable_layer_fusion = use_learnable_layer_fusion
        if use_learnable_layer_fusion:
            self.layer_fusion_logits = nn.Parameter(torch.zeros(len(self.glocal_layers)))

        self.layers = nn.ModuleDict({
            f'layer_{layer_id}': LayerGlocalRefiner(glocal_dims, dropout=dropout)
            for layer_id in self.glocal_layers
        })
        self.updaters = None
        if use_update:
            output_dim = glocal_dims[-1]
            update_kwargs = dict(
                embed_dim=output_dim,
                eps_global_init=update_eps_global_init,
                eps_local_init=update_eps_local_init,
                use_projection=update_use_projection,
                use_eps_global=update_use_eps_global,
                use_eps_local=update_use_eps_local,
            )
            self.updaters = nn.ModuleDict({
                f'layer_{layer_id}': PrototypeUpdate(**update_kwargs)
                for layer_id in self.glocal_layers
            })

    def layer_fusion_weights(self):
        num_layers = len(self.glocal_layers)
        if self.use_learnable_layer_fusion:
            return F.softmax(self.layer_fusion_logits, dim=0) * num_layers
        device = next(self.parameters()).device
        return torch.ones(num_layers, device=device)

    def fuse_anomaly_maps(self, anomaly_maps_list):
        if not anomaly_maps_list:
            raise ValueError("anomaly_maps_list must not be empty")
        stacked = torch.stack(anomaly_maps_list)
        weights = self.layer_fusion_weights().to(device=stacked.device, dtype=stacked.dtype)
        weight_tensor = weights.view(-1, 1, 1, 1)
        return (stacked * weight_tensor).sum(dim=0)

    def forward(self, patch_tokens_by_layer, cls_tokens_by_layer, image_size):
        anomaly_maps = []
        for layer_id in self.glocal_layers:
            patch_tokens = patch_tokens_by_layer[layer_id]
            cls_token = cls_tokens_by_layer[layer_id]
            layer = self.layers[f'layer_{layer_id}']
            update = (
                self.updaters[f'layer_{layer_id}']
                if self.updaters is not None else None
            )
            anomaly_map = layer(patch_tokens, cls_token, image_size, update)
            anomaly_maps.append(anomaly_map)
        return anomaly_maps

    def contrastive_loss(self, margin=0.5):
        if not self.glocal_layers:
            return torch.tensor(0.0)
        losses = [
            self.layers[f'layer_{layer_id}'].contrastive_loss(margin)
            for layer_id in self.glocal_layers
        ]
        return sum(losses) / len(losses)


def build_multilayer_glocal(
    glocal_layers,
    glocal_dims,
    input_dim=1024,
    dropout=0.1,
    update_eps_global_init=0.1,
    update_eps_local_init=0.1,
    update_use_projection=True,
    update_use_eps_global=True,
    update_use_eps_local=True,
    use_learnable_layer_fusion=False,
    use_update=True,
):
    validate_glocal_config(glocal_layers, glocal_dims, input_dim=input_dim)
    return MultiLayerGlocalRefiner(
        glocal_layers,
        glocal_dims,
        dropout=dropout,
        update_eps_global_init=update_eps_global_init,
        update_eps_local_init=update_eps_local_init,
        update_use_projection=update_use_projection,
        update_use_eps_global=update_use_eps_global,
        update_use_eps_local=update_use_eps_local,
        use_learnable_layer_fusion=use_learnable_layer_fusion,
        use_update=use_update,
    )
