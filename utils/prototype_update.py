"""Prototype update for Glocal Refiner — updates global/local prototypes using CLS token and patch residual information."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_linear(linear):
    nn.init.xavier_uniform_(linear.weight)
    nn.init.zeros_(linear.bias)


class PrototypeUpdate(nn.Module):
    """Per-layer prototype update: global prototype from CLS context, local prototype from patch residual.

    c = normalize(MLP(cls_token))       — global context center (Eq. 2)
    δ = T - c                           — per-patch residual from global center (Eq. 3)
    p̃_g = normalize(p_g + ε_g * W_g(c)) (Eq. 4–5: Global Prototype Update)
    p̃_l = normalize(p_l + ε_l * W_l(δ)) (Eq. 4–5: Local Prototype Update)
    """

    def __init__(
        self,
        embed_dim,
        eps_global_init=0.1,
        eps_local_init=0.1,
        use_projection=True,
        use_eps_global=True,
        use_eps_local=True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.use_projection = use_projection
        self.use_eps_global = use_eps_global
        self.use_eps_local = use_eps_local

        if use_projection:
            self.global_projection = nn.Linear(embed_dim, embed_dim)
            self.local_projection = nn.Linear(embed_dim, embed_dim)
            _init_linear(self.global_projection)
            _init_linear(self.local_projection)
        else:
            self.global_projection = None
            self.local_projection = None

        self.eps_global = (
            nn.Parameter(torch.ones(1) * eps_global_init) if use_eps_global else None
        )
        self.eps_local = (
            nn.Parameter(torch.ones(1) * eps_local_init) if use_eps_local else None
        )

    def _update(self, base_proto, features, projection, eps):
        delta_feat = projection(features) if projection is not None else features
        if eps is not None:
            delta_feat = eps * delta_feat
        updated = base_proto.view(1, 1, -1) + delta_feat
        return F.normalize(updated, dim=-1, eps=1e-8)

    def forward(self, global_proto, local_proto, transformed, cls_mu):
        """Update prototypes using CLS-based context center and patch residuals.

        Args:
            global_proto:  [D] learnable global prototype (p_g in paper)
            local_proto:   [D] learnable local prototype (p_l in paper)
            transformed:   [B,N,D] L2-normalized Glocal Refiner MLP output (patch tokens)
            cls_mu:        [B,D] L2-normalized Glocal Refiner MLP output (CLS token)

        Returns:
            global_enhanced: [B,N,D] updated global prototype (p̃_g)
            local_enhanced:  [B,N,D] updated local prototype (p̃_l)
        """
        center_expanded = cls_mu.unsqueeze(1).expand_as(transformed)

        delta = transformed - center_expanded

        global_enhanced = self._update(
            global_proto, center_expanded, self.global_projection, self.eps_global,
        )
        local_enhanced = self._update(
            local_proto, delta, self.local_projection, self.eps_local,
        )
        return global_enhanced, local_enhanced
