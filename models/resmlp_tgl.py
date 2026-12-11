"""
ResMLP_TGL - ResMLP with true TGL (K-branch linear layers).

This implements the correct TGL formulation where each linear layer
becomes a KBranchLinear with K separate weight matrices and per-element gating.

Key differences from the incorrect implementation:
- OLD (wrong): Replace ReLU with TGLActivation (scalar scales only)
- NEW (correct): Replace Linear with KBranchLinear (K weight matrices)

Parameter scaling:
- Baseline ResMLP: ~322K params
- K=2 TGL: ~618K params (+92%)
- K=3 TGL: ~914K params (+184%)
"""

import torch
from torch import nn

from .utils import Affine, AvgPool, ModifiedBatchNorm1d
from tg.linear import KBranchLinear


class CrossPatchSublayer_TGL(nn.Module):
    """CrossPatchSublayer - unchanged from original (no activation here)"""

    def __init__(self, in_patches, in_channels, layerscale_init=0.1):
        super().__init__()

        self.affine_1 = ModifiedBatchNorm1d(in_channels)
        self.affine_2 = Affine(in_channels, alpha_init=layerscale_init)

        # This is just a linear across patches, no activation
        self.layers = nn.Linear(in_patches, in_patches)

        self.res_affine = None

    def forward(self, x):
        if not hasattr(self, 'res_affine') or self.res_affine is None:
            x_res = x
        else:
            x_res = self.res_affine(x)

        x = self.affine_1(x).transpose(1, 2)
        x = self.layers(x).transpose(1, 2)
        x = self.affine_2(x)

        x = x + x_res
        return x


class CrossChannelSublayer_TGL(nn.Module):
    """
    CrossChannelSublayer with BOTH linear layers replaced by KBranchLinear.

    Original structure:
        Linear(in_ch, hidden) -> ReLU -> Linear(hidden, in_ch)

    TGL structure:
        KBranchLinear(in_ch, hidden, K) -> KBranchLinear(hidden, in_ch, K)

    Note: No separate ReLU needed - the gating in KBranchLinear provides
    the nonlinearity (per-element soft gating based on input values).
    """

    def __init__(
        self,
        in_patches: int,
        in_channels: int,
        layerscale_init: float = 0.1,
        hidden_factor: float = 4.0,
        K: int = 2,
        trainable_theta: bool = True,
        trainable_tau: bool = True,
        tau_init: float = 1.0,
        per_connection: bool = False,
        per_weight: bool = False,
    ):
        super().__init__()

        self.affine_1 = ModifiedBatchNorm1d(in_channels)
        self.affine_2 = Affine(in_channels, alpha_init=layerscale_init)

        h = int(in_channels * hidden_factor)

        # BOTH linear layers become KBranchLinear
        self.layers = nn.Sequential(
            KBranchLinear(
                in_channels, h, K=K,
                trainable_theta=trainable_theta,
                trainable_tau=trainable_tau,
                tau_init=tau_init,
                per_connection=per_connection,
                per_weight=per_weight,
            ),
            KBranchLinear(
                h, in_channels, K=K,
                trainable_theta=trainable_theta,
                trainable_tau=trainable_tau,
                tau_init=tau_init,
                per_connection=per_connection,
                per_weight=per_weight,
            ),
        )

        self.res_affine = None

    def forward(self, x):
        if not hasattr(self, 'res_affine') or self.res_affine is None:
            x_res = x
        else:
            x_res = self.res_affine(x)

        x = self.affine_1(x)
        x = self.layers(x)
        x = self.affine_2(x)

        x = x + x_res
        return x


class ResMlpBlock_TGL(nn.Module):
    """ResMLP block with TGL in the CrossChannelSublayer"""

    def __init__(
        self,
        in_patches: int,
        in_channels: int,
        hidden_factor: float = 4.0,
        K: int = 2,
        trainable_theta: bool = True,
        trainable_tau: bool = True,
        tau_init: float = 1.0,
        per_connection: bool = False,
        per_weight: bool = False,
    ):
        super().__init__()

        self.layers = nn.Sequential(
            CrossPatchSublayer_TGL(in_patches, in_channels),
            CrossChannelSublayer_TGL(
                in_patches, in_channels,
                hidden_factor=hidden_factor,
                K=K,
                trainable_theta=trainable_theta,
                trainable_tau=trainable_tau,
                tau_init=tau_init,
                per_connection=per_connection,
                per_weight=per_weight,
            )
        )

    def forward(self, x):
        return self.layers(x)


class ResMLP_TGL(nn.Module):
    """
    ResMLP with true TGL (K separate weight branches per linear layer).

    This is the correct TGL implementation that uses KBranchLinear
    with K separate weight matrices instead of just scalar scales.

    Args:
        in_channels: Input image channels (3 for RGB)
        out_channels: Output classes (10 for CIFAR-10)
        img_size: Image size (32 for CIFAR)
        patch_size: Patch size (4 for CIFAR)
        embed_dim: Embedding dimension (96 default)
        hidden_factor: MLP expansion factor (4.0 default)
        nlayers: Number of ResMLP blocks (4 default)
        K: Number of TGL branches (2, 3, or 4)
        trainable_theta: Whether thresholds are learnable
        trainable_tau: Whether temperature is learnable
        tau_init: Initial temperature value
        per_connection: Per-input θ,τ
        per_weight: Per-weight θ,τ (KAN-like)
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 10,
        img_size: int = 32,
        patch_size: int = 4,
        embed_dim: int = 96,
        hidden_factor: float = 4.0,
        nlayers: int = 4,
        K: int = 2,
        trainable_theta: bool = True,
        trainable_tau: bool = True,
        tau_init: float = 1.0,
        per_connection: bool = False,
        per_weight: bool = False,
    ):
        super().__init__()

        self.patch = img_size // patch_size
        self.patch_size = patch_size
        self.K = K
        self.per_connection = per_connection
        self.per_weight = per_weight

        f = (self.patch_size) ** 2 * in_channels
        d = self.patch ** 2

        self.embed_linear = nn.Linear(f, embed_dim)

        # Use TGL blocks
        layers = [
            ResMlpBlock_TGL(
                d, embed_dim,
                hidden_factor=hidden_factor,
                K=K,
                trainable_theta=trainable_theta,
                trainable_tau=trainable_tau,
                tau_init=tau_init,
                per_connection=per_connection,
                per_weight=per_weight,
            )
            for _ in range(nlayers)
        ]
        self.layers = nn.Sequential(*layers)

        self.affine = ModifiedBatchNorm1d(embed_dim)
        self.pool = AvgPool(1, d)
        self.classifier = nn.Linear(embed_dim, out_channels)

    def patch_gen(self, x):
        out = x.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size)
        out = out.permute(0, 2, 3, 4, 5, 1)
        out = out.reshape(x.size(0), self.patch ** 2, -1).contiguous()
        return out

    def forward(self, x, early_exit_after_block=None):
        batch_size = x.shape[0]
        x = self.patch_gen(x)
        x = self.embed_linear(x)

        if early_exit_after_block is not None:
            for i in range(early_exit_after_block):
                x = self.layers[i](x)
            return x

        x = self.layers(x)
        x = self.affine(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


def count_resmlp_params(model: nn.Module) -> dict:
    """Count parameters in ResMLP model with breakdown"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Count KBranchLinear params
    kbranch_params = 0
    kbranch_count = 0
    for m in model.modules():
        if isinstance(m, KBranchLinear):
            kbranch_count += 1
            kbranch_params += sum(p.numel() for p in m.parameters())

    return {
        'total': total,
        'trainable': trainable,
        'kbranch_count': kbranch_count,
        'kbranch_params': kbranch_params,
    }


if __name__ == '__main__':
    print("=" * 60)
    print("ResMLP_TGL Test")
    print("=" * 60)

    # Test baseline params (for comparison)
    from models.resmlp import ResMLP

    baseline = ResMLP(
        in_channels=3, out_channels=10, img_size=32, patch_size=4,
        embed_dim=96, hidden_factor=4.0, nlayers=4
    )
    baseline_params = sum(p.numel() for p in baseline.parameters())
    print(f"\nBaseline ResMLP: {baseline_params:,} params")

    # Test K=2
    model_k2 = ResMLP_TGL(
        in_channels=3, out_channels=10, img_size=32, patch_size=4,
        embed_dim=96, hidden_factor=4.0, nlayers=4, K=2
    )
    stats_k2 = count_resmlp_params(model_k2)
    print(f"\nK=2 TGL: {stats_k2['total']:,} params")
    print(f"  KBranchLinear layers: {stats_k2['kbranch_count']}")
    print(f"  KBranchLinear params: {stats_k2['kbranch_params']:,}")
    print(f"  Ratio to baseline: {stats_k2['total'] / baseline_params:.2f}x")

    # Test K=3
    model_k3 = ResMLP_TGL(
        in_channels=3, out_channels=10, img_size=32, patch_size=4,
        embed_dim=96, hidden_factor=4.0, nlayers=4, K=3
    )
    stats_k3 = count_resmlp_params(model_k3)
    print(f"\nK=3 TGL: {stats_k3['total']:,} params")
    print(f"  KBranchLinear layers: {stats_k3['kbranch_count']}")
    print(f"  KBranchLinear params: {stats_k3['kbranch_params']:,}")
    print(f"  Ratio to baseline: {stats_k3['total'] / baseline_params:.2f}x")

    # Test K=4
    model_k4 = ResMLP_TGL(
        in_channels=3, out_channels=10, img_size=32, patch_size=4,
        embed_dim=96, hidden_factor=4.0, nlayers=4, K=4
    )
    stats_k4 = count_resmlp_params(model_k4)
    print(f"\nK=4 TGL: {stats_k4['total']:,} params")
    print(f"  KBranchLinear layers: {stats_k4['kbranch_count']}")
    print(f"  KBranchLinear params: {stats_k4['kbranch_params']:,}")
    print(f"  Ratio to baseline: {stats_k4['total'] / baseline_params:.2f}x")

    # Test forward pass
    print("\nForward pass test:")
    x = torch.randn(4, 3, 32, 32)
    y = model_k2(x)
    print(f"  Input: {x.shape}")
    print(f"  Output: {y.shape}")
    assert y.shape == (4, 10), f"Expected (4, 10), got {y.shape}"

    # Verify param scaling
    print(f"\nParam scaling verification:")
    print(f"  K=3/K=2: {stats_k3['total'] / stats_k2['total']:.2f}x")
    print(f"  K=4/K=2: {stats_k4['total'] / stats_k2['total']:.2f}x")

    print("\n✓ All ResMLP_TGL tests passed")
