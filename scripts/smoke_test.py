#!/usr/bin/env python3
"""Smoke test: imports, forward/backward passes and the exact identities. CPU, ~10 s, no data.

    python scripts/smoke_test.py

Checks
  1. every public module imports (Triton is optional);
  2. the TG layers run forward, and ResMLP-TG / ResNet-TG run forward + backward;
  3. the identities behind the conversions hold numerically:
     SiLU and ReLU equal their K=2 TG instances, Sigmoid/Tanh gates convert exactly,
     and softmax(z)_i = sigmoid(z_i - LSE(z_{-i})) (Eq. 11).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FAIL = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAIL.append(name)


def main() -> int:
    import torch
    torch.manual_seed(0)

    print("imports")
    from tg import KBranchLinear, KBranchConv2d, TGLActivation, TGLSigmoid, TGLTanh, TGK2  # noqa: F401
    import kernels.triton as kt
    from models.resmlp_tgl import ResMLP_TGL
    from models.resnet_tgl import resnet_tgl
    from conversion.tglizer import TGLizer
    print(f"  tg, kernels (Triton available: {kt.HAS_TRITON}), models, conversion")

    print("forward / backward")
    x = torch.randn(4, 8)
    check("KBranchLinear K=2, K=3", KBranchLinear(8, 4, K=2)(x).shape == (4, 4)
          and KBranchLinear(8, 4, K=3)(x).shape == (4, 4))
    check("KBranchConv2d K=2", KBranchConv2d(3, 8, kernel_size=3, padding=1, K=2)(torch.randn(2, 3, 16, 16)).shape
          == (2, 8, 16, 16))
    for name, net in (("ResMLP_TG K=2", ResMLP_TGL(K=2)), ("ResNet-20 TG K=2", resnet_tgl(20, K=2))):
        inp = torch.randn(2, 3, 32, 32, requires_grad=True)
        net(inp).sum().backward()
        check(name, inp.grad is not None, f"{sum(p.numel() for p in net.parameters()):,} params")

    print("exact identities")
    z = torch.randn(64, 256, dtype=torch.float64) * 4
    silu = TGK2(num_features=256, init_mode="silu").double()
    check("SiLU == TG K=2", torch.allclose(silu(z), torch.nn.functional.silu(z), atol=1e-12))
    relu = TGLActivation(K=2, init_activation="relu", mode="hard", theta_trainable=False, tau_trainable=False)
    check("ReLU == TG K=2 (hard gate)", torch.allclose(relu(z.float()), torch.relu(z.float())))
    from tg.softmax import lse_theta_softmax
    err = (lse_theta_softmax(z, dim=-1) - torch.softmax(z, dim=-1)).abs().max().item()
    check("softmax == sigmoid(z_i - LSE(z_-i))", err < 1e-12, f"max |diff| = {err:.1e}")
    rnn = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Sigmoid(), torch.nn.Linear(8, 8), torch.nn.Tanh()).eval()
    conv = TGLizer(mode="auto", verbose=False).convert(rnn, verify=False).model.eval()
    with torch.no_grad():
        d = (rnn(x) - conv(x)).abs().max().item()
    check("Sigmoid / Tanh gates convert exactly", d < 1e-6, f"max |diff| = {d:.1e}")

    print("\nALL CHECKS PASS" if not FAIL else f"\nFAILED: {', '.join(FAIL)}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
