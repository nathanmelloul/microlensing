"""Stress test for the intermittent attention-softmax NaN on the gfx1010 (RX 5700 XT) ROCm build.

Repeats the detector's attention softmax (rows of 265 keys with -inf padding) many times on the
GPU against one CPU reference and counts bad calls, for:

  fused      torch.softmax: the kernel the stock attention uses (expected to fault)
  sentinel   the same kernel writing into a buffer pre-filled with 7.0; a 7.0 left in the output
             means the kernel skipped elements (a launch / warp-size bug), NaN means it computed
             garbage (hardware, driver or compiler hazard)
  decomposed max/exp/sum/div softmax used by the patched EncoderLayer (should be 0)
  layer      one patched encoder layer, forward + backward, vs the same layer on the CPU

A call is "bad" if any output is non-finite OR differs from the CPU reference by more than --tol
(silent wrong values count too, not just NaN).

    python scripts/gpu_softmax_diag.py                  # 3000 repeats each
    python scripts/gpu_softmax_diag.py --repeats 20000  # tighter bound on the decomposed path
    AMD_SERIALIZE_KERNEL=3 python scripts/gpu_softmax_diag.py   # faults gone => a race, not math
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from romanlens.models.transformer import EncoderLayer, decomposed_softmax  # noqa: E402


def env_report(dev):
    p = torch.cuda.get_device_properties(dev)
    cwsr = Path("/sys/module/amdgpu/parameters/cwsr_enable")
    print(f"torch {torch.__version__}  hip {torch.version.hip}  kernel {platform.release()}")
    print(f"device {p.name}  arch {getattr(p, 'gcnArchName', '?')}  "
          f"warp_size {getattr(p, 'warp_size', '?')} (gfx1010 must be 32)")
    print(f"amdgpu cwsr_enable={cwsr.read_text().strip() if cwsr.exists() else '?'}  " + "  ".join(
        f"{k}={os.environ.get(k, '-')}" for k in
        ("HSA_OVERRIDE_GFX_VERSION", "HSA_ENABLE_SDMA", "AMD_SERIALIZE_KERNEL", "HIP_VISIBLE_DEVICES")))
    if getattr(p, "warp_size", 32) != 32:
        print("!! runtime warp size is not 32: host launch config and device kernels disagree. "
              "Unset HSA_OVERRIDE_GFX_VERSION / check the build before anything else.")


def classify(out, ref, tol):
    nonfinite = ~torch.isfinite(out)
    if nonfinite.any():
        rows = nonfinite.flatten(0, -2).any(-1)
        whole = nonfinite.flatten(0, -2)[rows].all(-1).float().mean().item()
        return f"nan/inf in {int(rows.sum())} rows ({whole:.0%} of them fully bad)"
    err = (out - ref).abs().max().item()
    return f"wrong values (max err {err:.2e})" if err > tol else None


def run(name, fn, ref, repeats, tol, show=3):
    bad, shown, t0 = 0, 0, time.time()
    for i in range(repeats):
        out = fn()
        msg = classify(out.float().cpu(), ref, tol)
        if msg:
            bad += 1
            if shown < show:
                print(f"   {name} call {i}: {msg}")
                shown += 1
    rate = f"{bad}/{repeats}" + ("" if bad else f"  (95% upper bound ~1/{repeats // 3})")
    print(f"{name:<10} bad calls {rate}   {time.time() - t0:.0f}s")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tokens", type=int, default=265)   # 264 patches + CLS
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--only", default="fused,sentinel,decomposed,layer")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("no GPU visible (is HIP_VISIBLE_DEVICES set to empty?)")
    dev = torch.device("cuda")
    env_report(dev)
    g = torch.Generator().manual_seed(0)
    B, H, T = a.batch, 4, a.tokens
    scores = torch.randn(B, H, T, T, generator=g) * 3
    pad = torch.rand(B, T, generator=g) < 0.3
    pad[:, 0] = False                                      # CLS is never padded
    pad[0, T // 2:] = True                                 # one window with a long gap
    scores = scores.masked_fill(pad[:, None, None, :], float("-inf"))
    ref = torch.softmax(scores.double(), -1).float()
    s_gpu = scores.to(dev)
    which = set(a.only.split(","))
    print(f"\nscores [{B},{H},{T},{T}] fp32, {int(pad.sum())} padded keys, {a.repeats} repeats each")

    if "fused" in which:
        run("fused", lambda: torch.softmax(s_gpu, -1), ref, a.repeats, a.tol)
    if "sentinel" in which:
        buf = torch.empty_like(s_gpu)

        def sentinel():
            buf.fill_(7.0)
            torch.ops.aten._softmax.out(s_gpu, -1, False, out=buf)
            if (buf == 7.0).any():
                print("   sentinel: kernel left elements unwritten (launch-config / warp-size bug)")
            return buf
        run("sentinel", sentinel, ref, a.repeats, a.tol)
    if "decomposed" in which:
        run("decomposed", lambda: decomposed_softmax(s_gpu, -1), ref, a.repeats, a.tol)
    if "layer" in which:
        torch.manual_seed(0)
        lyr_cpu = EncoderLayer(96, 4, 192, 0.0, activation="gelu", batch_first=True, norm_first=True)
        x = torch.randn(B, T, 96, generator=g)
        kpm = pad
        # CPU reference through the same explicit path (stock path on CPU is numerically equal)
        import romanlens.models.transformer as tm
        orig = tm._on_rocm
        tm._on_rocm = lambda t: True
        xr = x.clone().requires_grad_()
        y = lyr_cpu(xr, src_key_padding_mask=kpm)
        y.square().mean().backward()
        tm._on_rocm = orig
        ref_l = torch.cat([y.detach().flatten(), xr.grad.flatten()])
        lyr = EncoderLayer(96, 4, 192, 0.0, activation="gelu", batch_first=True, norm_first=True).to(dev)
        lyr.load_state_dict(lyr_cpu.state_dict())
        xg, kg = x.to(dev), kpm.to(dev)

        def layer():
            xi = xg.clone().requires_grad_()
            yo = lyr(xi, src_key_padding_mask=kg)
            yo.square().mean().backward()
            return torch.cat([yo.detach().flatten(), xi.grad.flatten()])
        run("layer", layer, ref_l, a.repeats, max(a.tol, 1e-3))


if __name__ == "__main__":
    main()
