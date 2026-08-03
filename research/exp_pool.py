"""Shared-pool XM: generate C candidates ONCE per batch, every data point
picks its best from the pool. Cost ~= C/B extra forwards per step (vs K extra
for per-point XM) with effective exploration C per data point.

Arms (matched wall-clock): per-point K=8/K=16 (from exp_e2e: cov 0.45/0.54),
shared pool C=64, C=256.
"""

import time
import torch
import train as T
from exp_gate import make_data, DEVICE, M
from exp_e2e import generate, CH, BLOCKS, BATCH, SECONDS


def run_pool_arm(c, seed):
    torch.manual_seed(seed)
    data = make_data(0)
    net = T.UNet(ch=CH, num_blocks=BLOCKS).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, betas=(0.9, 0.99))
    t0 = time.time()
    steps = 0
    while time.time() - t0 < SECONDS:
        idx = torch.randint(0, M, (BATCH,), device=DEVICE)
        x0 = data[idx]
        z = torch.randn(c, 3, 32, 32, device=DEVICE)
        with torch.no_grad():
            gens = torch.cat([generate(net, z[i:i + BATCH])
                              for i in range(0, c, BATCH)])  # (C,3,32,32)
            # (B, C) squared distances via ||a-b||^2 expansion on flattened
            gf = gens.flatten(1)
            xf = x0.flatten(1)
            d = (xf * xf).sum(1, keepdim=True) - 2 * xf @ gf.T + (gf * gf).sum(1)[None]
            best = d.argmin(1)  # (B,)
        z_sel = z[best]
        loss = ((generate(net, z_sel) - x0) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        steps += 1
    with torch.no_grad():
        torch.manual_seed(7)
        samp = generate(net, torch.randn(256, 3, 32, 32, device=DEVICE))
        dd = ((samp.unsqueeze(1) - data.unsqueeze(0)) ** 2).flatten(2).mean(2)
        return steps, dd.min(1).values.mean().item(), dd.argmin(1).unique().numel() / M


def main():
    print(f"{SECONDS:.0f}s per arm | per-point reference: K=8 cov 0.45, "
          f"K=16 cov 0.54, MSE ~0.175")
    for name, c in [("shared pool C=64", 64), ("shared pool C=256", 256)]:
        rows = [run_pool_arm(c, s) for s in (0, 1, 2)]
        avg = [sum(r[i] for r in rows) / 3 for i in range(3)]
        det = " ".join(f"{r[1]:.4f}" for r in rows)
        print(f"{name:18s} | steps {avg[0]:6.0f} | sampleMSE {avg[1]:.4f} "
              f"(seeds: {det}) | coverage {avg[2]:.2f}", flush=True)


if __name__ == "__main__":
    main()
