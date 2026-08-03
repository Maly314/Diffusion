"""Corrected XM per Algorithm 1 of arXiv 2607.27372: end-to-end generator,
K full generations per data point, train on the best match.

  z_i ~ N(0,I),  yhat_i = G(z_i),  L = min_i ||yhat_i - x||^2

K=1 must collapse toward the data mean (classic regression-to-mean);
K>1 should commit to modes. Toy: 32 smooth patterns; metrics = sample
fidelity (min-MSE to a true mode) and mode coverage, with 1-step inference.
"""

import time
import torch
import train as T
from exp_gate import make_data, DEVICE, M

CH, BLOCKS, BATCH = 32, 1, 64
SECONDS = 110.0


def generate(net, z):
    return net(z, torch.zeros(z.shape[0], device=z.device))


def run_arm(k, seed):
    torch.manual_seed(seed)
    data = make_data(0)
    net = T.UNet(ch=CH, num_blocks=BLOCKS).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, betas=(0.9, 0.99))
    t0 = time.time()
    steps = 0
    while time.time() - t0 < SECONDS:
        idx = torch.randint(0, M, (BATCH,), device=DEVICE)
        x0 = data[idx]
        z = torch.randn(k, BATCH, 3, 32, 32, device=DEVICE)
        if k > 1:
            with torch.no_grad():
                losses = torch.stack([
                    ((generate(net, z[i]) - x0) ** 2).flatten(1).mean(1)
                    for i in range(k)
                ])  # (k, B)
            best = losses.argmin(0)
            z_sel = z[best, torch.arange(BATCH, device=DEVICE)]
        else:
            z_sel = z[0]
        loss = ((generate(net, z_sel) - x0) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        steps += 1
    # eval: 256 one-step generations
    with torch.no_grad():
        torch.manual_seed(7)
        samp = generate(net, torch.randn(256, 3, 32, 32, device=DEVICE))
        d = ((samp.unsqueeze(1) - data.unsqueeze(0)) ** 2).flatten(2).mean(2)
        fid_proxy = d.min(1).values.mean().item()
        coverage = d.argmin(1).unique().numel() / M
    return steps, fid_proxy, coverage


def main():
    print(f"{SECONDS:.0f}s per arm, 1-step generation eval "
          f"(diffusion baseline from exp_gate: sampleMSE 0.095 @18 steps)")
    for name, k in [("e2e K=1 (mean-collapse ctrl)", 1), ("e2e XM K=4", 4),
                    ("e2e XM K=8", 8), ("e2e XM K=16", 16)]:
        rows = [run_arm(k, s) for s in (0, 1, 2)]
        avg = [sum(r[i] for r in rows) / 3 for i in range(3)]
        det = " ".join(f"{r[1]:.4f}" for r in rows)
        print(f"{name:28s} | steps {avg[0]:6.0f} | sampleMSE {avg[1]:.4f} "
              f"(seeds: {det}) | coverage {avg[2]:.2f}", flush=True)


if __name__ == "__main__":
    main()
