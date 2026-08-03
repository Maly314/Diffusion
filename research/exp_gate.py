"""Local A/B/C: baseline (K=1) vs full XM (K=8) vs sigma-gated XM (K=8, gate).
Matched wall-clock arms on multimodal synthetic data; quality = EDM loss on a
fixed held-out (x, sigma, noise) bank, identical across arms."""

import time
import torch
import train as T

DEVICE = "cuda"
CH, BLOCKS, BATCH = 32, 1, 64
SECONDS = 110.0
M = 32  # number of modes


def make_data(seed):
    g = torch.Generator().manual_seed(seed)
    low = torch.rand(M, 3, 4, 4, generator=g) * 2 - 1  # smooth low-freq patterns
    return torch.nn.functional.interpolate(low, size=32, mode="bicubic").clamp(-1, 1).to(DEVICE)


class NoAC:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def run_arm(k, gate, data, eval_bank, seed):
    torch.manual_seed(seed)
    net = T.UNet(ch=CH, num_blocks=BLOCKS).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, betas=(0.9, 0.99))
    ac = lambda: NoAC()
    t0 = time.time()
    steps = 0
    while time.time() - t0 < SECONDS:
        idx = torch.randint(0, M, (BATCH,), device=DEVICE)
        x0 = data[idx]
        sigma = T.sample_sigma(BATCH, DEVICE)
        noise = T.xm_pick_noise(net, x0, sigma, k, ac, gate_sigma=gate)
        loss = T.edm_loss_per_sample(net, x0, sigma, noise).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        steps += 1
    # fixed-bank eval (standard K=1 EDM loss = model quality, not selection)
    xs, ss, ns = eval_bank
    with torch.no_grad():
        ev = torch.stack([
            T.edm_loss_per_sample(net, xs[i], ss[i], ns[i]).mean()
            for i in range(xs.shape[0])
        ]).mean().item()
        # generative eval: sample quality (min-MSE to a true mode) + coverage
        torch.manual_seed(7)
        samp = T.edm_sample(net, 256, steps=18, device=DEVICE)
        d = ((samp.unsqueeze(1) - data.unsqueeze(0)) ** 2).flatten(2).mean(2)  # (256, M)
        fid_proxy = d.min(1).values.mean().item()  # fidelity: distance to nearest mode
        coverage = d.argmin(1).unique().numel() / M  # fraction of modes hit
    return steps, ev, fid_proxy, coverage


def main():
    data = make_data(0)
    # fixed eval bank: 8 chunks x 256 samples, sigma grid + fixed noise
    ge = torch.Generator(device=DEVICE).manual_seed(999)
    xs = data[torch.randint(0, M, (8, 256), device=DEVICE, generator=ge)]
    ss = torch.stack([T.sample_sigma(256, DEVICE) for _ in range(8)])  # note: seeded below
    torch.manual_seed(999)
    ss = (torch.randn(8, 256, device=DEVICE) * 1.2 - 1.2).exp()
    ns = torch.randn(8, 256, 3, 32, 32, device=DEVICE)
    bank = (xs, ss, ns)

    arms = [("baseline K=1", 1, 0.0), ("full XM K=8", 8, 0.0), ("gated XM K=8 s>0.7", 8, 0.7)]
    print(f"{SECONDS:.0f}s per arm, 3 seeds each")
    for name, k, gate in arms:
        rows = []
        for seed in (0, 1, 2):
            rows.append(run_arm(k, gate, data, bank, seed))
        n = len(rows)
        avg = [sum(r[i] for r in rows) / n for i in range(4)]
        fids = " ".join(f"{r[2]:.4f}" for r in rows)
        print(f"{name:22s} | steps {avg[0]:6.0f} | loss {avg[1]:.4f} | "
              f"sampleMSE {avg[2]:.4f} (seeds: {fids}) | coverage {avg[3]:.2f}",
              flush=True)


if __name__ == "__main__":
    main()
