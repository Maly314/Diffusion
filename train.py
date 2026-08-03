"""
Explorative Modeling (Forward-XM) on EDM diffusion — CIFAR-10, single file.

Implements Karras et al. EDM preconditioning + the Forward-XM trick from
"Explorative Modeling: Unlocking a Third Pretraining Axis" (arXiv 2607.27372):
per training example, draw K candidate noise samples, score each with the
denoising loss under no_grad, and backprop only through the best candidate.
K=1 recovers the exact EDM baseline, so one script gives a clean A/B.

Optimizations: GPU-resident uint8 dataset (no DataLoader), bf16 autocast,
TF32, channels_last, torch.compile (auto-off when unsupported), fused AdamW,
no-grad K-scoring (K forwards, 1 backward), EMA for sampling.

Usage:
  python train.py --smoke                     # tiny CPU/GPU correctness test
  python train.py --xm-k 1 --run-name base    # EDM baseline
  python train.py --xm-k 8 --run-name xm8     # Forward-XM, K=8
  python train.py --sample-only --ckpt runs/xm8/ema.pt --n-samples 10000
"""

import argparse
import copy
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# Model: compact DDPM++-style UNet (EDM CIFAR-10 shape, scalable via --ch)
# ----------------------------------------------------------------------------

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_ch, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(32 if in_ch >= 32 else 8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_ch, out_ch)
        self.norm2 = nn.GroupNorm(32 if out_ch >= 32 else 8, out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(32 if ch >= 32 else 8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        self.heads = heads

    def forward(self, x):
        b, c, hh, ww = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, hh * ww)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        # scaled_dot_product_attention wants (b, heads, seq, dim)
        out = F.scaled_dot_product_attention(
            q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2)
        )
        out = out.transpose(-1, -2).reshape(b, c, hh, ww)
        return x + self.proj(out)


class UNet(nn.Module):
    def __init__(self, ch=128, ch_mult=(1, 2, 2), num_blocks=4, attn_res=(16,),
                 img_res=32, in_ch=3, dropout=0.1, num_classes=0):
        super().__init__()
        emb_ch = ch * 4
        self.emb_ch = emb_ch
        self.map_noise = nn.Sequential(
            nn.Linear(ch, emb_ch), nn.SiLU(), nn.Linear(emb_ch, emb_ch)
        )
        # class conditioning: index num_classes is the null/unconditional token
        # used by classifier-free guidance
        self.num_classes = num_classes
        if num_classes:
            self.map_label = nn.Embedding(num_classes + 1, emb_ch)
            nn.init.normal_(self.map_label.weight, std=0.02)
        self.ch = ch
        self.conv_in = nn.Conv2d(in_ch, ch, 3, padding=1)

        self.down = nn.ModuleList()
        self.down_attn = nn.ModuleList()
        self.downsample = nn.ModuleList()
        chans = [ch]
        cur = ch
        res = img_res
        for i, mult in enumerate(ch_mult):
            out = ch * mult
            for _ in range(num_blocks):
                self.down.append(ResBlock(cur, out, emb_ch, dropout))
                self.down_attn.append(Attn(out) if res in attn_res else nn.Identity())
                cur = out
                chans.append(cur)
            if i < len(ch_mult) - 1:
                self.downsample.append(nn.Conv2d(cur, cur, 3, stride=2, padding=1))
                chans.append(cur)
                res //= 2

        self.mid1 = ResBlock(cur, cur, emb_ch, dropout)
        self.mid_attn = Attn(cur)
        self.mid2 = ResBlock(cur, cur, emb_ch, dropout)

        self.up = nn.ModuleList()
        self.up_attn = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mult))):
            out = ch * mult
            for _ in range(num_blocks + 1):
                self.up.append(ResBlock(cur + chans.pop(), out, emb_ch, dropout))
                self.up_attn.append(Attn(out) if res in attn_res else nn.Identity())
                cur = out
            if i > 0:
                self.upsample.append(nn.Upsample(scale_factor=2, mode="nearest"))
                self.up_conv = getattr(self, "up_conv", nn.ModuleList())
                self.up_conv.append(nn.Conv2d(cur, cur, 3, padding=1))
                res *= 2

        self.norm_out = nn.GroupNorm(32 if cur >= 32 else 8, cur)
        self.conv_out = nn.Conv2d(cur, in_ch, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)
        self.num_blocks = num_blocks
        self.n_levels = len(ch_mult)

    def noise_embedding(self, c_noise):
        half = self.ch // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=c_noise.device) / half
        )
        args = c_noise[:, None].float() * freqs[None]
        return self.map_noise(torch.cat([args.cos(), args.sin()], dim=-1))

    def forward(self, x, c_noise, y=None):
        emb = self.noise_embedding(c_noise)
        if self.num_classes:
            if y is None:  # unconditional: the null token
                y = torch.full((x.shape[0],), self.num_classes,
                               device=x.device, dtype=torch.long)
            emb = emb + self.map_label(y)
        h = self.conv_in(x)
        hs = [h]
        di, si = 0, 0
        for i in range(self.n_levels):
            for _ in range(self.num_blocks):
                h = self.down_attn[di](self.down[di](h, emb))
                hs.append(h)
                di += 1
            if i < self.n_levels - 1:
                h = self.downsample[si](h)
                hs.append(h)
                si += 1
        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)
        ui, si = 0, 0
        for i in range(self.n_levels):
            for _ in range(self.num_blocks + 1):
                h = self.up_attn[ui](self.up[ui](torch.cat([h, hs.pop()], dim=1), emb))
                ui += 1
            if i < self.n_levels - 1:
                h = self.up_conv[si](self.upsample[si](h))
                si += 1
        return self.conv_out(F.silu(self.norm_out(h)))


# ----------------------------------------------------------------------------
# EDM preconditioning (Karras et al. 2022), sigma_data = 0.5
# ----------------------------------------------------------------------------

SIGMA_DATA = 0.5


def edm_denoise(net, x_noisy, sigma, y=None):
    """D(x; sigma) with EDM preconditioning. sigma: (B,)"""
    s = sigma[:, None, None, None]
    c_skip = SIGMA_DATA**2 / (s**2 + SIGMA_DATA**2)
    c_out = s * SIGMA_DATA / (s**2 + SIGMA_DATA**2).sqrt()
    c_in = 1 / (s**2 + SIGMA_DATA**2).sqrt()
    c_noise = sigma.log() / 4
    return c_skip * x_noisy + c_out * net(c_in * x_noisy, c_noise, y)


def edm_loss_per_sample(net, x0, sigma, noise, y=None):
    """Weighted EDM loss, one scalar per sample. All shapes (B, ...)."""
    x_noisy = x0 + sigma[:, None, None, None] * noise
    d = edm_denoise(net, x_noisy, sigma, y)
    w = (sigma**2 + SIGMA_DATA**2) / (sigma * SIGMA_DATA) ** 2
    return w * ((d - x0) ** 2).flatten(1).mean(dim=1)


def sample_sigma(n, device, p_mean=-1.2, p_std=1.2):
    return (torch.randn(n, device=device) * p_std + p_mean).exp()


# ----------------------------------------------------------------------------
# Forward-XM training step: K no-grad scoring forwards, 1 grad forward/backward
# ----------------------------------------------------------------------------

def xm_pick_noise(net, x0, sigma, k, autocast_ctx, gate_sigma=0.0, y=None):
    """Draw K noise candidates per sample (same sigma so losses are
    comparable), score under no_grad, return the argmin noise. k=1 is a
    plain random draw (exact EDM baseline, no scoring pass).

    gate_sigma > 0 enables sigma-gated exploration: only samples with
    sigma >= gate_sigma get K-candidate scoring (measured: the best-of-K
    loss gap is ~9% at sigma<0.1 but ~35-45% at sigma>3, so low-sigma
    scoring is nearly wasted compute). Scoring runs as K chunks of batch
    size B, never one K*B mega-batch (6.8x slower on consumer GPUs).
    """
    b = x0.shape[0]
    if k == 1:
        return torch.randn_like(x0)
    if gate_sigma > 0:
        mask = sigma >= gate_sigma
        n_exp = int(mask.sum())
        noise_out = torch.randn_like(x0)
        if n_exp == 0:
            return noise_out
        noise_out[mask] = xm_pick_noise(net, x0[mask], sigma[mask], k,
                                        autocast_ctx,
                                        y=None if y is None else y[mask])
        return noise_out
    noise = torch.randn(k, *x0.shape, device=x0.device)
    losses = torch.empty(k, b, device=x0.device)
    # sigma and y are held fixed across candidates (as the reference
    # implementation tiles its conditions); only the noise varies
    with torch.no_grad(), autocast_ctx():
        for i in range(k):
            losses[i] = edm_loss_per_sample(net, x0, sigma, noise[i], y).float()
    best = losses.argmin(dim=0)  # (B,)
    return noise[best, torch.arange(b, device=x0.device)]


# ----------------------------------------------------------------------------
# Heun sampler (Karras schedule)
# ----------------------------------------------------------------------------

@torch.no_grad()
def edm_sample(net, n, img_res=32, in_ch=3, steps=18, sigma_min=0.002,
               sigma_max=80.0, rho=7.0, device="cuda", y=None, cfg=1.0):
    """Heun sampler. y = class indices; cfg > 1 applies classifier-free
    guidance against the null-token prediction."""
    def denoise(xin, sig):
        if y is None or cfg == 1.0:
            return edm_denoise(net, xin, sig, y)
        d_c = edm_denoise(net, xin, sig, y)
        d_u = edm_denoise(net, xin, sig, None)  # null token
        return d_u + cfg * (d_c - d_u)

    i = torch.arange(steps, device=device)
    t = (sigma_max ** (1 / rho) + i / (steps - 1)
         * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t = torch.cat([t, torch.zeros(1, device=device)])
    x = torch.randn(n, in_ch, img_res, img_res, device=device) * t[0]
    for j in range(steps):
        s_cur, s_next = t[j], t[j + 1]
        d = (x - denoise(x, s_cur.expand(n))) / s_cur
        x_next = x + (s_next - s_cur) * d
        if s_next > 0:
            d2 = (x_next - denoise(x_next, s_next.expand(n))) / s_next
            x_next = x + (s_next - s_cur) * 0.5 * (d + d2)
        x = x_next
    return x


# ----------------------------------------------------------------------------
# Data: CIFAR-10 kept on-device as uint8; batches sampled by index. No workers.
# ----------------------------------------------------------------------------

def load_cifar10(data_dir, device):
    import os.path
    cache = os.path.join(data_dir, "cifar10_u8.pt")
    if os.path.exists(cache):
        return torch.load(cache).to(device)
    try:  # local torchvision data only — never its slow mirror
        from torchvision.datasets import CIFAR10
        ds = CIFAR10(data_dir, train=True, download=False)
        x = torch.from_numpy(ds.data)  # (50000, 32, 32, 3) uint8
    except Exception:  # normal path on fresh machines: HuggingFace CDN (fast)
        import numpy as np
        from datasets import load_dataset
        hf = load_dataset("uoft-cs/cifar10", split="train")
        x = torch.from_numpy(np.stack([np.asarray(im) for im in hf["img"]]))
    x = x.permute(0, 3, 1, 2).contiguous()
    os.makedirs(data_dir, exist_ok=True)
    torch.save(x, cache)
    return x.to(device)


def get_batch(data, batch_size, scale=1.0, generator=None, labels=None):
    idx = torch.randint(0, data.shape[0], (batch_size,),
                        device=data.device, generator=generator)
    x = data[idx].float()
    if data.dtype == torch.uint8:
        x = x / 127.5 - 1.0
        flip = torch.rand(batch_size, device=data.device) < 0.5
        x[flip] = x[flip].flip(-1)
    else:
        x = x * scale  # precomputed latents (both orientations already stored)
    return x if labels is None else (x, labels[idx].long())


# ----------------------------------------------------------------------------
# EMA
# ----------------------------------------------------------------------------

class EMA:
    def __init__(self, model, decay=0.9993):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        torch._foreach_lerp_(list(self.shadow.parameters()),
                             [p.detach() for p in model.parameters()],
                             1 - self.decay)
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny correctness test")
    ap.add_argument("--xm-k", type=int, default=1, help="XM candidates; 1 = baseline")
    ap.add_argument("--xm-gate", type=float, default=0.0,
                    help="sigma-gated XM: only explore samples with sigma >= "
                         "this (0 = explore all; try 0.7)")
    ap.add_argument("--e2e-pool", type=int, default=0,
                    help="shared-pool end-to-end XM: train a 1-step generator; "
                         "C candidates per batch, every sample picks its best "
                         "(0 = diffusion mode). Try C = batch size.")
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=2500)
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--num-blocks", type=int, default=4)
    ap.add_argument("--ema-decay", type=float, default=0.9993)
    ap.add_argument("--data-dir", type=str, default="./data")
    ap.add_argument("--latents-file", type=str, default="",
                    help="precomputed VAE latents from prepare_latents.py; "
                         "switches training to 4-channel latent space")
    ap.add_argument("--run-name", type=str, default="run")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--max-hours", type=float, default=0, help="stop after N hours (0 = off)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from runs/<run-name>/{net,ema}.pt if present")
    ap.add_argument("--val-every", type=int, default=500,
                    help="EMA validation loss every N steps (0 = off)")
    ap.add_argument("--val-size", type=int, default=1024,
                    help="held-out images (excluded from training)")
    ap.add_argument("--cfg-dropout", type=float, default=0.1,
                    help="probability a label is replaced by the null token, "
                         "enabling classifier-free guidance at sample time")
    ap.add_argument("--class", dest="cls", type=str, default="",
                    help="sample-only: class name or index to generate")
    ap.add_argument("--cfg", type=float, default=1.0,
                    help="sample-only: guidance scale (1 = off, try 1.5-3)")
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--compile-mode", type=str, default="default",
                    choices=["default", "max-autotune"],
                    help="max-autotune: ~10-20%% faster steps after a one-off "
                         "few-minute tuning pass; use for multi-hour runs")
    ap.add_argument("--sample-only", action="store_true")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--n-samples", type=int, default=10000)
    ap.add_argument("--sample-steps", type=int, default=18)
    ap.add_argument("--out-dir", type=str, default="")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              and torch.cuda.device_count() > 0 else "cpu")
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def autocast_ctx():
        if use_bf16:
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return torch.autocast("cpu", enabled=False)

    if args.e2e_pool and args.e2e_pool % args.batch_size != 0:
        # keep candidate chunks shape-stable so torch.compile never recompiles
        new_c = -(-args.e2e_pool // args.batch_size) * args.batch_size
        print(f"rounding --e2e-pool {args.e2e_pool} -> {new_c} "
              f"(multiple of batch size, avoids recompilation)")
        args.e2e_pool = new_c

    if args.smoke:
        args.ch, args.num_blocks, args.batch_size = 32, 1, 32
        args.steps, args.warmup, args.log_every = 200, 10, 25
        args.compile = 0
        args.xm_k = max(args.xm_k, 4)  # exercise the XM path
        print(f"[smoke] device={device}")

    # latent mode: load precomputed latents up front so in_ch is known
    latent_meta = None
    latent_labels, class_names = None, []
    if args.latents_file:
        blob = torch.load(args.latents_file, map_location="cpu")
        latent_data = blob["latents"].to(device)  # fp16 (N,4,32,32)
        latent_meta = {"scale": blob["scale"], "vae": blob["vae"],
                       "layout": blob.get("layout", "halves")}
        in_ch = latent_data.shape[1]
        if "labels" in blob:
            latent_labels = blob["labels"].to(device)
            class_names = blob["classes"]
        print(f"latents: {tuple(latent_data.shape)} fp16, scale={blob['scale']:.4f}"
              + (f", classes={class_names}" if class_names else ""))
    else:
        in_ch = 3

    n_classes = len(class_names)
    net = UNet(ch=args.ch, num_blocks=args.num_blocks, in_ch=in_ch,
               num_classes=n_classes).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"params: {n_params/1e6:.1f}M | device={device} | bf16={use_bf16} | K={args.xm_k}")
    if device == "cuda":
        net = net.to(memory_format=torch.channels_last)

    # --- sample-only mode -----------------------------------------------
    if args.sample_only:
        assert args.ckpt, "--sample-only needs --ckpt"
        cfg_path = os.path.join(os.path.dirname(args.ckpt), "config.json")
        cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        run_in_ch = cfg.get("in_ch", in_ch)
        run_classes = cfg.get("classes", [])
        net = UNet(ch=cfg.get("ch", args.ch),
                   num_blocks=cfg.get("num_blocks", args.num_blocks),
                   in_ch=run_in_ch, num_classes=len(run_classes)).to(device)
        net.load_state_dict(torch.load(args.ckpt, map_location=device))
        net.eval()
        cls_idx = None
        if run_classes:
            if args.cls == "":
                print(f"classes: {run_classes} (use --class NAME; "
                      f"sampling all classes evenly)")
            elif args.cls.isdigit():
                cls_idx = int(args.cls)
            elif args.cls in run_classes:
                cls_idx = run_classes.index(args.cls)
            else:
                raise SystemExit(f"--class must be one of {run_classes}")
        vae = None
        if cfg.get("latent_scale"):
            from diffusers import AutoencoderKL
            vae = AutoencoderKL.from_pretrained(
                cfg["latent_vae"], torch_dtype=torch.float16).to(device).eval()
        out_dir = args.out_dir or os.path.join(os.path.dirname(args.ckpt), "samples")
        os.makedirs(out_dir, exist_ok=True)
        from concurrent.futures import ThreadPoolExecutor
        from PIL import Image
        pool = ThreadPoolExecutor(max_workers=8)
        pending = []

        def write_png(arr_u8, path):
            Image.fromarray(arr_u8).save(path)

        bs = (128 if vae is not None else 500) if device == "cuda" else 16
        done = 0
        t0 = time.time()
        while done < args.n_samples:
            n = min(bs, args.n_samples - done)
            yb = None
            if run_classes:
                yb = (torch.full((n,), cls_idx, device=device, dtype=torch.long)
                      if cls_idx is not None
                      else torch.arange(n, device=device) % len(run_classes))
            with autocast_ctx():
                if cfg.get("e2e_pool"):
                    x = net(torch.randn(n, run_in_ch, 32, 32, device=device),
                            torch.zeros(n, device=device), yb).float()
                else:
                    x = edm_sample(net, n, in_ch=run_in_ch,
                                   steps=args.sample_steps, device=device,
                                   y=yb, cfg=args.cfg)
            if vae is not None:
                with torch.no_grad():
                    x = vae.decode((x.float() / cfg["latent_scale"]).to(torch.float16)).sample.float()
            x = ((x.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
            arr = x.permute(0, 2, 3, 1).cpu().numpy()  # (n, H, W, 3)
            for i in range(n):
                pending.append(pool.submit(
                    write_png, arr[i], os.path.join(out_dir, f"{done+i:06d}.png")))
            done += n
            print(f"sampled {done}/{args.n_samples} ({time.time()-t0:.0f}s)")
        for f in pending:
            f.result()
        pool.shutdown()
        print(f"done -> {out_dir} ({time.time()-t0:.0f}s total)")
        return

    # --- data ------------------------------------------------------------
    batch_scale = 1.0
    labels = latent_labels
    if args.latents_file:
        data = latent_data
        batch_scale = latent_meta["scale"]
    elif args.smoke:
        # fixed synthetic dataset with learnable structure: solid-color images
        g = torch.Generator(device="cpu").manual_seed(0)
        colors = (torch.rand(256, 3, 1, 1, generator=g) * 255).to(torch.uint8)
        data = colors.expand(256, 3, 32, 32).contiguous().to(device)
    else:
        data = load_cifar10(args.data_dir, device)
    # held-out split. Latent files store [originals..., h-flips...] in the same
    # order, so hold out BOTH views of the last val_size images (splitting
    # naively would leak each held-out face's mirror into training).
    val_data, val_labels = None, None
    if args.val_every and not args.smoke and args.val_size > 0:
        v = min(args.val_size, data.shape[0] // 20)
        if latent_meta and latent_meta.get("layout") == "interleaved_pairs":
            # pair p occupies 2p, 2p+1; spread the held-out pairs over all
            # classes rather than taking a contiguous (single-class) block
            p = torch.linspace(0, data.shape[0] // 2 - 1, v).long()
            vi = torch.stack([2 * p, 2 * p + 1], 1).flatten().to(device)
        elif args.latents_file:  # single-domain layout: [originals..., flips...]
            n = data.shape[0] // 2
            vi = torch.cat([torch.arange(n - v, n),
                            torch.arange(2 * n - v, 2 * n)]).to(device)
        else:
            vi = torch.arange(data.shape[0] - v, data.shape[0]).to(device)
        keep = torch.ones(data.shape[0], dtype=torch.bool, device=device)
        keep[vi] = False
        val_data = data[vi]
        data = data[keep]
        if labels is not None:
            val_labels = labels[vi].long()
            labels = labels[keep]
        print(f"held out {v} images ({val_data.shape[0]} views) for validation")

    print(f"data on {device}: {tuple(data.shape)} {data.dtype} "
          f"({data.numel()*data.element_size()/1e6:.0f}MB)")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99),
                            weight_decay=0.0, fused=(device == "cuda"))
    ema = EMA(net, decay=args.ema_decay)

    train_net = net
    if args.compile and device == "cuda":
        try:
            train_net = torch.compile(net, mode=args.compile_mode)
            print(f"torch.compile: on ({args.compile_mode})")
        except Exception as e:
            print(f"torch.compile unavailable ({e}); running eager")

    run_dir = os.path.join("runs", args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    cfg = dict(vars(args), in_ch=in_ch)
    if latent_meta:
        cfg["latent_scale"] = latent_meta["scale"]
        cfg["latent_vae"] = latent_meta["vae"]
    if class_names:
        cfg["classes"] = class_names
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    if args.resume:
        np_, ep_ = (os.path.join(run_dir, f) for f in ("net.pt", "ema.pt"))
        if os.path.exists(np_) and os.path.exists(ep_):
            net.load_state_dict(torch.load(np_, map_location=device))
            ema.shadow.load_state_dict(torch.load(ep_, map_location=device))
            op_ = os.path.join(run_dir, "opt.pt")
            if os.path.exists(op_):  # keep Adam moments across chunks
                opt.load_state_dict(torch.load(op_, map_location=device))
            print(f"resumed from {run_dir}")
        else:
            print(f"--resume: no checkpoint in {run_dir}, starting fresh")

    # fixed validation bank: same images, sigmas and noise every time, so the
    # curve reflects the model changing rather than eval-sampling noise
    val_bank = None
    if val_data is not None:
        g = torch.Generator(device=device).manual_seed(1234)
        vx = (val_data.float() * batch_scale if val_data.dtype != torch.uint8
              else val_data.float() / 127.5 - 1.0)
        vs = (torch.randn(vx.shape[0], generator=g, device=device) * 1.2 - 1.2).exp()
        vn = torch.randn(vx.shape, generator=g, device=device)
        val_bank = (vx, vs, vn)

    @torch.no_grad()
    def validate():  # EMA weights = what we actually sample from
        vx, vs, vn = val_bank
        ema.shadow.eval()
        tot, n = 0.0, 0
        vbs = min(args.batch_size, 256)  # memory headroom: training peaks ~20GB
        for i in range(0, vx.shape[0], vbs):
            sl = slice(i, i + vbs)
            with autocast_ctx():
                tot += edm_loss_per_sample(
                    ema.shadow, vx[sl], vs[sl], vn[sl],
                    None if val_labels is None else val_labels[sl]
                ).float().sum().item()
            n += vx[sl].shape[0]
        return tot / n

    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    losses_log = []
    first_loss = last_loss = None
    t_start = time.time()
    imgs_seen = 0
    step_offset = 0
    if args.resume and os.path.exists(metrics_path):  # continue the x-axis
        try:
            with open(metrics_path) as f:
                step_offset = max(json.loads(l)["step"] for l in f if l.strip())
        except Exception:
            pass

    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / args.warmup)
        for grp in opt.param_groups:
            grp["lr"] = lr

        batch = get_batch(data, args.batch_size, batch_scale, labels=labels)
        if labels is None:
            x0, y = batch, None
        else:
            x0, y = batch
            # classifier-free guidance: replace some labels with the null token
            # (decided once per sample, so it holds across all XM candidates)
            drop = torch.rand(args.batch_size, device=device) < args.cfg_dropout
            y = torch.where(drop, torch.full_like(y, n_classes), y)
        if device == "cuda":
            x0 = x0.to(memory_format=torch.channels_last)
        if args.e2e_pool:
            # shared-pool end-to-end XM: C one-step generations per batch,
            # each data point trains against its nearest candidate.
            # Scoring runs in eval mode: dropout during selection would make
            # the scored function differ from the one that gets the gradient.
            c = args.e2e_pool
            z = torch.randn(c, *x0.shape[1:], device=device)
            net.eval()
            with torch.no_grad(), autocast_ctx():
                zeros = torch.zeros(args.batch_size, device=device)
                gens = torch.cat([
                    train_net(z[i:i + args.batch_size],
                              zeros[:min(args.batch_size, c - i)])
                    for i in range(0, c, args.batch_size)]).float()
                gf, xf = gens.flatten(1), x0.flatten(1)
                d = ((xf * xf).sum(1, keepdim=True) - 2 * xf @ gf.T
                     + (gf * gf).sum(1)[None])
                z_sel = z[d.argmin(1)]
            net.train()
            with autocast_ctx():
                out = train_net(z_sel, torch.zeros(args.batch_size, device=device))
                loss = ((out - x0) ** 2).mean()
        else:
            sigma = sample_sigma(args.batch_size, device)
            # XM: choose best-of-K noise (no_grad), then one grad step on it
            if args.xm_k > 1:
                net.eval()
            noise = xm_pick_noise(train_net, x0, sigma, args.xm_k, autocast_ctx,
                                  gate_sigma=args.xm_gate, y=y)
            net.train()
            with autocast_ctx():
                loss = edm_loss_per_sample(train_net, x0, sigma, noise, y).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        ema.update(net)

        imgs_seen += args.batch_size
        # .item() syncs host<->device; only pay for it when logging (or smoke)
        if args.smoke or step % args.log_every == 0:
            lv = loss.item()
            if first_loss is None:
                first_loss = lv
            last_loss = lv
            losses_log.append(lv)

        if step % args.log_every == 0:
            elapsed = time.time() - t_start
            gstep = step + step_offset
            vloss = (validate() if val_bank is not None and args.val_every
                     and gstep % args.val_every == 0 else None)
            print(f"step {gstep:7d} | loss {losses_log[-1]:.4f}"
                  + (f" | val {vloss:.4f}" if vloss is not None else "")
                  + f" | {imgs_seen/elapsed:,.0f} img/s | {elapsed/3600:.2f}h",
                  flush=True)
            with open(metrics_path, "a") as f:
                f.write(json.dumps({"step": gstep, "loss": losses_log[-1],
                                    "val": vloss, "img_s": imgs_seen / elapsed,
                                    "hours": elapsed / 3600}) + "\n")

        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save(net.state_dict(), os.path.join(run_dir, "net.pt"))
            torch.save(ema.shadow.state_dict(), os.path.join(run_dir, "ema.pt"))
            torch.save(opt.state_dict(), os.path.join(run_dir, "opt.pt"))

        if args.max_hours and (time.time() - t_start) > args.max_hours * 3600:
            print(f"hit --max-hours {args.max_hours}, stopping at step {step}")
            torch.save(net.state_dict(), os.path.join(run_dir, "net.pt"))
            torch.save(ema.shadow.state_dict(), os.path.join(run_dir, "ema.pt"))
            torch.save(opt.state_dict(), os.path.join(run_dir, "opt.pt"))
            break

    if args.smoke:
        # correctness assertions: loss decreased, sampler produces finite output
        early = sum(losses_log[:25]) / 25
        late = sum(losses_log[-25:]) / 25
        print(f"[smoke] early loss {early:.4f} -> late loss {late:.4f}")
        assert late < early, "loss did not decrease"
        ema.shadow.to(device)
        with autocast_ctx():
            x = edm_sample(ema.shadow, 4, steps=8, device=device)
        assert torch.isfinite(x).all(), "sampler produced non-finite values"
        print(f"[smoke] sampled {tuple(x.shape)}, range "
              f"[{x.min().item():.2f}, {x.max().item():.2f}]")
        # verify K=1 path (baseline) also runs
        n1 = xm_pick_noise(train_net, get_batch(data, 8),
                           sample_sigma(8, device), 1, autocast_ctx)
        assert n1.shape == (8, 3, 32, 32)
        print("[smoke] PASS — XM scoring, training, EMA, and sampler all work")


if __name__ == "__main__":
    main()
