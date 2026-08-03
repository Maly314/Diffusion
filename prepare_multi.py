"""Encode several image datasets into one class-labelled latent tensor.

Produces {latents, labels, classes, scale} where labels index `classes`.
Both horizontal orientations are stored (a latent cannot be flipped directly).

Two phases so network work can overlap GPU work:
  python prepare_multi.py --download-only          # no GPU; run during training
  python prepare_multi.py --per-class 40000        # GPU encode from warm cache

JPEG decode is the CPU bottleneck, so it runs in DataLoader workers (32 vCPUs
here) instead of the main loop; downloads use hf_transfer when available.
"""

import argparse
import gc
import os

import torch

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

# name -> (hf dataset id, split, image column)
DOMAINS = {
    "face":      ("bitmind/ffhq-256",            "train", "image"),
    "animal":    ("huggan/AFHQ",                 "train", "image"),
    "landscape": ("larrygzlb1994/lhq_256",       "train", "image"),
    "church":    ("tglcourse/lsun_church_train", "train", "image"),
    "painting":  ("Artificio/WikiArt",           "train", "image"),
}


class ImgSet(torch.utils.data.Dataset):
    """Decode + square-crop + resize in worker processes."""

    def __init__(self, ds, col, n, res):
        self.ds, self.col, self.n, self.res = ds, col, n, res

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        import numpy as np
        im = self.ds[i][self.col].convert("RGB")
        if im.size != (self.res, self.res):
            w, h = im.size
            s = min(w, h)
            im = im.crop(((w - s) // 2, (h - s) // 2,
                          (w - s) // 2 + s, (h - s) // 2 + s))
            im = im.resize((self.res, self.res))
        return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=40000)
    ap.add_argument("--out", default="multi_latents.pt")
    ap.add_argument("--vae", default="stabilityai/sd-vae-ft-mse")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--domains", default=",".join(DOMAINS))
    ap.add_argument("--download-only", action="store_true",
                    help="populate the HF cache; no GPU used")
    args = ap.parse_args()

    from datasets import load_dataset

    names = [d for d in args.domains.split(",") if d]

    if args.download_only:
        for name in names:
            ds_id, split, _ = DOMAINS[name]
            try:
                ds = load_dataset(ds_id, split=split)
                print(f"CACHED {name}: {len(ds)} rows", flush=True)
                del ds
                gc.collect()
            except Exception as e:
                print(f"FAILED {name}: {str(e)[:150]}", flush=True)
        print("DOWNLOAD_PHASE_DONE", flush=True)
        return

    from diffusers import AutoencoderKL
    device = "cuda"
    vae = AutoencoderKL.from_pretrained(args.vae, torch_dtype=torch.float16).to(device).eval()

    lat_chunks, lab_chunks, kept = [], [], []
    for ci, name in enumerate(names):
        ds_id, split, col = DOMAINS[name]
        print(f"\n=== [{len(kept)}] {name} <- {ds_id}", flush=True)
        try:
            ds = load_dataset(ds_id, split=split)
        except Exception as e:
            print(f"  SKIP {name}: {str(e)[:120]}")
            continue
        n = min(args.per_class, len(ds))
        loader = torch.utils.data.DataLoader(
            ImgSet(ds, col, n, args.res), batch_size=args.batch,
            num_workers=args.workers, pin_memory=True, prefetch_factor=4)
        out = torch.empty(2 * n, 4, args.res // 8, args.res // 8, dtype=torch.float16)
        done = 0
        with torch.no_grad():
            for bi, xb in enumerate(loader):
                x = xb.to(device, non_blocking=True).to(torch.float16) / 127.5 - 1.0
                b = x.shape[0]
                lat = vae.encode(torch.cat([x, x.flip(-1)])).latent_dist.mean
                # interleaved: indices 2i / 2i+1 are the two views of image i,
                # so a validation split can hold out whole pairs across classes
                out[2 * done:2 * (done + b):2] = lat[:b].cpu()
                out[2 * done + 1:2 * (done + b):2] = lat[b:].cpu()
                done += b
                if bi % 50 == 0:
                    print(f"  {done}/{n}", flush=True)
        lat_chunks.append(out)
        lab_chunks.append(torch.full((2 * n,), len(kept), dtype=torch.int16))
        kept.append(name)
        del ds, loader
        gc.collect()

    latents = torch.cat(lat_chunks)
    labels = torch.cat(lab_chunks)
    std = latents.float().std().item()
    torch.save({"latents": latents, "labels": labels, "classes": kept,
                "layout": "interleaved_pairs",
                "scale": 0.5 / std, "vae": args.vae, "std": std}, args.out)
    print(f"\nsaved {args.out}: {tuple(latents.shape)} over {len(kept)} classes")
    for i, nm in enumerate(kept):
        print(f"  {i} {nm:10s} {(labels == i).sum().item():>7,} views")


if __name__ == "__main__":
    main()
