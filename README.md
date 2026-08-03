# Diffusion — a 42M-parameter class-conditional latent diffusion model

One small model that generates 256×256 images in five domains — **faces, animals,
landscapes, churches, paintings** — selected by class label at sample time, with
classifier-free guidance.

Trained from scratch in **7 hours on a single rented RTX 4090** (~$6 of GPU time).

![samples](samples/all_classes.png)

## What this is

A compact reproduction of the training method in
[*Explorative Modeling: Unlocking a Third Pretraining Axis and End-to-End
Generation*](https://arxiv.org/abs/2607.27372) (arXiv 2607.27372), applied on top of an
[EDM](https://arxiv.org/abs/2206.00364) diffusion recipe in the latent space of a frozen
Stable-Diffusion VAE.

**Forward XM (hybrid mode).** Each training step draws *K* candidate noise samples for
every image, scores them all under `no_grad` with the timestep and class label held
fixed, and backpropagates only through the lowest-loss candidate. `--xm-k 1` recovers a
standard EDM baseline exactly, so the same script produces both arms of a controlled
comparison. This model was trained at **K = 2**.

The implementation follows the reference code's structure: candidates vary only in
noise, conditions are tiled rather than resampled, per-sample (not batch-mean) losses,
and the winning candidate is recomputed with gradients so exploration stays memory-cheap.

## Samples

All images below are unedited model output at 18 sampling steps, guidance 2.0.

| | |
|---|---|
| ![face](samples/face.png) | ![animal](samples/animal.png) |
| ![landscape](samples/landscape.png) | ![church](samples/church.png) |

![painting](samples/painting.png)

### Quality over training

![progression](samples/training_progression.png)

### Sampling steps vs quality

Eight steps is nearly indistinguishable from 18 and runs in ~1.5 s; four steps collapses.

![steps](samples/steps_comparison.png)

## Loss

![loss](samples/loss.png)

Final: train **0.5611**, held-out validation **0.5831**. Validation tracks train
throughout — no overfitting, which is expected given ~57 passes over 176k images.

Note the plateau: **36.5 % of the total improvement arrives in the first half of
training and 0.4 % in the second half.** Much of the EDM objective is an irreducible
noise floor — at high noise levels the optimal prediction is close to the dataset mean
regardless of model quality — so a flat loss curve understates late-training gains in
sharpness, which are visible in the progression strip above.

## Model

| | |
|---|---|
| architecture | UNet, 128 base channels, 4 res-blocks/level, self-attention at 16×16 |
| parameters | 42.1 M |
| operates on | 4×32×32 latents (`stabilityai/sd-vae-ft-mse`, frozen) |
| output | 256×256 RGB |
| conditioning | 5 classes + null token, CFG dropout 0.1 |
| training | EDM preconditioning, Forward XM K=2, batch 320, bf16, EMA 0.9993 |
| data | 176k images: FFHQ · AFHQ · LHQ · LSUN-church · WikiArt (40k cap per class) |

Weights are in `model/ema.pt` (Git LFS). The EMA weights are the ones to sample from.

## Usage

```bash
pip install -r requirements.txt
```

Generate a batch:

```bash
python train.py --sample-only --ckpt model/ema.pt --class landscape --cfg 2.0 --n-samples 16 --out-dir out
```

Or use the local web UI (subject picker, guidance and step sliders):

```bash
python serve.py --ckpt model/ema.pt --device cuda
```

Then open <http://localhost:7860>.

## Training your own

Encode datasets to latents once, then train:

```bash
python prepare_multi.py --per-class 40000 --out multi_latents.pt
python train.py --latents-file multi_latents.pt --xm-k 2 --batch-size 320 --run-name multi --max-hours 7
```

`--xm-k 1` gives the plain EDM baseline; `--e2e-pool C` switches to an experimental
one-step generator (see below). `--resume` continues from the last checkpoint with
optimizer and EMA state intact.

## Research notes

`research/` holds the small controlled experiments that shaped the design, run on a
32-mode synthetic dataset with matched wall-clock arms:

- **`exp_gate.py`** — best-of-K *noise* selection under the diffusion objective measured
  null against a matched EDM baseline, and σ-gating did not rescue it.
- **`exp_e2e.py`** — the paper's Algorithm 1 as an end-to-end one-step generator
  reproduces cleanly: K=1 collapses to the data mean (3 % mode coverage) and coverage
  rises monotonically with K (54 % at K=16) at equal fidelity.
- **`exp_pool.py`** — generating *C* candidates once per batch and letting every data
  point take its nearest (IMLE-style assignment) reached 97 % coverage at ~2.7× the
  throughput of per-point K=8. Toy-scale only; never validated on real images.

### Honest caveat

**No A/B was run at scale.** This model was trained with K=2 and no K=1 control, so
nothing here is evidence that exploration helped. Everything visible is equally
consistent with "latent diffusion works well," which was already known. The frozen VAE
supplies all texture and sharpness; the trained model only learns latent layout. Treat
the samples as a demonstration that the method trains stably at scale, not as a
replication of the paper's efficiency claims.

## License

Code MIT. Model weights are derived from public research datasets (FFHQ, AFHQ, LHQ,
LSUN, WikiArt) and a Stability AI VAE — check those licenses before commercial use.
