# Dual-Domain GAN for 4x Single-Image Super-Resolution — Phase 1

**Question:** does adding an FFT-magnitude discriminator `D_f` to a spatial PatchGAN `D_s` reduce
high-frequency error in GAN-based 4x super-resolution, and does the adversarial form matter compared with a
plain spectral loss? Three arms, trained from the same Stage-1 generator:

| Arm | Generator trained with |
|---|---|
| baseline | D_s |
| spectral_loss | D_s + spectral L1 loss (L_spec) |
| dual | D_s + D_f |

Primary metric **RSE_HF** (high-frequency error, lower is better), with LPIPS / PSNR / SSIM alongside.

**Phase 1 (this submission):** data pipeline, generator G, discriminators D_s and D_f, training code and the
pilot runs on DIV2K. Main training and test-set evaluation are Phase 2.

## Layout

```
docs/synopsis_CSE63.pdf   project synopsis
configs/default.yaml      all hyperparameters (spectral_stats.json: FFT normalisation statistics)
data.py                   training crops + evaluation sets   scripts/prepare_data.py  data preparation
models.py                 G (RRDBNet), D_s (PatchGAN), D_f (spectral discriminator)
losses.py                 spectral map, hinge, L1, VGG perceptual, spectral L1 loss
training_step.py          one D + G training step            train.py     Stage 1 / Stage 2 training
metrics.py                PSNR, SSIM, LPIPS, RSE, RSE_HF     evaluate.py  evaluation
utils/                    checkpoint, seed, colour/resize, run info, pretrained weights
run_protection/           checks every run uses approved settings and the same Stage-1 starting point
tests/                    CPU tests on synthetic data (metrics, models, losses, training step)
results/                  reference numbers and checks (see results/README.md)
docs/figures/             alignment and spectral-statistics figures
```

## Setup and tests

```bash
pip install -r requirements.txt
python -m pytest -q -m "not slow" tests/test_metrics.py
python -m pytest -q -m "not slow" tests/test_training.py
```

Training ran on Kaggle (Tesla T4 GPU).
