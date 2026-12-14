# results/

All numbers use DIV2K validation images (0801-0900) only.

| Path | What it is |
|---|---|
| `reference_div2k_val/init_RRDB_PSNR/` | The starting generator (pretrained RRDB_PSNR_x4, before GAN training): PSNR / SSIM / LPIPS / RSE / RSE_HF per image (`per_image.csv`) and means (`summary.json`). Trained models are compared against this. |
| `reference_div2k_val/bicubic/` | Same for plain bicubic x4 upscaling. |
| `checks/gpu_t4/` | 19/19 checks passed on a Tesla T4 GPU (`REPORT.md`). |
| `checks/visual/` | Labelled image grids, 4x alignment and colour contact sheets, written visual inspection. |
