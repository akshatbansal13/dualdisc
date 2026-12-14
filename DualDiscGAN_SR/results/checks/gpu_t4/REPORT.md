# GPU validation report: PASS

- Run: `20261203T180453Z`  |  expected commit: `b663e3e102e166566102c0c6046e23f4deaa509d`
- PASS 19 / FAIL 0 / NOT RUN 0 (of 19)

| # | Check | Phase | Status | Detail |
|---|---|---|---|---|
| 1 | `gpu_is_t4`: CUDA GPU present and it is a Tesla T4 (nvidia-smi) | env | **PASS** | Tesla T4, 15360 MiB, 580.82.07 |
| 2 | `drive_zip_found`: Google Drive mounted and DualDiscGAN_SR_code.zip found | env | **PASS** | /content/drive/MyDrive/DualDiscGAN_SR/DualDiscGAN_SR_code.zip (1,735,972 bytes); results -> /content/drive/MyDrive/DualDiscGAN_SR/gpu_validation/20261203T180453Z |
| 3 | `zip_commit_verified`: ZIP commit == EXPECTED_COMMIT; required files present | env | **PASS** | commit b663e3e102e166566102c0c6046e23f4deaa509d, 78 entries, required files present |
| 4 | `project_extracted`: Project extracted to local disk | env | **PASS** | /content/DualDiscGAN_SR (stale result JSONs from the ZIP removed) |
| 5 | `deps_installed`: pip install -r requirements.txt succeeded | env | **PASS** | pip exit code 0 (dependency-conflict warnings about unrelated Colab packages are expected) |
| 6 | `deps_match_pins`: Installed versions equal the pins in requirements.txt | env | **PASS** | 13 packages match the pins |
| 7 | `torch_cuda_t4`: torch sees CUDA, device is a T4, torch==2.6.0, fp16 matmul works | env | **PASS** | torch 2.6.0+cu124 CUDA 12.4 on Tesla T4 (15.6 GB, sm_75) |
| 8 | `pretrained_sha256_verified`: Init + external ESRGAN downloaded, SHA-256 verified | phase2 | **PASS** | init f372b59f… and external 65fece06… verified by SHA-256 |
| 9 | `init_strict_load`: Frozen init loads strictly into RRDBNet (no missing/unexpected keys) | phase2 | **PASS** | 702 tensors, 16,697,987 params, arch {'nb': 23, 'nf': 64, 'gc': 32, 'in_nc': 3, 'out_nc': 3, 'has_two_upconvs': True} |
| 10 | `unit_tests_quick_suite`: pytest -m 'not slow': 0 failures, 0 errors | phase3 | **PASS** | 55 passed, 7 skipped (DIV2K not staged here: ['test_counts_and_4x_sizes[div2k_train-800]', 'test_counts_and_4x_sizes[div2k_valid-100]', 'test_counts_and_4x_sizes[bsd100-100]', 'test_counts_and_4x_sizes[urban100-100]', 'test_real_batch_shapes_ranges', 'test_eval_dataset_loads', 'test_manifest_sample' |
| 11 | `p2_generator_vram_profile`: Generator params + peak VRAM at training crop, fp16 and fp32, on CUDA | phase2 | **PASS** | 16,697,987 params; fp16_mb16: 2.26 GB alloc, 2.47 GB reserved, 61.0 samples/s; fp32_mb16: 4.29 GB alloc, 4.63 GB reserved, 36.1 samples/s |
| 12 | `p3_step_profile_all_arms`: Full training step profiled on CUDA for baseline, spectral_loss, dual | phase3 | **PASS** | 12 runs on Tesla T4; arms ok {'baseline': True, 'spectral_loss': True, 'dual': True} |
| 13 | `p3_microbatch_selected`: A microbatch fits all arms within 85% of GPU memory | phase3 | **PASS** | microbatch 16 (fitting: [2, 4, 8, 16]; fastest microbatch whose peak reserved <= 0.85 x GPU memory in ALL arms) |
| 14 | `p3_fft_fp32_under_autocast`: spectral FFT stays float32 under CUDA fp16 autocast | phase3 | **PASS** | {"dtype_under_autocast": "torch.float32", "max_abs_diff_vs_fp32": 0.0, "ok": true, "seconds": 0.2886655330657959} |
| 15 | `p3_grad_flow_cuda_amp`: Gradients reach SR through D_f and L_spec on CUDA (finite, non-zero) | phase3 | **PASS** | {"df_grad_abs_sum": 1.783260703086853, "lspec_grad_abs_sum": 6.292458534240723, "finite": true, "ok": true, "seconds": 2.398726463317871} |
| 16 | `p3_fp16_200_baseline`: 200 real CUDA fp16 steps, full size, baseline arm | phase3 | **PASS** | 200 steps, mb 16, nonfinite steps 0, skipped G steps 1/20, params finite True, init loaded True, 0.44 s/it, peak 2.66 GB |
| 17 | `p3_fp16_200_spectral_loss`: 200 real CUDA fp16 steps, full size, spectral_loss arm | phase3 | **PASS** | 200 steps, mb 16, nonfinite steps 0, skipped G steps 2/20, params finite True, init loaded True, 0.45 s/it, peak 2.66 GB |
| 18 | `p3_fp16_200_dual`: 200 real CUDA fp16 steps, full size, dual arm | phase3 | **PASS** | 200 steps, mb 16, nonfinite steps 0, skipped G steps 1/20, params finite True, init loaded True, 0.48 s/it, peak 2.70 GB |
| 19 | `results_saved_to_drive`: All result JSONs copied to Drive and SHA-256 verified | env | **PASS** | 3 files in /content/drive/MyDrive/DualDiscGAN_SR/gpu_validation/20261203T180453Z/results (SHA-256 verified) |

## Key numbers

```json
{
  "nvidia_smi": "Tesla T4, 15360 MiB, 580.82.07",
  "zip": {
    "commit": "b663e3e102e166566102c0c6046e23f4deaa509d",
    "sha256": "6670b600b9d6936e95fef2078399fb2439165961f5e34e904ca140f922631a19",
    "files": 78
  },
  "installed_versions": {
    "torch": "2.6.0",
    "torchvision": "0.21.0",
    "numpy": "2.2.6",
    "pillow": "11.2.1",
    "opencv-python-headless": "4.11.0.86",
    "PyYAML": "6.0.2",
    "scikit-image": "0.25.2",
    "scipy": "1.15.3",
    "matplotlib": "3.10.3",
    "lpips": "0.1.4",
    "pytorch-fid": "0.3.0",
    "tqdm": "4.67.1",
    "pytest": "8.3.5"
  },
  "torch_cuda": {
    "torch": "2.6.0+cu124",
    "cuda_build": "12.4",
    "cuda_available": true,
    "device": "Tesla T4",
    "capability": [
      7,
      5
    ],
    "total_GB": 15.637086208,
    "cudnn": 90100,
    "fp16_matmul_finite": true
  },
  "p2_generator": {
    "num_params": 16697987,
    "gpu": "Tesla T4",
    "runs": {
      "fp16_mb1": "0.42 GB alloc, 0.44 GB reserved, 6.1 samples/s",
      "fp16_mb2": "0.55 GB alloc, 0.57 GB reserved, 12.0 samples/s",
      "fp16_mb4": "0.80 GB alloc, 0.85 GB reserved, 23.9 samples/s",
      "fp16_mb8": "1.30 GB alloc, 1.40 GB reserved, 40.4 samples/s",
      "fp16_mb16": "2.26 GB alloc, 2.47 GB reserved, 61.0 samples/s",
      "fp32_mb1": "0.50 GB alloc, 0.54 GB reserved, 8.6 samples/s",
      "fp32_mb2": "0.74 GB alloc, 0.83 GB reserved, 17.2 samples/s",
      "fp32_mb4": "1.24 GB alloc, 1.38 GB reserved, 31.3 samples/s",
      "fp32_mb8": "2.26 GB alloc, 2.45 GB reserved, 29.9 samples/s",
      "fp32_mb16": "4.29 GB alloc, 4.63 GB reserved, 36.1 samples/s"
    }
  },
  "p3_step_profile": {
    "baseline_mb16": "2.358 it/s, peak 2.73 GB reserved",
    "spectral_loss_mb16": "2.408 it/s, peak 2.73 GB reserved",
    "dual_mb16": "2.260 it/s, peak 2.77 GB reserved",
    "baseline_mb8": "1.900 it/s, peak 1.69 GB reserved",
    "spectral_loss_mb8": "1.675 it/s, peak 1.70 GB reserved",
    "dual_mb8": "1.786 it/s, peak 1.74 GB reserved",
    "baseline_mb4": "0.965 it/s, peak 1.09 GB reserved",
    "spectral_loss_mb4": "0.984 it/s, peak 1.09 GB reserved",
    "dual_mb4": "0.938 it/s, peak 1.12 GB reserved",
    "baseline_mb2": "0.508 it/s, peak 0.80 GB reserved",
    "spectral_loss_mb2": "0.474 it/s, peak 0.80 GB reserved",
    "dual_mb2": "0.470 it/s, peak 0.83 GB reserved"
  },
  "recommended_microbatch": 16,
  "p3_gpu_check": {
    "fft_fp32_under_autocast": {
      "dtype_under_autocast": "torch.float32",
      "max_abs_diff_vs_fp32": 0.0,
      "ok": true,
      "seconds": 0.2886655330657959
    },
    "grad_flow_cuda_amp": {
      "df_grad_abs_sum": 1.783260703086853,
      "lspec_grad_abs_sum": 6.292458534240723,
      "finite": true,
      "ok": true,
      "seconds": 2.398726463317871
    },
    "fp16_200_steps_baseline": {
      "nonfinite_steps": [],
      "num_nonfinite_steps": 0,
      "skipped_g_steps": 1,
      "max_skipped_allowed": 20,
      "params_finite": true,
      "sec_per_iter": 0.4409636747837067,
      "peak_allocated_GB": 2.661753856,
      "final_scale_g": 32768.0,
      "init_loaded": true,
      "final_losses": {
        "d_s/loss": 0.03455638885498047,
        "d_s/real_logit": 1.8281712532043457,
        "d_s/fake_logit": -1.8311724662780762,
        "g/l1_raw": 0.30005741119384766,
        "g/l1_w": 0.003000573953613639,
        "g/vgg_raw": 0.4654673635959625,
        "g/vgg_w": 0.4654673635959625,
        "g/adv_s_raw": 2.116140127182007,
        "g/adv_s_w": 0.010580700822174549,
        "g/total": 0.47904863953590393,
        "g/step_skipped": 0.0,
        "g/grad_norm_preclip": 4.27653694152832
      },
      "ok": true,
      "seconds": 88.62904191017151
    },
    "fp16_200_steps_spectral_loss": {
      "nonfinite_steps": [],
      "num_nonfinite_steps": 0,
      "skipped_g_steps": 2,
      "max_skipped_allowed": 20,
      "params_finite": true,
      "sec_per_iter": 0.45133362531661986,
      "peak_allocated_GB": 2.661753856,
      "final_scale_g": 16384.0,
      "init_loaded": true,
      "final_losses": {
        "d_s/loss": 0.1997464895248413,
        "d_s/real_logit": 1.653703212738037,
        "d_s/fake_logit": -0.9313842058181763,
        "g/l1_raw": 0.3126070499420166,
        "g/l1_w": 0.0031260703690350056,
        "g/vgg_raw": 0.4836867153644562,
        "g/vgg_w": 0.4836867153644562,
        "g/adv_s_raw": 1.3700413703918457,
        "g/adv_s_w": 0.006850206758826971,
        "g/spec_raw": 1.1519293785095215,
        "g/spec_w": 0.011461697518825531,
        "g/total": 0.5051246881484985,
        "g/step_skipped": 0.0,
        "g/grad_norm_preclip": 6.648771286010742
      },
      "ok": true,
      "seconds": 90.84868288040161
    },
    "fp16_200_steps_dual": {
      "nonfinite_steps": [],
      "num_nonfinite_steps": 0,
      "skipped_g_steps": 1,
      "max_skipped_allowed": 20,
      "params_finite": true,
      "sec_per_iter": 0.4755357348918915,
      "peak_allocated_GB": 2.700235264,
      "final_scale_g": 32768.0,
      "init_loaded": true,
      "final_losses": {
        "d_s/loss": 0.09208780527114868,
        "d_s/real_logit": 2.739276885986328,
        "d_s/fake_logit": -1.2534160614013672,
        "d_f/loss": 0.0,
        "d_f/real_logit": 1.04937744140625,
        "d_f/fake_logit": -1.79888916015625,
        "g/l1_raw": 0.3022953271865845,
        "g/l1_w": 0.0030229531694203615,
        "g/vgg_raw": 0.4823445975780487,
        "g/vgg_w": 0.4823445975780487,
        "g/adv_s_raw": 1.3605866432189941,
        "g/adv_s_w": 0.006802933290600777,
        "g/adv_f_raw": 1.81884765625,
        "g/adv_f_w": 0.0009048767387866974,
        "g/total": 0.4930753707885742,
        "g/step_skipped": 0.0,
        "g/grad_norm_preclip": 9.357540130615234
      },
      "ok": true,
      "seconds": 95.60596346855164
    }
  },
  "drive_results": {
    "results/phase2/profile_generator.json": "d3270f48ac65314315717c38fdf5ef4cda67d3775fe784348d856551b02c712a",
    "results/phase3/profile_step.json": "02c56a4b5021c44d0b6d68492c127b87d4e2c49e2dbc93072f9b58d1e7a747b5",
    "results/phase3/gpu_check.json": "477257b8b4716ccbd2f96d1313e3d16a051aaaf66bc7e91d0f58df4ece9db1b6"
  }
}
```
