# Data, Format Specification, and Reproduction Guide

This guide documents the exact file formats, directory layout, dataset inventory, and commands needed to reproduce the experiments in **IHRUT (ICCV 2025)**.

## 1. Repository & Dataset Inventory

The Git repository directly bundles:
- LASIS sensor specification ([`datasets/my_dataset2/info.json`](../datasets/my_dataset2/info.json))
- Fitted physical degradation parameters ([`results/calibration/ZZ_1733764060.pkl`](../results/calibration/ZZ_1733764060.pkl))
- Pretrained **IHRUT-5** and **IHRUT-7** checkpoints and original training/evaluation logs under [`results/checkpoints/`](../results/checkpoints/)

Because the full hyperspectral and interferometric datasets exceed GitHub's single-file and repository size limits, all 10 lossless archives (with `MANIFEST.json` and `SHA256SUMS.txt`) are publicly hosted on Hugging Face at [`ysl2578548450/IHRUT-dataset`](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset) (see the download table in [`README.md`](../README.md#public-datasets--pretrained-models)). All `.tiff` cubes in those archives were losslessly re-encoded as `uint16`/`int16` + `zlib` and verified pixel-for-pixel (`np.array_equal`).

| Dataset Split | Role | Exact Files Required | Source |
| --- | --- | --- | --- |
| **HSOD-BIT Train (`hsod-train`)** | Synthetic training & validation (90%/10% split: 248 train / 28 val) | 276 HSI patches (`256 × 256 × 70` `.tiff`) in `train/HSI/hsod-train/`; optionally 276 paired `.raw` interferograms in `train/intf/hsod-train/` (needed for `--paired`) | [HSOD-BIT](https://github.com/anonymous0519/HSOD-BIT) |
| **HSOD-BIT Test (`hsod-test1`)** | Synthetic benchmark (Table 2, 6 scenes) | 6 HSIs (`256 × 2048 × 70` `.tiff`: `347-3-0`, `37-2-0`, `37-3-0`, `45-4-0`, `89-2-0`, `89-4-0`) and 6 paired `.raw` files (`ZZ_G4_<scene>.raw`) | [HSOD-BIT](https://github.com/anonymous0519/HSOD-BIT) |
| **Houston (`Houston`)** | Cross-domain synthetic benchmark (Table 2, 1 scene) | `Houston13-0-0.tiff` (`256 × 2048 × 70`) and `ZZ_G4_Houston13-0-0+0.raw` | [2013 IEEE GRSS DFC](https://www.grss-ieee.org/community/technical-committees/2013-ieee-grss-data-fusion-contest/) |
| **Real LASIS Test (`cali`)** | Real-data benchmark (Table 2: `DN1000`, `DN2000`, `DN3000`) | Measured `.fred` interferograms (`120 × 2048 × 256`) and matching reference `.tiff` HSIs (`120 × 2048 × 70`) | Real LASIS radiometric calibration captures |
| **Raw LASIS Calibration (`calibration`)** | Re-estimating `ZZ_*.pkl` from scratch (§3.2) | Absolute `.fred` (5 gains × 8 DN), relative `.fred` (5 gains × 8 DN), and reference absolute `.tif`/`.tiff` spectra (5 gains × 7 non-DARK DN) | Real LASIS radiometric calibration captures |
| **Extra: Chikusei (`chikusei`)** | Extended external scenes (not in Table 2) | 9 paired HSIs (`Chikusei-{0..8}-0.tiff`) and `.raw` files (`ZZ_G4_Chikusei-{0..8}-0.raw`); note raw TIFF values exceed `level = 4095` (up to ~9851) | External remote-sensing scene |
| **Extra: Qiao (`qiao`)** | Real-world qualitative captures (no GT, not in Table 2) | 8 measured `.raw` interferograms and 8 traditional decoded `.tiff` files (`*_begin1_scene1_VN.tiff`, not paired as ground truth in `MyDataset2`) | Real LASIS capture |

The supplement (§3.1) describes preparing 276 training patches from 46 HSOD-BIT training images using wavelet denoising, 0.5× spatial downsampling, wavelength interpolation to 70 bands (450–900 nm), and cropping, as well as preparing 6 test scenes from 4 held-out HSOD-BIT images and 1 Houston scene at `256 × 2048 × 70`. Reference preprocessing snippets are preserved in the [archived `main.py`](https://github.com/bit1120203554/IHRUT/blob/deb93c6d416dc149a1c8b8809aec22d0325bcf5b/main.py).

## 2. Directory Layout

Place the extracted dataset folders under `datasets/my_dataset2/` (or update `path.data` and `path.dataset` in [`config.json`](../config.json)):

```text
datasets/my_dataset2/
├── info.json
├── train/
│   ├── HSI/hsod-train/<patch>.tiff
│   └── intf/hsod-train/ZZ_G4_<patch>+<offset>.raw
├── test/
│   ├── HSI/
│   │   ├── hsod-test1/
│   │   │   ├── 347-3-0.tiff
│   │   │   ├── 37-2-0.tiff
│   │   │   ├── 37-3-0.tiff
│   │   │   ├── 45-4-0.tiff
│   │   │   ├── 89-2-0.tiff
│   │   │   └── 89-4-0.tiff
│   │   ├── Houston/
│   │   │   └── Houston13-0-0.tiff
│   │   └── cali/
│   │       ├── DN1000.tiff
│   │       ├── DN2000.tiff
│   │       └── DN3000.tiff
│   └── intf/
│       ├── hsod-test1/
│       │   ├── ZZ_G4_347-3-0.raw
│       │   ├── ZZ_G4_37-2-0.raw
│       │   ├── ZZ_G4_37-3-0.raw
│       │   ├── ZZ_G4_45-4-0.raw
│       │   ├── ZZ_G4_89-2-0.raw
│       │   └── ZZ_G4_89-4-0.raw
│       ├── Houston/
│       │   └── ZZ_G4_Houston13-0-0+0.raw
│       └── cali/
│           ├── 20191027_121437_manual_120f_VNIR_ZZ_G4_DN1000.fred
│           ├── 20191027_121117_manual_120f_VNIR_ZZ_G4_DN2000.fred
│           └── 20191027_120814_manual_120f_VNIR_ZZ_G4_DN3000.fred
└── calibration/                           # Optional: only required to re-fit ZZ_*.pkl
    ├── HSI/absolute/
    └── intf/
        ├── absolute/
        └── relative/
```

## 3. Binary & Image Format Details

- **HSI TIFF (`.tiff`)**: 70 wavelength planes stored in `(height, width, 70)` order as unsigned 16-bit integers (`uint16`). The loader transposes to `(70, height, width)` and normalizes by `level = 4095`.
- **Interferograms (`.raw` / `.fred`)**: Stored as unsigned 16-bit integers reshaped to `(height, 257, width)`. Each frame contains 1 header line followed by `L = 256` interferogram OPD samples. The width is `W = 2048` (`info.json`) during evaluation and `patch.W = 256` during paired training. Evaluation evaluates the valid sensor region of the first `max_W = 2000` columns.
- **Naming Convention**: `ZZ` denotes the bundled calibration mode, `G4` denotes gain level 4, and an optional `+<offset>` suffix encodes the starting column offset along the detector width. Real calibration captures pair with their reference HSIs via the `DN` identifier (e.g., `DN1000`, `DN2000`, `DN3000`).
- **Online vs. Paired Simulation**: By default, `main.py train` synthesizes interferograms online from prepared HSI patches using the physical degradation model (`ZZ_1733764060.pkl`). Pass `--paired` to load precomputed `.raw` training pairs. During evaluation, pass `--online-simulation` if only HSI `.tiff` files are present; omit it to evaluate on the exact paired `.raw`/`.fred` benchmark inputs.

## 4. Environment Installation & Verification

```bash
conda create -n ihrut python=3.11 pip -y
conda activate ihrut
# Choose the PyTorch wheel matching your CUDA driver or CPU environment (PyTorch >= 2.0, Python 3.10-3.13)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
```

Run the self-contained synthetic demo to verify the environment, simulator, and bundled checkpoints:

```bash
python main.py demo --stages 5 --device cpu
python main.py demo --stages 7 --device cuda
```

## 5. Exact Reproduction Commands

`main.py` supports `--model` values `ihrut` (default), `inv` ($\mathbf{F}'$), `fft`, `drunet`, `restormer`, `scunet`, `sst`, `sert`, `gapnet`, `padut`, `rdluf`, and `maun`. Checkpoints for `ihrut` (stages 5 & 7) are bundled in the Git repository; comparison and ablation checkpoints can be placed under `results/checkpoints/` with their original run directory names.

### Evaluating Models (Table 2)

```bash
# IHRUT-7 (default bundled checkpoint: ISR_IHRUT_4.24_7_hsod-train_1740139801_hsod-train_1740363592)
python main.py eval --model ihrut --stages 7 --dataset hsod-test1 --device cuda --save-output
python main.py eval --model ihrut --stages 7 --dataset Houston --device cuda --save-output
python main.py eval --model ihrut --stages 7 --dataset cali --scenes DN1000 DN2000 DN3000 --device cuda --save-output

# IHRUT-5 (default bundled checkpoint: ISR_IHRUT_4.24_5_hsod-train_1740034733)
python main.py eval --model ihrut --stages 5 --dataset hsod-test1 --device cuda --save-output
python main.py eval --model ihrut --stages 5 --dataset Houston --device cuda --save-output
python main.py eval --model ihrut --stages 5 --dataset cali --scenes DN1000 DN2000 DN3000 --device cuda --save-output

# Comparison baselines (requires the corresponding checkpoint under results/checkpoints/)
python main.py eval --model inv       --dataset hsod-test1 --device cuda
python main.py eval --model drunet    --dataset hsod-test1 --device cuda
python main.py eval --model restormer --dataset hsod-test1 --device cuda
python main.py eval --model scunet    --dataset hsod-test1 --device cuda
python main.py eval --model sst       --dataset hsod-test1 --device cuda
python main.py eval --model sert      --dataset hsod-test1 --device cuda
python main.py eval --model gapnet    --dataset hsod-test1 --device cuda
python main.py eval --model padut --stages 5 --dataset hsod-test1 --device cuda
python main.py eval --model rdluf --stages 3 --dataset hsod-test1 --device cuda
python main.py eval --model maun  --stages 7 --dataset hsod-test1 --device cuda
```

> **Note on evaluation width**: Learned models in Table 2 are evaluated on the first `max_W = 2000` columns as configured in `info.json`. The precomputed traditional baseline TIFFs under `results/output/{hsod-test1,Houston,cali}/traditional/` match Table 2 (`21.26 / 0.908`, `20.55 / 0.927`, `27.05 / 0.918`) when evaluated across all `2048` columns using:
>
> ```bash
> python main.py eval-traditional --dataset hsod-test1
> python main.py eval-traditional --dataset Houston
> python main.py eval-traditional --dataset cali --scenes DN1000 DN2000 DN3000
> ```

Additional utilities in `main.py`:

```bash
# Fit new physical degradation parameters from datasets/my_dataset2/calibration/
python main.py calibrate --mode ZZ

# Measure total PyTorch parameters and thop MACs on a 256x256 input
python main.py complexity --model ihrut --stages 5 --device cuda
```

### Verified Baseline Checkpoints (Mapping to Table 2)

| CLI Flag | Checkpoint Directory | `hsod-test1` | `Houston` | `cali` (`DN1000/2000/3000`) |
| --- | --- | :---: | :---: | :---: |
| `--model drunet` | `ISR_FFT_ResUNet_1_hsod-train_1736827951` | 35.13 / 0.976 | 30.99 / 0.985 | 32.64 / 0.972 |
| `--model restormer` | `ISR_FFT_Restormer_1_hsod-train_1736828046` | 28.48 / 0.913 | 25.54 / 0.944 | 29.13 / 0.856 |
| `--model scunet` | `ISR_FFT_SCUNet_1_hsod-train_1736826913` | 35.18 / 0.974 | 31.57 / 0.985 | 32.35 / 0.965 |
| `--model sst` | `ISR_FFT_SST_1_hsod-train_1736913233` | 28.81 / 0.938 | 25.09 / 0.956 | 28.79 / 0.898 |
| `--model sert` | `ISR_FFT_SERT_1_hsod-train_1736777233` | 35.15 / 0.949 | 31.76 / 0.970 | 34.29 / 0.918 |
| `--model gapnet` | `ISR_GAPNet__0_hsod-train_1736913451` | 19.94 / 0.603 | 18.58 / 0.656 | 19.19 / 0.474 |
| `--model padut --stages 5` | `ISR_PADUT__5_hsod-train_1736827842` | 38.34 / 0.984 | 31.74 / 0.991 | 29.79 / 0.984 |
| `--model rdluf --stages 3` | `ISR_mixs2__3_hsod-train_1736925658` | 42.70 / 0.982 | 38.47 / 0.991 | 37.62 / 0.975 |
| `--model maun --stages 7` | `ISR_MAUN__7_hsod-train_1737167242_hsod-train_1737466149_hsod-train_1737535689` | 43.33 / 0.988 | 39.72 / 0.995 | 38.15 / 0.993 |
| `--model ihrut --stages 5` | `ISR_IHRUT_4.24_5_hsod-train_1740034733` | 44.25 / 0.988 | 39.72 / 0.994 | 39.46 / 0.992 |
| `--model ihrut --stages 7` | `ISR_IHRUT_4.24_7_hsod-train_1740139801_hsod-train_1740363592` | 44.30 / 0.988 | 39.86 / 0.995 | 39.61 / 0.992 |

### Expected Reference Scores (Table 2)

| Model | `hsod-test1` (6 scenes avg) | `Houston` (1 scene) | `cali` (`DN1000`/`DN2000`/`DN3000` avg) |
| --- | :---: | :---: | :---: |
| IHRUT-5 | 44.25 dB / 0.988 | 39.73 dB / 0.994 | 39.46 dB / 0.992 |
| IHRUT-7 | 44.30 dB / 0.988 | 39.86 dB / 0.995 | 39.61 dB / 0.992 |

### Training From Scratch

```bash
# Online physical degradation simulation (default)
python main.py train --dataset hsod-train --stages 5 --device cuda
python main.py train --dataset hsod-train --stages 7 --device cuda

# Exact precomputed paired training interferograms
python main.py train --dataset hsod-train --stages 5 --paired --device cuda
```

Training uses Adam (`lr=1e-4`, `betas=(0.9, 0.999)`), L1 loss, batch size 1, and 300 epochs with linear warm-up and cosine annealing (trained on a single RTX 3090 in the paper). Pass `--checkpoint <run_dir_name>` to resume training from an existing run under `results/checkpoints/`.
