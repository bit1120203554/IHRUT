<div align="center">

# Physical Degradation Model-Guided Interferometric Hyperspectral Reconstruction with Unfolding Transformer

<h3>Official PyTorch Implementation of <b>IHRUT</b> (ICCV 2025)</h3>

<p>
  <b>Yuansheng Li</b><sup>1</sup> &nbsp;&middot;&nbsp;
  <b>Yunhao Zou</b><sup>1</sup> &nbsp;&middot;&nbsp;
  <b>Linwei Chen</b><sup>1</sup> &nbsp;&middot;&nbsp;
  <b>Ying Fu</b><sup>1*</sup>
</p>

<p>
  <sup>1</sup>Beijing Institute of Technology &nbsp;&nbsp;
  (<sup>*</sup>Corresponding author: <a href="mailto:fuying@bit.edu.cn">fuying@bit.edu.cn</a>)
</p>

<p>
  <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Li_Physical_Degradation_Model-Guided_Interferometric_Hyperspectral_Reconstruction_with_Unfolding_Transformer_ICCV_2025_paper.html">
    <img src="https://img.shields.io/badge/ICCV%202025-Paper-0052cc?style=flat-square&logo=ieee&logoColor=white" alt="ICCV 2025 Paper">
  </a>
  <a href="https://openaccess.thecvf.com/content/ICCV2025/supplemental/Li_Physical_Degradation_Model-Guided_ICCV_2025_supplemental.pdf">
    <img src="https://img.shields.io/badge/ICCV%202025-Supplement-1f7a8c?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="ICCV 2025 Supplement">
  </a>
  <a href="https://arxiv.org/abs/2506.21880">
    <img src="https://img.shields.io/badge/arXiv-2506.21880-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv">
  </a>
  <a href="https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset">
    <img src="https://img.shields.io/badge/Hugging%20Face-Full%20Dataset%20%2823%20GB%29-ffd21e?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Dataset">
  </a>
  <a href="https://github.com/bit1120203554/IHRUT/issues">
    <img src="https://img.shields.io/badge/Reproduction%20%26%20Discussion-Welcome-ff8c00?style=flat-square&logo=github&logoColor=white" alt="Discussion Welcome">
  </a>
</p>

<p>
  <a href="#release-status">Open Data &amp; Reproducibility</a> &bull;
  <a href="#overview">Overview</a> &bull;
  <a href="#quick-start">Quick Start</a> &bull;
  <a href="#public-datasets--pretrained-models">Datasets &amp; Weights</a> &bull;
  <a href="#reproducing-paper-results">Reproduction</a> &bull;
  <a href="#benchmark-results">Results</a> &bull;
  <a href="#citation">Citation</a>
</p>

</div>

---

> [!IMPORTANT]
> **Full Code, Calibration Parameters, Pretrained Weights & Datasets Are Publicly Released — Reproduction and Discussion Warmly Welcomed!**
>
> We are committed to transparent, verifiable research. All components required to reproduce the paper—including the **complete source code**, **fitted LASIS physical degradation parameters**, **pretrained IHRUT-5 & IHRUT-7 checkpoints**, **training logs**, and **full prepared training/testing/real LASIS calibration datasets**—are openly released for the community.
>
> - **Want a 1-minute sanity check?** Run `python main.py demo --stages 5 --device cpu` right after cloning—no external dataset download is required.
> - **Want to verify every number in Table 2?** Download the prepared test datasets below and run our one-line evaluation commands with the bundled checkpoints.
> - **Found an issue, discrepancy, or have a question?** Please open a [GitHub Issue](https://github.com/bit1120203554/IHRUT/issues) or email us directly. We actively welcome independent reproduction, inspection, and technical discussion!

### Release Status

- [x] **Source Code**: Full degradation model, calibration pipeline, IHRUT-5/7 & all Table 2 comparison architectures, and unified CLI (`main.py {demo,eval,train,calibrate,complexity,eval-traditional}`)
- [x] **Calibration Parameters**: Bundled LASIS physical parameters ([`ZZ_1733764060.pkl`](results/calibration/ZZ_1733764060.pkl)) and sensor specification ([`info.json`](datasets/my_dataset2/info.json))
- [x] **Pretrained Weights & Logs**: Bundled **IHRUT-5** and **IHRUT-7** checkpoints (epoch 300) together with original training & evaluation logs
- [x] **Full Benchmark Datasets**: Publicly released on [Hugging Face](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset) as 10 verified lossless archives (`48.31 GB` raw → `23.02 GB` compressed, with `SHA256SUMS.txt` and `MANIFEST.json`)

---

## Overview

Interferometric Hyperspectral Imaging (IHI), exemplified by the Large-Aperture Static Imaging Spectrometer (LASIS), offers high optical throughput and fine spectral resolution for remote sensing, yet suffers from severe optical and electronic degradation (column-dependent stripe patterns, phase/response distortions, shot noise, dark current, and readout noise) and a scarcity of paired training data.

This work addresses both challenges in a unified physics-guided pipeline:

1. **Physical IHI Degradation Model & Calibration Pipeline**: Models LASIS imaging into two tractable stages—**optical degradation** ($\mathbf{A}, \boldsymbol{\beta}, \mathbf{M}$) and **electronic degradation** ($\mathbf{K}, \mathbf{D}, \boldsymbol{\sigma}_{\text{read}}$, electronic gain $e$)—enabling parameter estimation from radiometric calibration measurements and realistic interferogram synthesis from clean HSIs.
2. **IHRUT (Interferometric Hyperspectral Reconstruction Unfolding Transformer)**: Embeds the physical forward/inverse operators ($\mathbf{F}, \mathbf{F}'$) into a lightweight deep unfolding transformer equipped with **Stripe Pattern Enhancement (SPE)** attention, an **Adaptive Momentum Data Module**, and a **Lightweight Cross-Stage Prior Module**.

<div align="center">
  <img src="assets/framework.png" width="96%" alt="Overall Research Framework and Physical Degradation Model">
  <p><em>Figure 1. Overall physics-guided IHI reconstruction pipeline (a) and the two-stage optical &amp; electronic degradation model (b).</em></p>
</div>

<div align="center">
  <img src="assets/architecture.png" width="96%" alt="IHRUT Network Architecture">
  <p><em>Figure 2. Architecture of IHRUT: (a) unfolding framework, (b) adaptive momentum data module, (c) lightweight cross-stage prior module, and (d) Stripe Pattern Enhancement (SPE) attention.</em></p>
</div>

---

## Quick Start

### 1. Environment Setup

Clone the repository and install dependencies. PyTorch should be installed according to your local CUDA / CPU environment (see the [official PyTorch guide](https://pytorch.org/get-started/locally/)). Dependencies use relaxed version ranges compatible with **Python 3.10–3.13** and **PyTorch >= 2.0** (verified on Python 3.13, PyTorch 2.15, CUDA 13.2).

```bash
git clone https://github.com/bit1120203554/IHRUT.git
cd IHRUT

conda create -n ihrut python=3.11 -y
conda activate ihrut

# Install PyTorch matching your GPU driver or CPU (example for CUDA 12.x; see pytorch.org for CUDA 11.8/13.x or CPU)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Verify PyTorch and GPU availability:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

### 2. One-Command Self-Contained Demo (No Dataset Required)

You can immediately verify the physical simulator, bundled LASIS calibration parameters, and pretrained checkpoints on a generated hyperspectral test scene:

```bash
# Run 5-stage IHRUT on CPU (~15 seconds)
python main.py demo --stages 5 --device cpu

# Run 7-stage IHRUT on GPU
python main.py demo --stages 7 --device cuda
```

Expected output (CPU, `IHRUT-5`):

```text
all seeds: 1234
IHRUT-5 on cpu: (1, 256, 32, 32) -> (1, 70, 32, 32)
Synthetic demo PSNR 35.84 dB, SSIM 0.9776
```

---

## Public Datasets & Pretrained Models

All datasets and pretrained checkpoints are publicly available to ensure complete, end-to-end reproducibility.

### Bundled in This Repository

| Artifact | Description | Location |
| --- | --- | --- |
| **LASIS Sensor Spec** | Wavelengths (70 bands, 450–900 nm), OPD step, sensor geometry (`256 × 2048`) | [`datasets/my_dataset2/info.json`](datasets/my_dataset2/info.json) |
| **Calibration Parameters** | Fitted LASIS optical & electronic degradation parameters (`ZZ`, gains `G1`–`G5`) | [`results/calibration/ZZ_1733764060.pkl`](results/calibration/ZZ_1733764060.pkl) |
| **IHRUT-5 Checkpoint** | Pretrained 5-stage model (300 epochs) + original training/eval log | [`ISR_IHRUT_4.24_5_...`](results/checkpoints/ISR_IHRUT_4.24_5_hsod-train_1740034733/model_latest.pth) |
| **IHRUT-7 Checkpoint** | Pretrained 7-stage model (300 epochs) + original training/eval log | [`ISR_IHRUT_4.24_7_...`](results/checkpoints/ISR_IHRUT_4.24_7_hsod-train_1740139801_hsod-train_1740363592/model_latest.pth) |

> [!NOTE]
> The bundled calibration file (`.pkl`) and legacy PyTorch checkpoints (`.pth`) use Python pickle serialization; load them only from this official repository or verified mirrors.

### Full Open Dataset Release

> [!TIP]
> All 10 lossless archives (**834 files**, **48.31 GB raw → 23.02 GB compressed**, every TIFF verified pixel-for-pixel) are publicly hosted on **[Hugging Face (`ysl2578548450/IHRUT-dataset`)](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset)** with [`MANIFEST.json`](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset/resolve/main/MANIFEST.json) and [`SHA256SUMS.txt`](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset/resolve/main/SHA256SUMS.txt).

| Dataset Split | Contents & Format | Size | Purpose | Download |
| --- | --- | ---: | --- | --- |
| **HSOD-BIT Test (`hsod-test1`)** | 6 scenes (`256 × 2048 × 70` `.tiff` + paired simulated `.raw` interferograms) | 1.54 GB | Reproduce Table 2 (HSOD-BIT) | [`hsod-test1.zip`](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset/resolve/main/hsod-test1.zip) |
| **Houston Test (`Houston`)** | 1 cross-domain scene (`256 × 2048 × 70` `.tiff` + paired `.raw` interferogram) | 0.27 GB | Reproduce Table 2 (Houston) | [`Houston.zip`](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset/resolve/main/Houston.zip) |
| **Real LASIS Test (`cali`)** | Real LASIS interferograms (`120 × 2048 × 256` `.fred`) + reference HSIs (`DN1000`, `DN2000`, `DN3000`, and full DN series) | 0.51 GB | Reproduce Table 2 (Real Calibration) | [`cali.zip`](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset/resolve/main/cali.zip) |
| **HSOD-BIT Train HSI (`hsod-train-hsi`)** | 276 prepared HSI patches (`256 × 256 × 70` `.tiff`) | 1.79 GB | Train from scratch (online simulation) | [`hsod-train-hsi.zip`](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset/resolve/main/hsod-train-hsi.zip) |
| **HSOD-BIT Train Intf (`hsod-train-intf`)** | 276 paired precomputed `.raw` interferograms | 6.65 GB | Optional (`--paired` training) | [`hsod-train-intf.zip`](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset/resolve/main/hsod-train-intf.zip) |
| **Raw LASIS Calibration (`calibration`)** | Absolute & relative radiometric calibration series (`G1`–`G5`, `DARK`–`DN3500`, 115 files) | 5.83 GB | Re-estimate physical degradation parameters (`main.py calibrate`) | [`calibration.zip`](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset/resolve/main/calibration.zip) |
| **Extra Test: Chikusei (`chikusei`)** | 9 paired scenes (`Chikusei-{0..8}-0.tiff` + `.raw`, not in Table 2; raw values exceed `4095`) | 2.30 GB | Optional extended evaluation | [`chikusei.zip`](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset/resolve/main/chikusei.zip) |
| **Extra Test: Qiao (`qiao`)** | 8 real LASIS `.raw` captures + traditional decoded `.tiff` previews (no GT) | 1.73 GB | Optional real-world qualitative tests | [`qiao.zip`](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset/resolve/main/qiao.zip) |
| **Baseline & Ablation Checkpoints** | Table 2 comparison models (DRUNet, Restormer, SCUNet, SST, SERT, GAP-Net, PADUT-3/5, RDLUF-3, MAUN-3/5/6/7) + Table 3/4 ablation runs (25 dirs) | 1.81 GB | Optional full reproduction archive | [`baselines_checkpoints.zip`](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset/resolve/main/baselines_checkpoints.zip) |
| **Traditional Outputs** | Traditional baseline reconstructions for `hsod-test1`, `Houston`, and `cali` | 0.58 GB | Reproduce Table 2 (Traditional) via `main.py eval-traditional` | [`traditional_outputs.zip`](https://huggingface.co/datasets/ysl2578548450/IHRUT-dataset/resolve/main/traditional_outputs.zip) |

Download with the Hugging Face CLI and extract directly into the cloned `IHRUT/` root (archives already contain `datasets/...` and `results/...` relative paths):

```bash
pip install -U huggingface_hub
hf download ysl2578548450/IHRUT-dataset hsod-test1.zip Houston.zip cali.zip SHA256SUMS.txt \
  --repo-type dataset --local-dir ./downloads
cd downloads && sha256sum -c --ignore-missing SHA256SUMS.txt && cd ..
unzip downloads/hsod-test1.zip -d .
unzip downloads/Houston.zip -d .
unzip downloads/cali.zip -d .
```

*Upstream source datasets*: [HSOD-BIT](https://github.com/anonymous0519/HSOD-BIT) &middot; [2013 IEEE GRSS Data Fusion Contest (Houston)](https://www.grss-ieee.org/community/technical-committees/2013-ieee-grss-data-fusion-contest/).

### Expected Directory Layout

Extract the downloaded dataset archives directly into `datasets/my_dataset2/` (or adjust `path.data` / `path.dataset` in [`config.json`](config.json)):

```text
datasets/my_dataset2/
├── info.json                                  # Already included in repo
├── train/
│   ├── HSI/hsod-train/<patch>.tiff            # 276 training/val HSI patches (256 × 256 × 70)
│   └── intf/hsod-train/ZZ_G4_<patch>+<offset>.raw  # Optional (required only with --paired)
├── test/
│   ├── HSI/
│   │   ├── hsod-test1/<scene>.tiff            # 6 scenes: 347-3-0, 37-2-0, 37-3-0, 45-4-0, 89-2-0, 89-4-0
│   │   ├── Houston/Houston13-0-0.tiff         # 1 cross-domain remote sensing scene
│   │   └── cali/DN{1000,2000,3000}.tiff       # Reference HSIs for real LASIS calibration captures
│   └── intf/
│       ├── hsod-test1/ZZ_G4_<scene>.raw       # Paired simulated interferograms
│       ├── Houston/ZZ_G4_Houston13-0-0+0.raw
│       └── cali/20191027_*_VNIR_ZZ_G4_DN*.fred
└── calibration/                               # Optional: only needed to re-run parameter fitting
    ├── HSI/absolute/
    └── intf/{absolute,relative}/
```

For detailed file format specifications (`.tiff`, `.raw`, `.fred`), preprocessing steps, and scene naming rules, see [`docs/reproduction.md`](docs/reproduction.md).

---

## Reproducing Paper Results

### Evaluate Pretrained Models (Table 2)

By default, `main.py eval` supports **all 12 physics/learning models in Table 2** via `--model` (`ihrut`, `inv`, `fft`, `drunet`, `restormer`, `scunet`, `sst`, `sert`, `gapnet`, `padut`, `rdluf`, `maun`) and automatically picks the matching checkpoint (when released under `results/checkpoints/`). Evaluation logs and optional reconstructed `.tiff` cubes / RGB previews are saved under `results/output/<dataset>/<run>/`.

```bash
# IHRUT-7 on all three benchmarks (switch --stages 7 to 5 for IHRUT-5)
python main.py eval --model ihrut --stages 7 --dataset hsod-test1 --device cuda --save-output
python main.py eval --model ihrut --stages 7 --dataset Houston --device cuda --save-output
python main.py eval --model ihrut --stages 7 --dataset cali --scenes DN1000 DN2000 DN3000 --device cuda --save-output

# Reproduce any Table 2 comparison baseline (once baseline checkpoints are placed in results/checkpoints/)
python main.py eval --model inv       --dataset cali --scenes DN1000 DN2000 DN3000 --device cuda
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

> Add `--online-simulation` to synthesize fresh interferograms on the fly from prepared HSI `.tiff` files. Precomputed traditional baseline outputs (`results/output/{hsod-test1,Houston,cali}/traditional/`) can be scored directly across all 2048 detector columns:

```bash
# Reproduce Table 2 (Traditional)
python main.py eval-traditional --dataset hsod-test1
python main.py eval-traditional --dataset Houston
python main.py eval-traditional --dataset cali --scenes DN1000 DN2000 DN3000

# Measure parameter count and thop MACs on a 256x256 synthetic input (requires optional thop)
python main.py complexity --model ihrut --stages 5 --device cuda

# Re-fit LASIS physical degradation parameters from datasets/my_dataset2/calibration/
python main.py calibrate --mode ZZ
```

### Train From Scratch

The paper trains with Adam ($\beta_1=0.9, \beta_2=0.999$), L1 loss, batch size 1, initial learning rate `1e-4`, linear warm-up + cosine annealing for 300 epochs on a single RTX 3090 GPU:

```bash
# Train with online physical degradation simulation (default)
python main.py train --dataset hsod-train --stages 5 --device cuda
python main.py train --dataset hsod-train --stages 7 --device cuda

# Train using the exact precomputed paired interferograms
python main.py train --dataset hsod-train --stages 5 --paired --device cuda

# Resume training from an existing run directory under results/checkpoints/
python main.py train --dataset hsod-train --stages 7 --checkpoint <run_dir_name> --device cuda
```

---

## Benchmark Results

### Quantitative Comparison (Table 2)

All metrics are reported as **PSNR (dB) / SSIM**. HSOD-BIT and Real LASIS Calibration scores are averaged over 6 synthetic scenes and 3 real calibration scenes (`DN1000`, `DN2000`, `DN3000`), respectively.

| Method | Category | Params | GFLOPs | HSOD-BIT (6 scenes) | Houston (1 scene) | Real LASIS Calibration (3 scenes) |
| --- | --- | ---: | ---: | :---: | :---: | :---: |
| Traditional | Signal Proc. | — | — | 21.26 / 0.908 | 20.55 / 0.927 | 27.05 / 0.918 |
| $\mathbf{F}'$ (Inverse Deg.) | Physics Inv. | — | — | 26.25 / 0.851 | 25.52 / 0.915 | 30.12 / 0.806 |
| DRUNet | End-to-End | 32.73 M | 148.63 | 35.13 / 0.976 | 30.99 / 0.985 | 32.64 / 0.972 |
| Restormer | End-to-End | 26.18 M | 146.68 | 28.48 / 0.913 | 25.54 / 0.944 | 29.13 / 0.856 |
| SCUNet | End-to-End | 9.74 M | 49.16 | 35.18 / 0.974 | 31.57 / 0.985 | 32.35 / 0.965 |
| SST | End-to-End | 4.16 M | 274.60 | 28.81 / 0.938 | 25.09 / 0.956 | 28.78 / 0.897 |
| SERT | End-to-End | 1.45 M | 92.64 | 35.15 / 0.949 | 31.76 / 0.970 | 34.28 / 0.918 |
| GAP-Net | Deep Unfolding | 4.39 M | 77.23 | 19.94 / 0.603 | 18.58 / 0.656 | 19.19 / 0.474 |
| PADUT-5 | Deep Unfolding | 13.86 M | 201.59 | 38.34 / 0.984 | 31.66 / 0.991 | 29.78 / 0.984 |
| RDLUF-3 | Deep Unfolding | 9.29 M | 155.72 | 42.70 / 0.982 | 38.46 / 0.991 | 37.61 / 0.976 |
| MAUN-7 | Deep Unfolding | 4.78 M | 165.92 | 43.33 / 0.988 | 39.72 / 0.995 | 38.15 / 0.992 |
| **IHRUT-5 (Ours)** | **Deep Unfolding** | **3.20 M** | **106.36** | **44.25 / 0.988** | **39.73 / 0.994** | **39.46 / 0.992** |
| **IHRUT-7 (Ours)** | **Deep Unfolding** | **4.42 M** | **145.80** | **44.30 / 0.988** | **39.86 / 0.995** | **39.61 / 0.992** |

<details>
<summary><b>Click to expand Ablation Results (Table 3: Degradation Model Validation &amp; Table 4: Component Breakdown)</b></summary>

#### Degradation Model Validation on Real LASIS Dataset (Table 3, IHRUT-5)

| Model | Optical Components | Electronic Noise Modeling | Real Calibration PSNR / SSIM |
| --- | --- | --- | :---: |
| $m_1$ | Traditional | — | 27.05 / 0.918 |
| $m_2$ | $\mathbf{A}, \boldsymbol{\beta}$ | — | 26.20 / 0.863 |
| $m_3$ | $\mathbf{A}, \boldsymbol{\beta}, \mathbf{M}$ | — | 33.96 / 0.839 |
| $m_4$ | $\mathbf{A}, \boldsymbol{\beta}, \mathbf{M}$ | Gaussian Noise | 37.95 / 0.965 |
| $m_5$ | $\mathbf{A}, \boldsymbol{\beta}, \mathbf{M}$ | Standard Noise ($\mathbf{N}_{\text{shot}}, \mathbf{N}_{\text{read}}$) | 38.82 / 0.987 |
| $m_6$ | $\mathbf{A}, \boldsymbol{\beta}, \mathbf{M}$ | Our Pixel-Wise Noise | 39.28 / 0.988 |
| **Ours** | **$\mathbf{A}, \boldsymbol{\beta}, \mathbf{M}$** | **Our Pixel-Wise Noise + Electronic Gain $e$** | **39.46 / 0.992** |

#### Architecture Breakdown Ablation on Real LASIS Dataset (Table 4, IHRUT-5)

| Baseline | Data $\text{SPE}_0$ | Data $\text{SPE}_k$ | Momentum | Cross-Stage | Prior SPE | Real Calibration PSNR / SSIM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| &#10003; | | | | | | 34.37 / 0.934 |
| &#10003; | &#10003; | | | | | 38.73 / 0.982 |
| &#10003; | &#10003; | &#10003; | | | | 39.10 / 0.983 |
| &#10003; | &#10003; | &#10003; | &#10003; | | | 39.12 / 0.984 |
| &#10003; | &#10003; | &#10003; | &#10003; | &#10003; | | 39.35 / 0.985 |
| &#10003; | &#10003; | &#10003; | &#10003; | &#10003; | &#10003; | **39.46 / 0.992** |

</details>

### Qualitative Visual Comparison (Figure 4)

<div align="center">
  <img src="assets/visual_results.png" width="96%" alt="Qualitative Comparison and Error Maps">
  <p><em>Figure 3. Reconstructed hyperspectral RGB visualizations and 10&times; amplified spectral error maps on (a) synthetic HSOD-BIT Scene 2, (b) cross-domain Houston Scene 1, and (c) real LASIS Calibration Scene 3.</em></p>
</div>

---

## Repository Structure

| Path | Description |
| --- | --- |
| [`main.py`](main.py) | Unified CLI entry point (`demo`, `eval`, `train`, `calibrate`, `complexity`, `eval-traditional`) |
| [`config.json`](config.json) | Dataset paths, patch size, and training/evaluation hyperparameters |
| [`methods/degradation_model.py`](methods/degradation_model.py) | Physical optical/electronic degradation calibration & interferogram simulator |
| [`methods/learning.py`](methods/learning.py) | Dataset loader (`ISRSet`), forward/inverse optical operators ($\mathbf{F}, \mathbf{F}'$), training & evaluation loops |
| [`methods/models/`](methods/models/) | `IHRUT` and comparative baselines (DRUNet, Restormer, SCUNet, SST, SERT, GAP-Net, PADUT, DUF-MixS2/RDLUF, MAUN) |
| [`methods/my_dataset2.py`](methods/my_dataset2.py) | LASIS dataset indexing, metadata cropping, and format loader |
| [`results/calibration/`](results/calibration/) | Fitted LASIS physical degradation parameters (`ZZ_1733764060.pkl`) |
| [`results/checkpoints/`](results/checkpoints/) | Pretrained IHRUT-5 & IHRUT-7 weights and original experiment logs |
| [`docs/reproduction.md`](docs/reproduction.md) | Detailed data layout, binary file specs, and reproduction guide |

---

## Citation

If you find our code, degradation model, or datasets helpful in your research, please consider citing our ICCV 2025 paper (also provided in [`CITATION.cff`](CITATION.cff)):

```bibtex
@InProceedings{Li_2025_ICCV,
  author    = {Li, Yuansheng and Zou, Yunhao and Chen, Linwei and Fu, Ying},
  title     = {Physical Degradation Model-Guided Interferometric Hyperspectral Reconstruction with Unfolding Transformer},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  month     = {October},
  year      = {2025},
  pages     = {13815--13825},
  doi       = {10.1109/ICCV51701.2025.01282}
}
```

---

## Discussion, Reproduction & Contact

We strongly encourage researchers and practitioners to reproduce our results, test IHRUT on new interferometric hyperspectral data, and share feedback:

- **Questions, Bug Reports & Reproduction Results**: Please open a [GitHub Issue](https://github.com/bit1120203554/IHRUT/issues).
- **Direct Contact**: Yuansheng Li (`2578548450@qq.com`) &middot; Ying Fu (`fuying@bit.edu.cn`).

### Acknowledgements

This work was supported by the National Key R&D Program of China (2022YFC3300705), the National Natural Science Foundation of China (62331006, 62171038, and 62088101), and the Fundamental Research Funds for the Central Universities. We thank the authors of [HSOD-BIT](https://github.com/anonymous0519/HSOD-BIT), the 2013 IEEE GRSS Data Fusion Contest (Houston), and the open-source HSI restoration baselines (DRUNet, Restormer, SCUNet, SST, SERT, GAP-Net, PADUT, RDLUF, MAUN) for making their resources available.
