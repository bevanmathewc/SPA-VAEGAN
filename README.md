# SPA-VAEGAN: Structure-Preserving Adaptive VAE-GAN for 4× Single Image Super-Resolution

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end deep generative framework designed to overcome the classical **blurriness limitation of Variational Autoencoders (VAEs)** in $4\times$ Single Image Super-Resolution ($64\times 64 \to 256\times 256$), wrapped in an interactive **ImageEnhance AI** Streamlit web application for practical photo and asset restoration.

Built for the **Advanced Generative AI Continuous Assessment (CAC)**, the framework introduces improvements progressively over a **Baseline CVAE** on the **DIV2K** dataset:
1. **Stage 1 — Baseline CVAE:** Conditional residual VAE trained with $L_1$ pixel loss and KL divergence.
2. **Stage 2 — SP-CVAE (Structure-Preserving CVAE, Trained & Deployed):** Adds normalized Sobel edge loss ($\lambda_e = 0.5$) to sharpen contours and eliminate GAN training collapse. Exported weights (`checkpoints/sp_cvae_G.pt`) power the live Streamlit application.
3. **Stage 3 — SPA-VAEGAN (Stabilized Adversarial Refinement):** Adds a Spectral-Normalized Conditional PatchGAN discriminator with a 1,000-step adversarial warmup ramp, gradient clipping, and clamped adaptive gradient-ratio weighting ($\lambda_{\max} = 0.02$).

---

## Key Findings (Measured)
- **Beats bicubic on held-out data:** On 2,000 DIV2K test patches, SPA-VAEGAN improves PSNR over bicubic by **+0.56 dB** on average (95% paired bootstrap CI **+0.46 to +0.66 dB**) and wins on **93.9%** of patches (1,878 / 2,000).
- **Zero inference overhead:** Baseline, SP-CVAE and SPA-VAEGAN share one **1,769,995-parameter** generator. The **1,751,553-parameter** PatchGAN is used only in training. CPU latency is **256 ± 106 ms** per $64\times 64 \to 256\times 256$ patch.
- **Stable adversarial training, but the adversarial term barely contributed:** The capped adaptive weight $\lambda_t$ stayed between $10^{-5}$ and $1.4\times 10^{-4}$ (ceiling $0.02$), so SPA-VAEGAN is almost identical to SP-CVAE (7.8% relative weight difference; outputs differ by ≤ 3/255 on the demo image).
- **Deployed app:** ImageEnhance AI upscales a 512×417 photo to 2048×1668 in **12.9 s on CPU** with no tile seams.

---

## Quantitative Benchmark (2,000 DIV2K Test Patches)

Source: [`results/benchmark.csv`](results/benchmark.csv) and [`results/per_image_metrics.csv`](results/per_image_metrics.csv).

| Method | MSE ↓ | MAE ↓ | PSNR mean (dB) ↑ | PSNR median (dB) ↑ | Batched latency (ms) | Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Bicubic | 0.00318 | 0.0292 | 30.05 | 27.73 | 0.50 | 0 |
| **SPA-VAEGAN** | **0.00271** | **0.0268** | **30.61** | **28.71** | 4.32 | 1.77M |
| Baseline CVAE ⚠️ | 0.00520 | 0.0511 | 23.93 | 24.00 | 4.33 | 1.77M |

PSNR medians are given because a few nearly uniform patches score up to 100 dB and inflate the mean.

> **Known evaluation issues (to be fixed):**
> - **Baseline row is not valid.** `checkpoints/cvae_baseline_G.pt` was never exported, and `evaluation/evaluate.py` falls back to untrained weights. That explains the 23.93 dB score and the checkerboard pattern below. The trained baseline reached 25.79 dB validation PSNR.
> - **SSIM and LPIPS in `benchmark.csv` are invalid** (1.0000 / 0.0000 for every method). `evaluation/metrics.py` substitutes constants when `torchmetrics` / `lpips` are missing.
> - **FID was not computed** in the final run.
> - Earlier versions of this README showed LPIPS 0.1624 / FID 33.18. Those were *expected* values written before training and have been removed.

### Training Dynamics

| Baseline CVAE | SP-CVAE |
| :---: | :---: |
| ![Baseline curves](results/figures/baseline_curves.png) | ![SP-CVAE curves](results/figures/sp_cvae_curves.png) |

Baseline validation PSNR rose from 25.53 to 25.79 dB. SP-CVAE stayed flat at 25.71–25.75 dB.

![SPA-VAEGAN training curves](results/figures/spa_vaegan_curves.png)

*SPA-VAEGAN: the discriminator learned steadily (loss 2.0 → 0.2, real–fake margin 0 → ~5), but the adversarial gradient norm (10–60) dwarfed the reconstruction gradient, so the ratio rule kept $\lambda_t$ near $5\times10^{-5}$.*

### Qualitative Comparison

![Comparison on test patches](report/figures/grid_top3.png)

*LR input, bicubic, baseline (untrained, see above), SPA-VAEGAN and ground truth. SPA-VAEGAN is crisper than bicubic on edges (e.g., fence rails) but still softer than the ground truth in dense texture.*

![Sobel edge maps](report/figures/edges_top3.png)

### Demo Image (`test.jpg`, degraded 4× then restored)

| Method | PSNR (dB) | SSIM | Edge L1 ↓ | Mean gradient | CPU time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bicubic | 23.08 | 0.541 | 0.0287 | 0.0191 | 1.3 |
| SP-CVAE | 23.58 | 0.587 | 0.0257 | 0.0240 | 722 |
| SPA-VAEGAN | 23.58 | 0.587 | 0.0257 | 0.0239 | 619 |
| Original | – | 1.000 | 0 | 0.0452 | – |

![Demo image comparison](report/figures/test_image_comparison.png)

SSIM here uses an 11×11 Gaussian window computed directly, so the metric fallback does not affect it. The models sharpen edges (+25% mean gradient over bicubic) but recover only about half of the original's gradient energy.

---

## Live Application Interface & Screenshots

The generator is wrapped in **ImageEnhance AI** (`app/app.py`), a Streamlit app for practical photo upscaling.

### Key Application Capabilities
- **Model selector with automatic fallback:** SPA-VAEGAN, SP-CVAE, Baseline CVAE and Bicubic. If a model's weights are missing, the app falls back to the best checkpoint on disk.
- **Overlap-and-crop tiled inference (`app/inference.py`):** Configurable tile size (32–128 px) and halo (12–48 px), with no seams.
- **Input sanitisation (`app/image_utils.py`):** Corrects EXIF orientation, flattens transparency, accepts JPG/PNG up to 10 MB, and caps input size at 512×512 on CPU and 1024×1024 on GPU.
- **Demo mode and PNG export:** Applies the training degradation before enhancing, and offers a lossless download.

### Verified App Run (`test.jpg`, CPU)

![Landing page](report/figures/ui_landing.png)

![Upload and full 4x enhancement](report/figures/ui_upload_enhance.png)

*512×417 upload enhanced to 2048×1668 in 12.9 s with SPA-VAEGAN on CPU.*

![Demo mode: SPA-VAEGAN vs bicubic](report/figures/ui_demo_compare.png)

*Demo mode (128×104 degraded input): SPA-VAEGAN in 874 ms (left) vs bicubic in 1.3 ms (right).*

> **Deployment note:** With Python 3.14 + Streamlit 1.60 (Starlette 1.10), image requests return HTTP 500 and images appear broken. This is a server-stack bug. The run above used Python 3.13 + Streamlit 1.45.1.

The full write-up is in [`report/SPA-VAEGAN_Project_Report.docx`](report/SPA-VAEGAN_Project_Report.docx).

---

## Mathematical Formulation

### 1. Stage 2 — SP-CVAE Generator Objective
$$\mathcal{L}_{SP\text{-}CVAE} = \mathcal{L}_{pix} + \lambda_e \mathcal{L}_{edge} + \beta_t \mathcal{L}_{KL}$$

- **Pixel Reconstruction Loss:** $\mathcal{L}_{pix} = \frac{1}{N} \|\hat{x} - x\|_1$
- **Normalized Sobel Edge Loss ($\lambda_e = 0.5$):**
  $$S(u) = \sqrt{(K_x * u)^2 + (K_y * u)^2 + 10^{-6}}, \quad \mathcal{L}_{edge} = \frac{1}{N} \|S(\hat{x}) - S(x)\|_1$$
- **KL Divergence:** Analytical KL to prior $\mathcal{N}(0, I)$ with linear warm-up over the first 2,000 steps ($\beta_{max} = 0.001$).

### 2. Stage 3 — Stabilized SPA-VAEGAN Objective
$$\mathcal{L}_G = \mathcal{L}_{pix} + \lambda_e \mathcal{L}_{edge} + \beta \mathcal{L}_{KL} + \lambda_t \mathcal{L}_{adv}$$

- **Stabilized Adaptive Adversarial Weight ($\lambda_t$):**
  $$\tilde{\lambda}_t = \delta \cdot \frac{\|\nabla_{\theta_L} \mathcal{L}_{rec}\|_2}{\|\nabla_{\theta_L} \mathcal{L}_{adv}\|_2 + 10^{-8}}, \quad \lambda_t = \min\left(w_{warmup}(t) \cdot \operatorname{clip}\left(0.9\lambda_{t-1} + 0.1\tilde{\lambda}_t, \, 0.0, \, \lambda_{\max}\right), \, \lambda_{\max}\right)$$
  Evaluated at the generator's terminal convolution layer $\theta_L$ (`G.dec.last.weight`) with $\delta = 0.05$, strict safety ceiling $\lambda_{\max} = 0.02$, a 1,000-step linear warmup ramp $w_{warmup}(t) = \min(1.0, t / 1000)$, and gradient norm clipping (`max_norm = 5.0`).
- **Discriminator Objective ($\mathcal{L}_D$):**
  7-layer Conditional PatchGAN ($6 \times 256 \times 256 \to 1 \times 32 \times 32$) with Spectral Normalization under Hinge loss ($lr_D = 5 \times 10^{-5}$):
  $$\mathcal{L}_D = \mathbb{E}\left[\max(0, 1 - D(x, y^\uparrow))\right] + \mathbb{E}\left[\max(0, 1 + D(\hat{x}, y^\uparrow))\right]$$

---

## Repository Directory Structure

```
SPA-VAEGAN/
├── README.md                      # Primary project documentation, results & app screenshots
├── requirements.txt               # Complete Python dependencies for training & evaluation
├── requirements-app.txt           # Lightweight dependencies for CPU-only Streamlit deployment
├── .gitignore                     # Git exclusions (large checkpoints, patch banks, datasets)
├── configs/
│   └── default.yaml               # Single source of truth for all paths & hyperparameters
├── checkpoints/
│   ├── sp_cvae_G.pt               # Exported SP-CVAE generator weights (~7 MB, 20k steps)
│   └── spa_vaegan_G.pt            # Exported SPA-VAEGAN generator weights (~7 MB, 20k steps)
├── results/
│   ├── benchmark.csv              # 2,000-patch benchmark summary
│   ├── per_image_metrics.csv      # Per-patch metrics (used for bootstrap CIs)
│   └── figures/                   # Training curves, comparison grid, edge maps, degradation check
├── notebooks/                     # Interactive Colab Jupyter Notebooks
│   ├── SPA_VAEGAN_Complete_Pipeline.ipynb # Unified end-to-end master pipeline
│   ├── 01_colab_setup_and_data.ipynb      # Hardware check, DIV2K download, patch banks, tests
│   ├── 02_train_baseline_cvae.ipynb       # 30k baseline CVAE training & 10k milestone
│   ├── 03_train_spa_vaegan.ipynb          # Stage A (SP-CVAE) & Stage B (SPA-VAEGAN) training
│   └── 04_evaluate_and_figures.ipynb      # 7-metric benchmarking, bootstrap CIs, figures, export
├── models/
│   ├── __init__.py
│   ├── blocks.py                  # ResBlock with 0.1 residual scaling
│   ├── cvae.py                    # Encoder, Decoder, and unified CVAE generator (1.77M params)
│   └── discriminator.py           # Conditional PatchGAN with Spectral Normalization (32x32 logits)
├── src/
│   ├── __init__.py
│   ├── config.py                  # YAML configuration parser
│   ├── degradation.py             # Fixed synthetic degradation (Gaussian blur + 4x bicubic + 8-bit quant)
│   ├── make_patches.py            # Patch extraction to uint8 memory-mapped .npy files
│   ├── dataset.py                 # PatchDataset with random sub-crop, flips, and rotations
│   ├── losses.py                  # L1, analytical KL, and normalized Sobel edge filter/loss
│   ├── adaptive_weight.py         # Gradient-ratio adaptive adversarial weighting tracker
│   ├── checkpointing.py           # Atomic saving, resumption logic, and checkpoint selection rule
│   ├── logging_utils.py           # CSV metric logger and TensorBoard summary writer
│   ├── train_baseline.py          # Baseline CVAE training pipeline
│   ├── train_sp_cvae.py           # Stage 2: Non-adversarial Structure-Preserving CVAE trainer
│   ├── train_spa_vaegan.py        # Stage 3: Stabilized SPA-VAEGAN adversarial training pipeline
│   └── export_model.py            # Strips checkpoints to compact ~7 MB generator weights
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py                 # Per-image metrics (MSE, MAE, PSNR, SSIM, LPIPS), FID, bootstrap CI
│   ├── latency.py                 # Latency benchmarking & parameter counter
│   ├── plot_training.py           # Loss progression, discriminator margin, and adaptive weight curves
│   ├── make_figures.py            # Visual comparison grids with zoomed crop insets and edge maps
│   └── evaluate.py                # Comprehensive 2,000-patch test runner (with SP-CVAE fallback)
├── app/
│   ├── __init__.py                # Package marker for Streamlit execution
│   ├── app.py                     # Streamlit web UI ("ImageEnhance AI")
│   ├── inference.py               # Overlap-and-crop tiled inference engine (Core: 64px, Halo: 24px)
│   ├── image_utils.py             # Sanitization (EXIF orientation, alpha channel flattening, size bounds)
│   └── assets/
│       └── sample.png             # 64x64 geometric edge demo test pattern
├── dataset/
│   ├── README.md                  # Dataset acquisition guide and partition details
│   └── splits/
│       ├── train.txt              # 720 training image names
│       ├── val.txt                # 80 validation image names
│       └── test.txt               # 100 held-out test image names
├── report/                        # Complete academic documentation for all CAC phases
│   ├── PHASE1_COMPARATIVE_STUDY.md
│   ├── PHASE2_BOTTLENECK_PROPOSAL.md
│   ├── PHASE3_BENCHMARKING_REPORT.md
│   ├── PHASE4_DEPLOYMENT_GUIDE.md
│   ├── PROJECT_REPORT.md          # Early draft (contains pre-training expected values)
│   ├── PRESENTATION_SLIDES_OUTLINE.md
│   ├── SPA-VAEGAN_Project_Report.docx # Final report with measured results
│   └── figures/                   # App screenshots, diagrams, demo-image comparison
└── tests/
    ├── __init__.py
    └── test_shapes.py             # Automated unit tests (shapes, degradation, isolation, SP-CVAE)
```

---

## Execution Guide

### 1. Google Colab Workflow (GPU Recommended)
**Option A: Unified Master Pipeline (Recommended):**  
Open [`notebooks/SPA_VAEGAN_Complete_Pipeline.ipynb`](notebooks/SPA_VAEGAN_Complete_Pipeline.ipynb) in Google Colab. It consolidates all phases (Setup, Baseline CVAE, SP-CVAE, Stabilized SPA-VAEGAN, Benchmarking, and Zip Download) with Google Drive persistence and auto-resumption.

**Option B: Modular Phase Notebooks:**  
1. `notebooks/01_colab_setup_and_data.ipynb`: Environment check, DIV2K download/unzip, patch bank generation, overfit test.
2. `notebooks/02_train_baseline_cvae.ipynb`: Trains Baseline CVAE for 30,000 iterations and saves `baseline_it10000.pt`.
3. `notebooks/03_train_spa_vaegan.ipynb`: Trains Stage A (`SP-CVAE`) and Stage B (stabilized `SPA-VAEGAN`).
4. `notebooks/04_evaluate_and_figures.ipynb`: Executes the 2,000-patch benchmark, computes bootstrap CIs, plots figures, and exports stripped weights.

### 2. Local Training & CLI Commands
```bash
# Create virtual environment and install requirements
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run automated unit tests (7 tests)
python -m unittest tests/test_shapes.py

# Extract DIV2K patch banks
python -m src.make_patches --config configs/default.yaml

# Train Baseline CVAE
python -m src.train_baseline --config configs/default.yaml

# Train Stage 2: Structure-Preserving CVAE (SP-CVAE, non-adversarial)
python -m src.train_sp_cvae --config configs/default.yaml

# Train Stage 3: Stabilized SPA-VAEGAN (warm-started from SP-CVAE / 10k baseline)
python -m src.train_spa_vaegan --config configs/default.yaml

# Benchmark on held-out test set
python -m evaluation.evaluate --config configs/default.yaml

# Profile latency and parameter counts
python -m evaluation.latency --config configs/default.yaml
```

### 3. Launching the Interactive Web Application
```bash
# Run locally using Streamlit
streamlit run app/app.py
```
Open `http://localhost:8501` in your browser. Upload any image (JPG/PNG), select the model (`SP-CVAE`, `SPA-VAEGAN`, `Baseline CVAE`, or `Bicubic`), and run $4\times$ super-resolution.

---

## Academic Citation
```bibtex
@misc{bevan2026spavaegan,
  title={SPA-VAEGAN: Structure-Preserving Adaptive VAE-GAN for 4× Single Image Super-Resolution},
  author={Bevan},
  year={2026},
  howpublished={\url{https://github.com/bevanmathewc/SPA-VAEGAN}}
}
```
