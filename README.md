<div align="center">

# CBraMod — TUAB Local Replication & Benchmark Fork

*Single-GPU, memory-mapped replication and evaluation pipeline for the [CBraMod](https://arxiv.org/abs/2412.07236) EEG foundation model on the TUAB Abnormal EEG dataset.*

[![Original Paper](https://img.shields.io/badge/arXiv-2412.07236-red)](https://arxiv.org/abs/2412.07236) [![ICLR 2025](https://img.shields.io/badge/Paper-ICLR%202025-008B8B)](https://openreview.net/forum?id=NPNUHgHF2w) [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Pretrained%20Weights-FFD21E)](https://huggingface.co/weighting666/CBraMod)

</div>

<div align="center"> <img src="figure/CBraMod_logo.png" style="width: 15%;" /> </div>

<p align="center"> 🔍 <a href="#-about-this-fork">About</a> | 🔨 <a href="#-setup">Setup</a> | ⚙️ <a href="#-what-i-changed">What I Changed</a> | 🚀 <a href="#-usage">Usage</a> | 📊 <a href="#-tuab-results">TUAB Results</a> | 🗺️ <a href="#-next-steps">Next Steps</a> | 🔗 <a href="#-attribution--citation">Citation</a> </p>

---

## 🔍 About This Fork

This repository is a **modified fork** of [`wjq-learning/CBraMod`](https://github.com/wjq-learning/CBraMod) (*CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding*, ICLR 2025).

The original paper trained and evaluated CBraMod using **4× NVIDIA RTX A5000 GPUs**. My goal in this fork is to adapt the TUAB fine-tuning and evaluation pipeline so it runs reliably on **weaker, single-GPU local hardware**, eliminate disk I/O bottlenecks, and add a thorough benchmarking and visualization suite to compare results directly against the paper's published numbers.

<div align="center"> <img src="figure/model.png" style="width:100%;" /> </div>

---

## 🔨 Setup

1. Install [Python](https://www.python.org/downloads/) and [PyTorch](https://pytorch.org/get-started/locally/).
2. Install the remaining dependencies:

   ```bash
   pip install -r requirements.txt
   ```
3. Download the pretrained CBraMod checkpoint from [Hugging Face](https://huggingface.co/weighting666/CBraMod) and place it in `pretrained_weights/`.

---

## ⚙️ What I Changed

To make TUAB fine-tuning practical on a local workstation GPU without memory crashes or slow `.pkl` loading, I added the following scripts and updates:

* **Memory-Mapped Dataset Packing (`pack_tuab_memmap.py`):** Converts raw `.pkl` segments across `train`, `val`, and `test` into contiguous, disk-backed `float32` `.npy` arrays (`shape=(N, 16, 10, 200)`). Uses deterministic `sorted()` file indexing and applies the exact `/ 100.0` amplitude scaling ($100\text{ }\mu\text{V}$ units) expected by CBraMod, eliminating per-sample pickle I/O overhead during training.
* **Fast Single-GPU Baseline (`tuab_fast`):** Fine-tuned `finetune_main.py` for 5 epochs using `--classifier avgpooling_patch_reps`, `batch_size=128`, differential learning rates, and cosine annealing. The full 5-epoch run completed in **91.21 minutes** on a single local GPU.
* **Standalone Benchmark & Diagnostic Suite (`benchmark_tuab.py`):** Loads a saved checkpoint, runs inference on the full official TUAB test split ($N = 36,945$), exports raw predictions (`tuab_test_predictions.npz`) and a structured metrics file (`benchmark_report.json`), and generates 5 diagnostic plots in `benchmark_results/`:
  1. `1_paper_comparison.png` — Bar comparison against published Table 14 baselines.
  2. `2_confusion_matrix.png` — Raw counts and row-normalized confusion matrices.
  3. `3_roc_pr_curves.png` — ROC and Precision-Recall curves with Youden's $J$ point.
  4. `4_threshold_calibration.png` — Decision threshold sweep and probability reliability curve.
  5. `5_training_dynamics.png` — Epoch-by-epoch validation metrics and training loss.

---

## 🚀 Usage

### 1. Pack Preprocessed TUAB `.pkl` Files into Memmap Arrays

Update `BASE` and `OUT` paths inside `pack_tuab_memmap.py` if needed, then run:

```bash
python pack_tuab_memmap.py
```

### 2. Run Fine-Tuning (or Pretraining)

```bash
python finetune_main.py
```

*(You can also run `python pretrain_main.py` if you want to pretrain from scratch.)*

### 3. Benchmark a Saved Checkpoint

```bash
python benchmark_tuab.py \
  --datasets_dir /mnt/e/NITA/Dataset/v3.0.1/edf/memmap_tuab \
  --checkpoint saved_weights/tuab_fast/epoch2_acc_0.81580_pr_0.89619_roc_0.89005.pth \
  --classifier avgpooling_patch_reps \
  --num_workers 4
```

### 4. Minimal Inference / Custom Downstream Example

If you want to load the pretrained backbone for your own dataset:

```python
import torch
import torch.nn as nn
from models.cbramod import CBraMod
from einops.layers.torch import Rearrange

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = CBraMod().to(device)
model.load_state_dict(torch.load("pretrained_weights/pretrained_weights.pth", map_location=device))
model.proj_out = nn.Identity()

classifier = nn.Sequential(
    Rearrange("b c s p -> b (c s p)"),
    nn.Linear(22 * 4 * 200, 4 * 200),
    nn.ELU(),
    nn.Dropout(0.1),
    nn.Linear(4 * 200, 200),
    nn.ELU(),
    nn.Dropout(0.1),
    nn.Linear(200, 4),
).to(device)

# mock_eeg.shape = (batch_size, num_of_channels, time_segments, points_per_patch)
mock_eeg = torch.randn((8, 22, 4, 200)).to(device)
logits = classifier(model(mock_eeg))
```

---

## 📊 TUAB Results

Current best run: **`tuab_fast`** (1 local GPU, 5 epochs, `avgpooling_patch_reps`, `batch_size=128`).

### Training & Validation Dynamics (Epochs 1–5)

| Epoch | Train Mean BCE Loss | Val Balanced Acc | Val AUC-PR | Val AUROC | Status |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `0.42886` | `0.81591` | `0.91529` | `0.89865` | Initial convergence |
| **2** | `0.35714` | **`0.83945`** | **`0.92882`** | **`0.91561`** | **Best checkpoint saved** |
| 3 | `0.31915` | `0.82502` | `0.91534` | `0.90410` | Overfitting begins |
| 4 | `0.28406` | `0.81155` | `0.90015` | `0.88747` | Overfitting worsens |
| 5 | `0.26177` | `0.81297` | `0.89951` | `0.88752` | Memorization plateau |

Training loss drops monotonically by **39.0%** from Epoch 1 to Epoch 5, while all validation metrics peak sharply at **Epoch 2**.

| Model | Balanced Accuracy | AUC-PR | AUROC |
| :--- | :---: | :---: | :---: |
| BIOT (Paper) | `0.7959` | `0.8792` | `0.8815` |
| LaBraM-Base (Paper) | `0.8140` | `0.8965` | `0.9022` |
| CBraMod (excl. TUAB, Paper) | `0.8249` | `0.9221` | `0.9156` |
| CBraMod (Full, Paper — 4× A5000, 50 ep) | **`0.8289`** | **`0.9258`** | **`0.9227`** |
| **My Run (`tuab_fast` — 1 GPU, 5 ep)** | **`0.8158`** | **`0.8962`** | **`0.8901`** |

Even with just **10% of the paper's epoch budget** on a single weaker GPU, this run outperforms **BIOT** on every metric (`+1.99%` Balanced Acc, `+1.70%` AUC-PR, `+0.86%` AUROC) and slightly beats **LaBraM-Base** on Balanced Accuracy (`0.8158` vs. `0.8140`) while tying it on AUC-PR (`0.8962` vs. `0.8965`).

### Additional Test Diagnostics (`tuab_fast`, Epoch 2)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| Raw Accuracy | `0.82106` | Positive/abnormal rate is `0.461` |
| Sensitivity (Abnormal Recall) | `0.74815` | 12,747 TP / 4,291 FN |
| Specificity (Normal Recall) | `0.88346` | 17,587 TN / 2,320 FP |
| Precision / F1 Score | `0.84602` / `0.79408` | Favors precision over recall |
| MCC / Cohen's $\kappa$ | `0.64068` / `0.63692` | Substantial agreement beyond chance |
| Brier Score / Log Loss | `0.13393` / `0.43998` | Overconfident S-shape on reliability curve |
| Best Youden's $J$ Threshold | `0.50225` | Virtually identical to default `0.50` |

### Diagnostic Figures

<p align="center"> <img src="benchmark_results/1_paper_comparison.png" width="49%" /> <img src="benchmark_results/2_confusion_matrix.png" width="49%" /> </p> <p align="center"> <img src="benchmark_results/3_roc_pr_curves.png" width="49%" /> <img src="benchmark_results/4_threshold_calibration.png" width="49%" /> </p> <p align="center"> <img src="benchmark_results/5_training_dynamics.png" width="60%" /> </p>

---

## 🗺️ Next Steps

* **Switch Classifier Head:** Re-run with `--classifier all_patch_reps` (matching Appendix D.4) instead of `avgpooling_patch_reps` so brief, channel-localized abnormal spikes are not averaged away.
* **Slow Down Overfitting:** Lower the head learning rate, use a longer cosine schedule (`15–20` epochs, `batch_size=64` or gradient accumulation), and enable early stopping.
* **Post-Hoc Calibration:** Fit temperature scaling on validation logits to reduce Brier Score (`0.1339`) and Log Loss (`0.4400`).

---

## 🔗 Attribution & Citation

This work builds directly on the original **CBraMod** codebase and pretrained weights by Wang et al. (ICLR 2025). If you use the model or findings in your research, please cite the original paper:

```bibtex
@inproceedings{wang2025cbramod,
    title={{CB}raMod: A Criss-Cross Brain Foundation Model for {EEG} Decoding},
    author={Jiquan Wang and Sha Zhao and Zhiling Luo and Yangxuan Zhou and Haiteng Jiang and Shijian Li and Tao Li and Gang Pan},
    booktitle={The Thirteenth International Conference on Learning Representations},
    year={2025},
    url={https://openreview.net/forum?id=NPNUHgHF2w}
}
```