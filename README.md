<div align="center">

# CBraMod

*A Criss-Cross Brain Foundation Model for EEG Decoding*

[![Paper](https://img.shields.io/badge/arXiv-2412.07236-red)](https://arxiv.org/abs/2412.07236) [![Paper](https://img.shields.io/badge/Paper-ICLR-008B8B)](https://openreview.net/forum?id=NPNUHgHF2w) [![huggingface](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E)](https://huggingface.co/weighting666/CBraMod) ![GitHub Repo stars](https://img.shields.io/github/stars/wjq-learning/CBraMod)

</div>

<div align="center"> <img src="figure/CBraMod_logo.png" style="width: 15%;" /> </div>

<p align="center"> 🔍 <a href="#-about">About</a> | 🔨 <a href="#-setup">Setup</a> | 🚢 <a href="#-pretrain">Pretrain</a> | ⛵ <a href="#-finetune">Finetune</a> | 📊 <a href="#-tuab-replication--benchmarking-updates">TUAB Updates</a> | 🚀 <a href="#-quick-start">Quick Start</a> | 🔗 <a href="#-citation">Citation</a> </p> 🔥 NEWS: Thanks to over 100 stars! We've further refined the code for improved stability. Appreciate your patience as we refine the implementation — ongoing EEG research continues to shape the development of a standardized pipeline.

🔥 NEWS: The paper "*CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding*" has been accepted by ICLR 2025!

## 🔍 About

We propose **CBraMod**, a novel EEG foundation model, for EEG decoding on various clinical and BCI application. The preprint version of our paper is available at [arXiv](https://arxiv.org/abs/2412.07236). The camera-ready version of the paper will be available at [OpenReview](https://openreview.net/forum?id=NPNUHgHF2w). <div align="center"> <img src="figure/model.png" style="width:100%;" /> </div>

## 🔨 Setup

Install [Python](https://www.python.org/downloads/).

Install [PyTorch](https://pytorch.org/get-started/locally/).

Install other requirements:

```commandline
pip install -r requirements.txt
```

## 🚢 Pretrain

You can pretrain CBraMod on our pretraining dataset or your custom pretraining dataset using the following code:

```commandline
python pretrain_main.py
```

We have released a pretrained checkpoint on [Hugginface🤗](https://huggingface.co/weighting666/CBraMod).

## ⛵ Finetune

You can finetune CBraMod on our selected downstream datasets using the following code:

```commandline
python finetune_main.py
```

## 📊 TUAB Replication & Benchmarking Updates

This fork adds a disk-friendly preprocessing pipeline, a fast single-GPU TUAB fine-tuning baseline, and a standalone evaluation/plotting suite to replicate the paper's TUAB abnormal EEG detection benchmark on consumer/workstation hardware.

### Key Additions

* **Memory-Mapped Dataset Packing (`pack_tuab_memmap.py`):** Converts raw `.pkl` splits (`train`, `val`, `test`) into contiguous `float32` memory-mapped `.npy` arrays of shape `(N, 16, 10, 200)` with deterministic `sorted()` indexing and exact `/ 100.0` amplitude scaling (100 µV units) to eliminate per-sample pickle I/O bottlenecks.
* **Standalone Benchmark & Diagnostic Suite (`benchmark_tuab.py`):** Evaluates a saved checkpoint on the official TUAB test split (`N = 36,945`), saves raw predictions (`tuab_test_predictions.npz`) and metrics (`benchmark_report.json`), and generates 5 diagnostic plots in `benchmark_results/`:
  1. `1_paper_comparison.png` — Bar comparison against published Table 14 baselines.
  2. `2_confusion_matrix.png` — Raw and row-normalized confusion matrices.
  3. `3_roc_pr_curves.png` — ROC and Precision-Recall curves with Youden's J point.
  4. `4_threshold_calibration.png` — Threshold sweep and probability reliability curve.
  5. `5_training_dynamics.png` — Epoch-by-epoch validation metrics and training loss.

### Usage

1. **Pack preprocessed TUAB `.pkl` files into memmap arrays:**

   ```bash
   python pack_tuab_memmap.py
   ```
2. **Run the benchmark suite on a trained checkpoint:**

   ```bash
   python benchmark_tuab.py \
     --datasets_dir /mnt/e/NITA/Dataset/v3.0.1/edf/memmap_tuab \
     --checkpoint saved_weights/tuab_fast/epoch2_acc_0.81580_pr_0.89619_roc_0.89005.pth \
     --classifier avgpooling_patch_reps \
     --num_workers 4
   ```

### Results (`tuab_fast`: 5 Epochs, Single Local GPU, `avgpooling_patch_reps`, `batch_size=128`)

**Training & Validation Dynamics (Epochs 1–5):**

| Epoch | Train Mean BCE Loss | Val Balanced Acc | Val AUC-PR | Val AUROC | Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `0.42886` | `0.81591` | `0.91529` | `0.89865` | Initial convergence |
| **2** | `0.35714` | **`0.83945`** | **`0.92882`** | **`0.91561`** | **Best checkpoint restored** |
| 3 | `0.31915` | `0.82502` | `0.91534` | `0.90410` | Overfitting begins |
| 4 | `0.28406` | `0.81155` | `0.90015` | `0.88747` | Overfitting worsens |
| 5 | `0.26177` | `0.81297` | `0.89951` | `0.88752` | Memorization plateau |

**Official TUAB Test Set vs. Paper Table 14 (`N = 36,945`, `thr = 0.50`):**

| Model | Balanced Accuracy | AUC-PR | AUROC |
| :--- | :---: | :---: | :---: |
| BIOT (Paper) | `0.7959` | `0.8792` | `0.8815` |
| LaBraM-Base (Paper) | `0.8140` | `0.8965` | `0.9022` |
| CBraMod (excl. TUAB, Paper) | `0.8249` | `0.9221` | `0.9156` |
| CBraMod (Full, Paper — 4× A5000, 50 ep) | **`0.8289`** | **`0.9258`** | **`0.9227`** |
| **This Run (`tuab_fast` — 1 GPU, 5 ep)** | **`0.8158`** | **`0.8962`** | **`0.8901`** |

*Additional test diagnostics:* Raw Acc `0.8211`, Sensitivity (Abnormal Recall) `0.7482`, Specificity (Normal Recall) `0.8835`, Precision `0.8460`, F1 `0.7941`, MCC `0.6407`, Cohen's κ `0.6369`, Brier Score `0.1339`, Log Loss `0.4400`, Youden's J threshold `0.5023`.

### Diagnostic Figures

<p align="center"> <img src="benchmark_results/1_paper_comparison.png" width="49%" /> <img src="benchmark_results/2_confusion_matrix.png" width="49%" /> </p> <p align="center"> <img src="benchmark_results/3_roc_pr_curves.png" width="49%" /> <img src="benchmark_results/4_threshold_calibration.png" width="49%" /> </p> <p align="center"> <img src="benchmark_results/5_training_dynamics.png" width="60%" /> </p>

### Planned Next Steps

* Switch `--classifier` from `avgpooling_patch_reps` to `all_patch_reps` (matching Appendix D.4) to preserve channel- and time-localized abnormal patterns.
* Lower the head learning rate with a longer cosine schedule (`15–20` epochs, `batch_size=64` or gradient accumulation) and early stopping.
* Test post-hoc temperature scaling on validation logits to improve probability calibration (Brier Score / Log Loss).

## 🚀 Quick Start

You can fine-tune the pretrained CBraMod on your custom downstream dataset using the following example code:

```python
import torch
import torch.nn as nn
from models.cbramod import CBraMod
from einops.layers.torch import Rearrange

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = CBraMod().to(device)
model.load_state_dict(torch.load('pretrained_weights/pretrained_weights.pth', map_location=device))
model.proj_out = nn.Identity()
classifier = nn.Sequential(
  Rearrange('b c s p -> b (c s p)'),
  nn.Linear(22*4*200, 4*200),
  nn.ELU(),
  nn.Dropout(0.1),
  nn.Linear(4 * 200, 200),
  nn.ELU(),
  nn.Dropout(0.1),
  nn.Linear(200, 4),
).to(device)

# mock_eeg.shape = (batch_size, num_of_channels, time_segments, points_per_patch)
mock_eeg = torch.randn((8, 22, 4, 200)).to(device)

# logits.shape = (batch_size, num_of_classes)
logits = classifier(model(mock_eeg))
```

## 🔗 Citation

If you're using this repository in your research or applications, please cite using the following BibTeX:

```bibtex
@inproceedings{wang2025cbramod,
    title={{CB}raMod: A Criss-Cross Brain Foundation Model for {EEG} Decoding},
    author={Jiquan Wang and Sha Zhao and Zhiling Luo and Yangxuan Zhou and Haiteng Jiang and Shijian Li and Tao Li and Gang Pan},
    booktitle={The Thirteenth International Conference on Learning Representations},
    year={2025},
    url={https://openreview.net/forum?id=NPNUHgHF2w}
}
```

## ⭐ Star History

<div align="center"> <a href="https://star-history.com/#wjq-learning/CBraMod&Date"> <img src="https://api.star-history.com/svg?repos=wjq-learning/CBraMod&type=Date" style="width: 80%;" /> </a> </div>