# MS-TCN-ECA

A PyTorch implementation of a lightweight multi-scale temporal convolutional network with efficient channel attention for **ECG-based emotion recognition** (Valence / Arousal, 3-class).

> **KIICE 2026 Spring Conference** — 1st author, oral presentation (May 21, 2026)

## Overview

Most emotion-recognition baselines (ResNet+SENet, EfficientNet1D, Transformer) reach for more parameters to capture the multi-scale, long-range temporal structure of physiological signals like ECG (QRS morphology, HRV, inter-beat intervals). This project asks the opposite question: how small can the model be if the architecture is designed around the signal instead of borrowed from image/NLP backbones?

**MS-TCN-ECA** answers that with **0.27M parameters** — roughly half the size of the smallest baseline here — while outperforming all of them on the [CASE](https://gitlab.com/karan-shr/case_dataset) dataset.

## Architecture

```
Input (1 x 2560, 10s @ 256Hz)
  -> Input projection (1 -> 64 channels)
  -> [MS-TCN-ECA Block] x 6  (dilation = 1, 2, 4, 8, 16, 32)
       each block:
         3x parallel dilated conv (k=3,5,7) -> concat -> BN -> GELU   (pass 1)
         3x parallel dilated conv (k=3,5,7) -> concat -> BN           (pass 2)
         -> Efficient Channel Attention (ECA, Wang et al. CVPR 2020)
         -> Stochastic Depth -> + residual -> GELU
  -> Global Average Pool -> FC(64 -> 256 -> 3)
```

Key design choices:
- **Multi-scale dilated convolutions** capture short (QRS complex) and long (inter-beat, HRV trend) temporal patterns in parallel without stacking depth.
- **ECA** adds channel-wise attention with only `k` extra parameters (no dimensionality reduction, unlike SE).
- **Stochastic Depth** regularizes a deep dilation stack (up to dilation=32) so it generalizes on a small-N physiological dataset.
- Full ablation grid (branch split, dilation schedule, ECA kernel size, SD on/off) is implemented as constructor arguments in `model.py`, so every ablation in the paper is a config change, not a code fork.

## Results (CASE dataset, 5-fold CV, 3-seed mean)

| Model | Valence Acc | Valence wF1 | Arousal Acc | Arousal wF1 | Params (M) |
|---|---|---|---|---|---|
| Transformer (patch + CLS, from scratch) | 41.3% | 42.2% | 44.4% | 45.4% | 0.58 |
| EfficientNet1D (MBConv + SE) | 72.2% | 72.0% | 70.4% | 70.9% | 0.59 |
| ResNet + SENet + DWConv | 77.2% | 77.0% | 75.7% | 76.2% | 0.50 |
| **MS-TCN-ECA (proposed)** | **84.3%** | **84.7%** | **83.7%** | **84.7%** | **0.27** |

Every baseline above (including the Transformer) was implemented from scratch in PyTorch and run through the exact same training/evaluation pipeline (`trainer.py`) — identical optimizer, scheduler, mixup, label smoothing, class-weighted loss, and multi-seed 5-fold CV — so the comparison is apples-to-apples, not cherry-picked numbers from other papers.

## Repository Structure

```
model.py              # MS-TCN-ECA-SD architecture (+ ablation switches)
trainer.py            # shared training/eval: 5-fold CV, LOSO-CV, multi-seed aggregation
train.py              # entry point reproducing the results table above
train_loso.py         # subject-independent (Leave-One-Subject-Out) evaluation
preprocess_case.py    # CASE raw signal -> filtered, windowed, labeled tensors
compare/
  transformer.py       # patch-based 1D Transformer w/ CLS token baseline
  guo.py                # ResNet + SENet + depthwise-conv baseline
  effnet.py             # EfficientNet1D (MBConv + SE) baseline
```

## Signal Processing Pipeline

`preprocess_case.py` turns raw CASE ECG into model-ready tensors:
1. Downsample 1000Hz -> 256Hz
2. 5th-order Butterworth bandpass filter, 5-45Hz
3. 10s non-overlapping windows (2560 samples) -> per-window Min-Max normalization
4. Label = mean Valence/Arousal annotation over the window, thresholded into 3 classes (Low / Mid / High)

## Quickstart

```bash
pip install -r requirements.txt

# 1. Preprocess CASE (requires the CASE dataset downloaded separately)
python preprocess_case.py

# 2. Train + evaluate (5-fold CV x 3 seeds, matches the results table)
python train.py --target both

# 3. Optional: subject-independent generalization check
python train_loso.py --target both
```

> Raw/preprocessed data files are not included in this repository. The CASE dataset must be obtained separately from its official source.

## Tech Stack

PyTorch · scikit-learn (KFold, LeaveOneGroupOut) · NumPy / SciPy (signal filtering, resampling) · matplotlib / seaborn

Built as part of ongoing research at Seokyeong University (Prof. Sunhee Kim's Lab) on memory-emotion interaction mapping using multimodal physiological signals (ECG, EEG, GSR).
