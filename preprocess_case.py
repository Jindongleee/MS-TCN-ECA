"""
preprocess_case.py -- CASE dataset raw ECG -> model-ready tensors

Pipeline:
  1. Downsample 1000Hz -> 256Hz
  2. 5th-order Butterworth bandpass filter, 5-45Hz
  3. Non-overlapping 10s windows (2560 samples), per-window Min-Max normalization
  4. Use only the 8 emotion-elicitation video segments per subject
  5. Label = mean Valence/Arousal annotation over the window,
     thresholded into 3 classes: Low (<4.0) / Mid (4.0-6.0) / High (>6.0)
  6. Subject ID is saved alongside each window, enabling both 5-fold CV (train.py)
     and Leave-One-Subject-Out evaluation (train_loso.py) from the same preprocessed data.

Output: data/{X.npy, val_label.npy, aro_label.npy, subject.npy}

Requires the CASE dataset (https://gitlab.com/karan-shr/case_dataset), downloaded
separately and pointed at via CASE_DIR below.
"""

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, resample_poly

CASE_DIR  = "./CASE_full"                       # <- point this at your local CASE download
PHYS_DIR  = os.path.join(CASE_DIR, "data/interpolated/physiological")
ANNO_DIR  = os.path.join(CASE_DIR, "data/interpolated/annotations")
OUT_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

FS_ORIG   = 1000
FS_TARGET = 256
WIN_SEC   = 10
WIN_LEN   = FS_TARGET * WIN_SEC      # 2560
STIM_VIDEOS = [1, 2, 3, 4, 5, 6, 7, 8]   # emotion-elicitation videos
N_SUBJECTS  = 30


def to_class(score):
    if score < 4.0:  return 0   # Low
    if score <= 6.0: return 1   # Mid
    return 2                    # High


def bandpass_sos(sig, fs=FS_TARGET, lo=5, hi=45, order=5):
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, sig)


def minmax(sig):
    mn, mx = sig.min(), sig.max()
    if mx - mn < 1e-8:
        return np.zeros_like(sig)
    return (sig - mn) / (mx - mn)


def process_subject(sub_id):
    """One subject -> list of (window, valence_class, arousal_class)."""
    phys = pd.read_csv(os.path.join(PHYS_DIR, f"sub_{sub_id}.csv"))
    anno = pd.read_csv(os.path.join(ANNO_DIR, f"sub_{sub_id}.csv"))

    Xs, vals, aros = [], [], []

    for vid in STIM_VIDEOS:
        ecg = phys.loc[phys.video == vid, "ecg"].values.astype(np.float64)
        a_v = anno.loc[anno.video == vid, "valence"].values.astype(np.float64)
        a_a = anno.loc[anno.video == vid, "arousal"].values.astype(np.float64)
        if len(ecg) < FS_ORIG * WIN_SEC or len(a_v) == 0:
            continue

        ecg_ds = resample_poly(ecg, FS_TARGET, FS_ORIG)
        ecg_bp = bandpass_sos(ecg_ds)

        n_win = len(ecg_bp) // WIN_LEN
        for w in range(n_win):
            seg = ecg_bp[w * WIN_LEN:(w + 1) * WIN_LEN]
            seg = minmax(seg)

            # map this window's time span onto the annotation stream (~20Hz)
            frac_lo = (w * WIN_LEN) / len(ecg_bp)
            frac_hi = ((w + 1) * WIN_LEN) / len(ecg_bp)
            i_lo = int(frac_lo * len(a_v))
            i_hi = max(int(frac_hi * len(a_v)), i_lo + 1)

            v_mean = float(np.mean(a_v[i_lo:i_hi]))
            a_mean = float(np.mean(a_a[i_lo:i_hi]))

            Xs.append(seg.astype(np.float32))
            vals.append(to_class(v_mean))
            aros.append(to_class(a_mean))

    return Xs, vals, aros


def build():
    all_X, all_val, all_aro, all_subj = [], [], [], []

    for sub_id in range(1, N_SUBJECTS + 1):
        Xs, vals, aros = process_subject(sub_id)
        all_X.extend(Xs)
        all_val.extend(vals)
        all_aro.extend(aros)
        all_subj.extend([sub_id] * len(Xs))
        print(f"  sub {sub_id:2d}: {len(Xs):3d} windows "
              f"| V{np.bincount(vals, minlength=3).tolist()} "
              f"| A{np.bincount(aros, minlength=3).tolist()}")

    X    = np.array(all_X)[:, None, :]    # (N, 1, 2560)
    val  = np.array(all_val, dtype=np.int64)
    aro  = np.array(all_aro, dtype=np.int64)
    subj = np.array(all_subj, dtype=np.int64)
    return X, val, aro, subj


def save(X, val, aro, subj):
    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "X.npy"), X)
    np.save(os.path.join(OUT_DIR, "val_label.npy"), val)
    np.save(os.path.join(OUT_DIR, "aro_label.npy"), aro)
    np.save(os.path.join(OUT_DIR, "subject.npy"), subj)
    print(f"\nSaved: {OUT_DIR}")
    print(f"  X={X.shape}, V dist={np.bincount(val).tolist()}, "
          f"A dist={np.bincount(aro).tolist()}, subjects={len(np.unique(subj))}")


if __name__ == "__main__":
    print("=== Building windows from raw CASE signals (videos 1-8, 256Hz, 5-45Hz, 10s) ===")
    X, val, aro, subj = build()
    save(X, val, aro, subj)
