"""
trainer.py - MS-TCN-ECA shared training/evaluation module

Core features:
  - Multi-seed automated runs + mean/std/SEM aggregation
  - Automatic confusion matrix accumulation (summed over all seeds x folds)
  - 5-fold CV (subject-dependent) shared implementation
  - LOSO-CV (subject-independent) shared implementation
  - Automatic JSON + TXT result logging

Usage (see train.py / train_loso.py):
  from trainer import run_multi_seed, DEFAULT_CONFIG
  from model import TCN

  config = dict(DEFAULT_CONFIG)
  config["seeds"] = [42, 123, 2024]

  def factory():
      return TCN(num_classes=3, drop_path_rate=0.15)

  run_multi_seed(factory, "valence", DATA_DIR, OUT_DIR, config, tag="ms_tcn_eca")

LOSO usage (see train_loso.py):
  from trainer import run_loso_multi_seed
  run_loso_multi_seed(factory, "valence", DATA_DIR, OUT_DIR, config, tag="ms_tcn_eca_loso")
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_CONFIG = {
    "num_folds":    5,
    "epochs":       200,
    "batch_size":   32,
    "lr":           5e-4,
    "weight_decay": 0.01,
    "num_classes":  3,
    "label_smooth": 0.1,
    "mixup_alpha":  0.2,
    "drop_path":    0.15,
    "seeds":        [42, 123, 2024],
}


# -- Dataset / Helpers --------------------------------------------------------

class ECGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def set_seed(seed):
    """Fix seed across python/numpy/torch/cuda."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_class_weights(labels, num_classes):
    counts  = np.bincount(labels, minlength=num_classes).astype(float)
    counts  = np.where(counts == 0, 1, counts)
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32).to(DEVICE)


# -- Mixup ---------------------------------------------------------------------

def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# -- Train / Evaluate -----------------------------------------------------------

def train_fold(model, train_loader, val_loader, class_weights, config):
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=config["label_smooth"],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"]
    )

    best_val_f1, best_state = 0.0, None

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            mixed_x, y_a, y_b_mix, lam = mixup_data(X_b, y_b, config["mixup_alpha"])
            optimizer.zero_grad()
            loss = mixup_criterion(criterion, model(mixed_x), y_a, y_b_mix, lam)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if epoch % 10 == 0 or epoch == config["epochs"]:
            model.eval()
            preds, trues = [], []
            with torch.no_grad():
                for X_b, y_b in val_loader:
                    preds.extend(model(X_b.to(DEVICE)).argmax(1).cpu().numpy())
                    trues.extend(y_b.numpy())
            vf1 = f1_score(trues, preds, average='weighted', zero_division=0)
            if vf1 > best_val_f1:
                best_val_f1 = vf1
                best_state  = {k: v.clone() for k, v in model.state_dict().items()}
            if epoch % 50 == 0:
                vacc = accuracy_score(trues, preds)
                print(f"    epoch {epoch:3d} | val_acc={vacc:.4f} val_wF1={vf1:.4f}")

    if best_state:
        model.load_state_dict(best_state)
    return model


def evaluate(model, loader):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X_b, y_b in loader:
            preds.extend(model(X_b.to(DEVICE)).argmax(1).cpu().numpy())
            trues.extend(y_b.numpy())
    acc = accuracy_score(trues, preds)
    wf1 = f1_score(trues, preds, average='weighted', zero_division=0)
    cm  = confusion_matrix(trues, preds, labels=list(range(3)))
    return acc, wf1, cm


# -- Confusion Matrix export -----------------------------------------------------

def save_confusion_matrix(cm, out_path, title="Confusion Matrix",
                           labels=("Low", "Mid", "High")):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=labels, yticklabels=labels,
        cbar=False, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# -- Single seed x 5-fold --------------------------------------------------------

def run_kfold(model_factory, target, data_dir, out_dir, config, seed):
    """
    Run 5-fold CV for a single seed (subject-dependent).
    model_factory: callable that returns a fresh model instance when called with no args.
    """
    X = np.load(os.path.join(data_dir, "X.npy"))
    y = np.load(os.path.join(data_dir, f"{target[:3]}_label.npy"))

    kf = KFold(n_splits=config["num_folds"], shuffle=True, random_state=seed)
    fold_accs, fold_f1s, cms_sum = [], [], None

    for fold, (trainval_idx, test_idx) in enumerate(kf.split(X)):
        print(f"\n[Seed {seed} | Fold {fold+1}/{config['num_folds']}]")

        rng = np.random.RandomState(seed + fold)
        rng.shuffle(trainval_idx)
        split     = int(len(trainval_idx) * 0.75)
        train_idx = trainval_idx[:split]
        val_idx   = trainval_idx[split:]
        print(f"  Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")

        dataset      = ECGDataset(X, y)
        train_loader = DataLoader(Subset(dataset, train_idx), config["batch_size"],
                                  shuffle=True,  num_workers=4, pin_memory=True)
        val_loader   = DataLoader(Subset(dataset, val_idx),   config["batch_size"],
                                  shuffle=False, num_workers=4, pin_memory=True)
        test_loader  = DataLoader(Subset(dataset, test_idx),  config["batch_size"],
                                  shuffle=False, num_workers=4, pin_memory=True)

        class_weights = get_class_weights(y[train_idx], config["num_classes"])

        model = model_factory().to(DEVICE)
        model = train_fold(model, train_loader, val_loader, class_weights, config)

        acc, wf1, cm = evaluate(model, test_loader)
        print(f"  -> Test: Acc={acc:.4f}, wF1={wf1:.4f}")
        fold_accs.append(acc)
        fold_f1s.append(wf1)
        cms_sum = cm if cms_sum is None else cms_sum + cm

        torch.save(
            model.state_dict(),
            os.path.join(out_dir, f"{target}_seed{seed}_fold{fold+1}.pt"),
        )

    return {"fold_accs": fold_accs, "fold_f1s": fold_f1s, "cm": cms_sum}


# -- Multi-seed x run_kfold + aggregation -----------------------------------------

def run_multi_seed(model_factory, target, data_dir, out_dir, config, tag=""):
    """
    Run run_kfold for each seed in config["seeds"], then aggregate.
    Saves: {target}_summary.json, {target}_results.txt, {target}_confusion_matrix.png
    """
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Multi-seed run: {tag or target.upper()}")
    print(f"  Seeds: {config['seeds']}")
    print(f"  Output: {out_dir}")
    print(f"{'='*60}")

    per_seed = {}
    cm_total = None

    for seed in config["seeds"]:
        set_seed(seed)
        result = run_kfold(model_factory, target, data_dir, out_dir, config, seed)
        per_seed[seed] = result
        cm_total = result["cm"] if cm_total is None else cm_total + result["cm"]

    seed_mean_accs = [float(np.mean(per_seed[s]["fold_accs"])) for s in config["seeds"]]
    seed_mean_f1s  = [float(np.mean(per_seed[s]["fold_f1s"]))  for s in config["seeds"]]
    n_seeds = len(config["seeds"])

    summary = {
        "target": target,
        "tag": tag,
        "seeds": config["seeds"],
        "per_seed": {
            str(s): {
                "fold_accs": per_seed[s]["fold_accs"],
                "fold_f1s":  per_seed[s]["fold_f1s"],
                "mean_acc":  float(np.mean(per_seed[s]["fold_accs"])),
                "mean_f1":   float(np.mean(per_seed[s]["fold_f1s"])),
            }
            for s in config["seeds"]
        },
        "seed_mean_acc": float(np.mean(seed_mean_accs)),
        "seed_std_acc":  float(np.std(seed_mean_accs, ddof=1)) if n_seeds > 1 else 0.0,
        "seed_sem_acc":  float(np.std(seed_mean_accs, ddof=1) / np.sqrt(n_seeds)) if n_seeds > 1 else 0.0,
        "seed_mean_f1":  float(np.mean(seed_mean_f1s)),
        "seed_std_f1":   float(np.std(seed_mean_f1s, ddof=1)) if n_seeds > 1 else 0.0,
        "seed_sem_f1":   float(np.std(seed_mean_f1s, ddof=1) / np.sqrt(n_seeds)) if n_seeds > 1 else 0.0,
        "config":        {k: v for k, v in config.items() if k != "seeds"},
    }

    with open(os.path.join(out_dir, f"{target}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    txt_path = os.path.join(out_dir, f"{target}_results.txt")
    with open(txt_path, "w") as f:
        f.write(f"Target: {target}  |  Tag: {tag}\n")
        f.write(f"Seeds: {config['seeds']}\n\n")
        for s in config["seeds"]:
            r = per_seed[s]
            f.write(f"Seed {s}:\n")
            for i, (a, w) in enumerate(zip(r["fold_accs"], r["fold_f1s"])):
                f.write(f"  Fold {i+1}: Acc={a:.4f}, wF1={w:.4f}\n")
            f.write(f"  Mean:    Acc={np.mean(r['fold_accs']):.4f}, "
                    f"wF1={np.mean(r['fold_f1s']):.4f}\n\n")
        f.write("--- Aggregate (seed-level mean +/- std, n={}) ---\n".format(n_seeds))
        f.write(f"Acc: {summary['seed_mean_acc']:.4f} +/- {summary['seed_std_acc']:.4f}  "
                f"(SEM +/-{summary['seed_sem_acc']:.4f})\n")
        f.write(f"wF1: {summary['seed_mean_f1']:.4f} +/- {summary['seed_std_f1']:.4f}  "
                f"(SEM +/-{summary['seed_sem_f1']:.4f})\n")

    save_confusion_matrix(
        cm_total,
        os.path.join(out_dir, f"{target}_confusion_matrix.png"),
        title=f"{tag or target.upper()} - {target} (all seeds x folds)",
    )

    print(f"\n{'='*60}")
    print(f"  Final ({tag or target.upper()} | {target})")
    print(f"  Acc: {summary['seed_mean_acc']:.4f} +/- {summary['seed_std_acc']:.4f}")
    print(f"  wF1: {summary['seed_mean_f1']:.4f} +/- {summary['seed_std_f1']:.4f}")
    print(f"  -> {out_dir}")
    print(f"{'='*60}")

    return summary


# -- LOSO-CV (Leave-One-Subject-Out) ----------------------------------------------

def run_loso(model_factory, target, data_dir, out_dir, config, seed):
    """
    Run LOSO-CV for a single seed -- one held-out subject per fold (subject-independent).
    Requires subject.npy (per-sample subject ID).
    """
    X = np.load(os.path.join(data_dir, "X.npy"))
    y = np.load(os.path.join(data_dir, f"{target[:3]}_label.npy"))
    subj_path = os.path.join(data_dir, "subject.npy")
    if not os.path.exists(subj_path):
        raise FileNotFoundError(f"LOSO requires: {subj_path} not found")
    subjects = np.load(subj_path)

    logo = LeaveOneGroupOut()
    n_subj = logo.get_n_splits(X, y, subjects)
    fold_accs, fold_f1s, cms_sum = [], [], None
    per_subj_results = {}

    for fold, (trainval_idx, test_idx) in enumerate(logo.split(X, y, subjects)):
        test_subj = int(subjects[test_idx[0]])
        n_test = len(test_idx)
        print(f"\n[Seed {seed} | LOSO {fold+1}/{n_subj} | test subject={test_subj}, n={n_test}]")

        rng = np.random.RandomState(seed + fold)
        rng.shuffle(trainval_idx)
        split_pt  = int(len(trainval_idx) * 0.875)   # train:val ~= 7:1
        train_idx = trainval_idx[:split_pt]
        val_idx   = trainval_idx[split_pt:]
        print(f"  Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {n_test}")

        dataset      = ECGDataset(X, y)
        train_loader = DataLoader(Subset(dataset, train_idx), config["batch_size"],
                                  shuffle=True,  num_workers=4, pin_memory=True)
        val_loader   = DataLoader(Subset(dataset, val_idx),   config["batch_size"],
                                  shuffle=False, num_workers=4, pin_memory=True)
        test_loader  = DataLoader(Subset(dataset, test_idx),  config["batch_size"],
                                  shuffle=False, num_workers=4, pin_memory=True)

        class_weights = get_class_weights(y[train_idx], config["num_classes"])

        model = model_factory().to(DEVICE)
        model = train_fold(model, train_loader, val_loader, class_weights, config)

        acc, wf1, cm = evaluate(model, test_loader)
        print(f"  -> Test subj {test_subj}: Acc={acc:.4f}, wF1={wf1:.4f}")
        fold_accs.append(acc)
        fold_f1s.append(wf1)
        cms_sum = cm if cms_sum is None else cms_sum + cm
        per_subj_results[test_subj] = {
            "acc": float(acc), "wf1": float(wf1), "n_test": int(n_test)
        }

    return {
        "fold_accs":   fold_accs,
        "fold_f1s":    fold_f1s,
        "cm":          cms_sum,
        "per_subject": per_subj_results,
    }


def run_loso_multi_seed(model_factory, target, data_dir, out_dir, config, tag=""):
    """
    Multi-seed LOSO-CV + automatic aggregation.
    Saves: {target}_loso_summary.json / _loso_results.txt / _loso_confusion_matrix.png

    NOTE: LOSO has (n_subjects) folds, so it is much slower than 5-fold. 1 seed is usually enough.
    """
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  LOSO-CV Multi-seed: {tag or target.upper()}")
    print(f"  Seeds: {config['seeds']}")
    print(f"  Output: {out_dir}")
    print(f"{'='*60}")

    per_seed = {}
    cm_total = None

    for seed in config["seeds"]:
        set_seed(seed)
        result = run_loso(model_factory, target, data_dir, out_dir, config, seed)
        per_seed[seed] = result
        cm_total = result["cm"] if cm_total is None else cm_total + result["cm"]

    seed_mean_accs = [float(np.mean(per_seed[s]["fold_accs"])) for s in config["seeds"]]
    seed_mean_f1s  = [float(np.mean(per_seed[s]["fold_f1s"]))  for s in config["seeds"]]
    n_seeds = len(config["seeds"])
    n_subj  = len(per_seed[config["seeds"][0]]["fold_accs"])

    summary = {
        "target":        target,
        "tag":           tag,
        "mode":          "LOSO-CV",
        "n_subjects":    n_subj,
        "seeds":         config["seeds"],
        "per_seed": {
            str(s): {
                "fold_accs":   per_seed[s]["fold_accs"],
                "fold_f1s":    per_seed[s]["fold_f1s"],
                "mean_acc":    float(np.mean(per_seed[s]["fold_accs"])),
                "mean_f1":     float(np.mean(per_seed[s]["fold_f1s"])),
                "per_subject": {str(k): v for k, v in per_seed[s]["per_subject"].items()},
            }
            for s in config["seeds"]
        },
        "seed_mean_acc": float(np.mean(seed_mean_accs)),
        "seed_std_acc":  float(np.std(seed_mean_accs, ddof=1)) if n_seeds > 1 else 0.0,
        "seed_mean_f1":  float(np.mean(seed_mean_f1s)),
        "seed_std_f1":   float(np.std(seed_mean_f1s, ddof=1)) if n_seeds > 1 else 0.0,
        "config":        {k: v for k, v in config.items() if k != "seeds"},
    }

    with open(os.path.join(out_dir, f"{target}_loso_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    txt_path = os.path.join(out_dir, f"{target}_loso_results.txt")
    with open(txt_path, "w") as f:
        f.write(f"Target: {target}  |  Tag: {tag}  |  Mode: LOSO-CV\n")
        f.write(f"Subjects (folds): {n_subj}\n")
        f.write(f"Seeds: {config['seeds']}\n\n")
        for s in config["seeds"]:
            r = per_seed[s]
            f.write(f"Seed {s}:\n  Per-subject:\n")
            for subj, sr in sorted(r["per_subject"].items()):
                f.write(f"    subj {subj:2d}: Acc={sr['acc']:.4f}, "
                        f"wF1={sr['wf1']:.4f}  (n={sr['n_test']})\n")
            f.write(f"  Mean: Acc={np.mean(r['fold_accs']):.4f}, "
                    f"wF1={np.mean(r['fold_f1s']):.4f}\n\n")
        f.write(f"--- Aggregate (seed-level mean, n_seeds={n_seeds}) ---\n")
        f.write(f"Acc: {summary['seed_mean_acc']:.4f} +/- {summary['seed_std_acc']:.4f}\n")
        f.write(f"wF1: {summary['seed_mean_f1']:.4f} +/- {summary['seed_std_f1']:.4f}\n")

    save_confusion_matrix(
        cm_total,
        os.path.join(out_dir, f"{target}_loso_confusion_matrix.png"),
        title=f"{tag or target.upper()} - {target} LOSO-CV (all seeds x subjects)",
    )

    print(f"\n{'='*60}")
    print(f"  Final LOSO ({tag or target.upper()} | {target})")
    print(f"  Subjects: {n_subj}")
    print(f"  Acc: {summary['seed_mean_acc']:.4f} +/- {summary['seed_std_acc']:.4f}")
    print(f"  wF1: {summary['seed_mean_f1']:.4f} +/- {summary['seed_std_f1']:.4f}")
    print(f"  -> {out_dir}")
    print(f"{'='*60}")

    return summary
