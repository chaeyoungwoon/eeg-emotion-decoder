"""
train_dual_decoders.py

Train two parallel binary EEGNet classifiers on GAMEEMO:

  Valence decoder : G2+G4 (positive=1) vs G1+G3 (negative=0)
  Arousal decoder : G3+G4 (high=1)    vs G1+G2 (low=0)

Evaluation is 28-fold leave-one-subject-out. Within each fold:
  - normalization stats come from the 27 training subjects only
  - early stopping uses whole held-out training subjects, not random epochs
    (epochs overlap 50%, so a random epoch split leaks into validation)

Then trains deployment models on every subject except DEMO_SUBJECT, so the
Streamlit demo replays a person the decoders have never seen. Saves:
  results/models/valence_eegnet.pt
  results/models/arousal_eegnet.pt
  results/models/norm_stats.npz              per-channel mean/std + demo subject
  results/metrics/dual_decoder_results.csv   summary
  results/metrics/dual_decoder_per_subject.csv

Run:
  KMP_DUPLICATE_LIB_OK=TRUE ~/miniforge3/envs/bci/bin/python scripts/train_dual_decoders.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.eegnet import EEGNet
from src.loader import load_all

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RANDOM_SEED  = 42
EPOCHS       = 80
PATIENCE     = 15
BATCH_SIZE   = 64
LR           = 1e-3
WEIGHT_DECAY = 1e-4
N_VAL_SUBJ   = 4      # training subjects held out per fold for early stopping
DEMO_SUBJECT = 18     # excluded from deployment models; replayed in the demo (a subject the LOSO decoders read well)

DEVICE = (
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available()         else
    torch.device("cpu")
)

# game_id (1-indexed) -> binary label
# GAMEEMO quadrants: G1 boring (LA/NV), G2 calm (LA/PV), G3 horror (HA/NV), G4 funny (HA/PV)
VALENCE_MAP = {1: 0, 2: 1, 3: 0, 4: 1}   # negative=0, positive=1
AROUSAL_MAP = {1: 0, 2: 0, 3: 1, 4: 1}   # low=0,      high=1

MODEL_DIR   = ROOT / "results" / "models"
METRICS_DIR = ROOT / "results" / "metrics"
CHECKPOINT  = METRICS_DIR / "dual_decoder_folds.partial.csv"   # delete to start over


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def compute_norm_stats(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std over all epochs and samples. X: (N, C, T) -> (C,), (C,)"""
    mean = X.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    std  = X.std(axis=(0, 2), dtype=np.float64).astype(np.float32)
    return mean, np.where(std < 1e-8, 1.0, std).astype(np.float32)


def normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean[None, :, None]) / std[None, :, None]).astype(np.float32)


def make_loader(X, y, shuffle):
    ds = TensorDataset(torch.from_numpy(X).unsqueeze(1), torch.from_numpy(y).long())
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def fit(X, y, subject_ids, mean, std):
    """Train EEGNet with subject-wise early stopping. Returns the best model."""
    torch.manual_seed(RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED)

    subjects  = np.unique(subject_ids)
    val_subj  = rng.choice(subjects, size=N_VAL_SUBJ, replace=False)
    val_mask  = np.isin(subject_ids, val_subj)

    Xn = normalize(X, mean, std)
    train_loader = make_loader(Xn[~val_mask], y[~val_mask], shuffle=True)
    val_loader   = make_loader(Xn[val_mask],  y[val_mask],  shuffle=False)
    n_val = int(val_mask.sum())

    model     = EEGNet(n_classes=2).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_loss, best_state, patience_ctr = float("inf"), None, 0
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                val_loss += criterion(model(xb), yb).item() * len(yb)
        val_loss /= n_val

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr  = 0
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_proba(model, X, mean, std):
    loader = make_loader(normalize(X, mean, std), np.zeros(len(X), dtype=np.int64), False)
    probs = []
    with torch.no_grad():
        for xb, _ in loader:
            probs.append(torch.softmax(model(xb.to(DEVICE)), 1).cpu().numpy())
    return np.concatenate(probs, axis=0)


# ---------------------------------------------------------------------------
# LOSO evaluation
# ---------------------------------------------------------------------------

def evaluate_loso(X, y, subject_ids, decoder_name):
    # Resume: each finished fold is appended to CHECKPOINT, and a restart skips it.
    done = pd.read_csv(CHECKPOINT) if CHECKPOINT.exists() else pd.DataFrame(
        columns=["decoder", "subject", "acc", "f1", "auc"])
    done = done[done.decoder == decoder_name]
    records = done.to_dict("records")
    if records:
        print(f"  resuming: {len(records)} folds already done", flush=True)

    for subj in np.unique(subject_ids):
        if int(subj) in set(done.subject.astype(int)):
            continue
        test  = subject_ids == subj
        train = ~test
        mean, std = compute_norm_stats(X[train])          # training subjects only
        model = fit(X[train], y[train], subject_ids[train], mean, std)
        prob  = predict_proba(model, X[test], mean, std)
        pred  = prob.argmax(1)

        rec = {
            "decoder": decoder_name,
            "subject": int(subj),
            "acc": accuracy_score(y[test], pred),
            "f1":  f1_score(y[test], pred, average="macro", zero_division=0),
            "auc": roc_auc_score(y[test], prob[:, 1]),
        }
        records.append(rec)
        pd.DataFrame([rec]).to_csv(CHECKPOINT, mode="a", index=False,
                                   header=not CHECKPOINT.exists())
        print(f"  S{subj:02d}  acc={rec['acc']:.3f}  f1={rec['f1']:.3f}  auc={rec['auc']:.3f}",
              flush=True)

    df = pd.DataFrame(records)
    print(f"  mean acc={df.acc.mean():.3f}±{df.acc.std(ddof=0):.3f}  "
          f"f1={df.f1.mean():.3f}  auc={df.auc.mean():.3f}", flush=True)
    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Device: {DEVICE}\n", flush=True)
    data     = load_all(verbose=False)
    X        = data["X"]
    game_ids = data["game_ids"]
    sids     = data["subject_ids"]

    labels = {
        "valence": np.array([VALENCE_MAP[g] for g in game_ids], dtype=np.int64),
        "arousal": np.array([AROUSAL_MAP[g] for g in game_ids], dtype=np.int64),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    per_subject = []
    for name, y in labels.items():
        print(f"=== {name.title()} decoder: LOSO ===", flush=True)
        t0 = time.time()
        per_subject.append(evaluate_loso(X, y, sids, name))
        print(f"  [{time.time() - t0:.0f}s]\n", flush=True)

    per_subject = pd.concat(per_subject, ignore_index=True)
    per_subject.to_csv(METRICS_DIR / "dual_decoder_per_subject.csv", index=False)
    summary = (per_subject.groupby("decoder")[["acc", "f1", "auc"]]
               .agg(["mean", lambda s: s.std(ddof=0)]).round(4))
    summary.columns = [f"{m}_{'mean' if s == 'mean' else 'std'}" for m, s in summary.columns]
    summary.reset_index().to_csv(METRICS_DIR / "dual_decoder_results.csv", index=False)
    print(summary, flush=True)

    # Deployment models: every subject except the demo subject
    keep = sids != DEMO_SUBJECT
    mean, std = compute_norm_stats(X[keep])
    for name, y in labels.items():
        path = MODEL_DIR / f"{name}_eegnet.pt"
        if path.exists():
            print(f"\n{path.name} already exists, skipping", flush=True)
            continue
        print(f"\nTraining deployment {name} model (excluding S{DEMO_SUBJECT:02d}) …", flush=True)
        model = fit(X[keep], y[keep], sids[keep], mean, std)
        torch.save(model.state_dict(), path)
    np.savez(MODEL_DIR / "norm_stats.npz", mean=mean, std=std, demo_subject=DEMO_SUBJECT)
    print(f"\nSaved models and norm stats to {MODEL_DIR}", flush=True)
