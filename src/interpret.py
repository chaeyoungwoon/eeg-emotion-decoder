"""
Interpretability for the EEG emotion decoders.

Part A: SHAP on the XGBoost band-power model
  Fits XGBoost on all subjects (same hyperparameters as the LOSO baseline),
  explains a stratified sample of epochs with TreeExplainer, and aggregates
  mean |SHAP| by channel and by frequency band.

Part B: EEGNet learned filters (needs scripts/train_dual_decoders.py first)
  - Spatial: the depthwise conv weights (F1*D filters x 14 channels) of the
    valence and arousal decoders, drawn as scalp topomaps.
  - Temporal: the frequency response of each first-layer temporal filter,
    to see which EEG bands the network tuned itself to.

Outputs go to results/figures/ and results/metrics/shap_importance.csv.

Run:
  KMP_DUPLICATE_LIB_OK=TRUE ~/miniforge3/envs/bci/bin/python src/interpret.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import BANDS
from src.loader import LABEL_NAMES

CHANNELS = ["AF3", "AF4", "F3", "F4", "F7", "F8", "FC5", "FC6",
            "O1", "O2", "P7", "P8", "T7", "T8"]          # CSV column order
BAND_NAMES = list(BANDS)
SFREQ = 128
N_EXPLAIN = 4000        # epochs explained by SHAP (stratified by class)
RANDOM_SEED = 42

METRICS = ROOT / "results" / "metrics"
MODELS  = ROOT / "results" / "models"
FIGS    = ROOT / "results" / "figures"


def _info():
    info = mne.create_info(CHANNELS, SFREQ, ch_types="eeg")
    info.set_montage("standard_1020")
    return info


def _topomap(values, ax, title, cmap="Reds", vlim=None):
    im, _ = mne.viz.plot_topomap(values, _info(), axes=ax, show=False, cmap=cmap,
                                 vlim=vlim or (None, None), contours=0,
                                 sensors=True, names=CHANNELS)
    ax.set_title(title, fontsize=10)
    return im


# ---------------------------------------------------------------------------
# Part A: SHAP on XGBoost band power
# ---------------------------------------------------------------------------

def shap_bandpower():
    import xgboost as xgb
    from src.models.baselines import make_xgboost

    X = np.load(METRICS / "features_bandpower.npy")
    y = np.load(METRICS / "labels.npy")

    print("Fitting XGBoost on all subjects …")
    model = make_xgboost().fit(X, y)

    rng = np.random.default_rng(RANDOM_SEED)
    per_class = N_EXPLAIN // len(LABEL_NAMES)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], per_class, replace=False)
                          for c in LABEL_NAMES])

    # XGBoost's built-in TreeSHAP (exact, same algorithm as shap.TreeExplainer,
    # and immune to shap/xgboost version mismatches). Output: (n, classes, features+1)
    print(f"Computing SHAP values for {len(idx)} epochs …")
    contribs = model.get_booster().predict(xgb.DMatrix(X[idx]), pred_contribs=True)
    sv = contribs[:, :, :-1].transpose(0, 2, 1)                  # drop bias -> (n, 70, classes)
    imp = np.abs(sv).mean(axis=0)                                # (70, classes)

    # Feature layout is band-major: [delta_ch0..ch13, theta_ch0..ch13, ...]
    imp = imp.reshape(len(BAND_NAMES), len(CHANNELS), -1)        # (band, ch, class)
    overall = imp.sum(axis=-1)                                   # (band, ch)

    rows = [{"band": b, "channel": ch, "class": LABEL_NAMES[k], "mean_abs_shap": imp[i, j, k]}
            for i, b in enumerate(BAND_NAMES) for j, ch in enumerate(CHANNELS)
            for k in range(imp.shape[-1])]
    pd.DataFrame(rows).to_csv(METRICS / "shap_importance.csv", index=False)

    # Band x channel heatmap
    fig, ax = plt.subplots(figsize=(9, 3.4))
    im = ax.imshow(overall, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(CHANNELS)), CHANNELS)
    ax.set_yticks(range(len(BAND_NAMES)), BAND_NAMES)
    ax.set_title("XGBoost band power: mean |SHAP| summed over classes")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(FIGS / "shap_band_channel_heatmap.png", dpi=160)
    plt.close(fig)

    # Channel importance topomap, overall and per band
    fig, axes = plt.subplots(1, len(BAND_NAMES) + 1, figsize=(15, 3))
    _topomap(overall.sum(axis=0), axes[0], "all bands")
    vmax = overall.max()
    for ax, b, vals in zip(axes[1:], BAND_NAMES, overall):
        _topomap(vals, ax, b, vlim=(0, vmax))
    fig.suptitle("Where the XGBoost model looks: channel importance (mean |SHAP|)")
    fig.savefig(FIGS / "shap_topomaps.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    top = (pd.DataFrame(overall, index=BAND_NAMES, columns=CHANNELS)
           .stack().sort_values(ascending=False).head(8))
    print("Top band/channel features:\n" + top.round(4).to_string())
    print("Band totals:\n" + pd.Series(overall.sum(1), BAND_NAMES).round(4).to_string())


# ---------------------------------------------------------------------------
# Part B: EEGNet filters
# ---------------------------------------------------------------------------

def eegnet_filters():
    import torch
    from src.models.eegnet import EEGNet

    paths = {d: MODELS / f"{d}_eegnet.pt" for d in ("valence", "arousal")}
    if not all(p.exists() for p in paths.values()):
        print("EEGNet decoders not found; run scripts/train_dual_decoders.py first. Skipping.")
        return

    fig_s, axes_s = plt.subplots(2, 5, figsize=(14, 6))
    fig_t, axes_t = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    freqs = np.fft.rfftfreq(512, d=1 / SFREQ)

    for row, (name, path) in enumerate(paths.items()):
        model = EEGNet(n_classes=2)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        temporal = model.block1[0].weight.detach().numpy()[:, 0, 0, :]   # (F1, kern)
        spatial  = model.block1[2].weight.detach().numpy()[:, 0, :, 0]   # (F1*D, C)

        # Spatial: overall |weight| plus the 4 filters with the largest norm
        _topomap(np.abs(spatial).mean(0), axes_s[row, 0], f"{name}: mean |w|")
        for ax, k in zip(axes_s[row, 1:], np.argsort(-np.linalg.norm(spatial, axis=1))[:4]):
            lim = np.abs(spatial[k]).max()
            _topomap(spatial[k], ax, f"{name}: filter {k}", cmap="RdBu_r", vlim=(-lim, lim))

        # Temporal: magnitude response of each temporal kernel
        resp = np.abs(np.fft.rfft(temporal, n=512, axis=1))
        resp /= resp.max(axis=1, keepdims=True)
        ax = axes_t[row]
        for r in resp:
            ax.plot(freqs, r, alpha=0.7)
        for lo, hi in BANDS.values():
            ax.axvline(lo, color="grey", lw=0.5, ls=":")
        ax.set_xlim(0, 50)
        ax.set_xlabel("Hz")
        ax.set_title(f"{name}: temporal filter responses")
        peaks = freqs[resp.argmax(axis=1)]
        print(f"{name} temporal filter peak frequencies (Hz): {np.round(np.sort(peaks), 1).tolist()}")

    axes_t[0].set_ylabel("normalized gain")
    fig_s.suptitle("EEGNet learned spatial filters (depthwise conv weights)")
    fig_s.savefig(FIGS / "eegnet_spatial_filters.png", dpi=160, bbox_inches="tight")
    fig_t.tight_layout()
    fig_t.savefig(FIGS / "eegnet_temporal_filters.png", dpi=160)
    plt.close("all")


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    shap_bandpower()
    eegnet_filters()
    print(f"\nFigures saved to {FIGS}")
