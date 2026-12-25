# EEG Emotion Decoder — Project State

## What this project is
Phase 1 of a 2-phase BCI project. Phase 2: valence + arousal EEGNet decoders drive a fully local Streamlit environment (no external APIs).

## Dataset
GAMEEMO — 28 subjects, 4 classes (boring/calm/horror/funny), 14-channel EEG at 128Hz, preprocessed CSVs in data/GAMEEMO/

## Completed
- src/loader.py — loads all subjects, epochs into (33264, 14, 256), perfectly balanced
- src/features.py — band power and DE features saved to results/metrics/
- src/models/baselines.py — XGBoost LOSO done
  - XGBoost + bandpower: acc=0.403, f1=0.377, auc=0.666
  - XGBoost + DE: acc=0.396, f1=0.365, auc=0.666
- src/models/eegnet.py — 4-class LOSO done: acc=0.546, f1=0.514, auc=0.796
- src/interpret.py — SHAP (XGBoost native pred_contribs) + EEGNet filter plots
- scripts/train_dual_decoders.py — valence/arousal LOSO + deployment models (S18 held out for the demo)
- app/streamlit_demo.py — Phase 2 replay demo

## Next steps
1. Dual-decoder LOSO done: valence acc=0.663, auc=0.732; arousal acc=0.702, auc=0.769
2. Ablation: drop gamma / T7-T8 to test the EMG-artifact hypothesis

## Environment
conda env: bci | Python 3.10 | Mac Apple Silicon
Run with: conda run -n bci python src/...
Set KMP_DUPLICATE_LIB_OK=TRUE. Base conda is broken; call ~/miniforge3/envs/bci/bin/python directly.
