# EEG Emotion Decoder -- Phase 1: Neural Affect Classification for Real-Time Adaptive BCI Systems

A cross-subject EEG emotion classifier trained on the GAMEEMO dataset, built as the first stage of a closed-loop brain-computer interface for emotion-adaptive environments.

---

## Motivation

I am a data science student at UCSD and I want to work on BCI for fully immersive VR. The concept comes from full-dive VR -- the kind depicted in Sword Art Online -- where the environment is not a screen you look at but a world you inhabit. The core problem with building something like that is not graphics or haptics: it is that a truly immersive environment has to respond to your actual mental and emotional state, not just your button presses. This project attacks the decoding half of that problem -- how do you take raw brain signals and reliably classify what someone is feeling, across different people, in real time?

---

## The Closed-Loop Vision

The full system looks like this:

```
EEG Headset -> Emotion Classifier -> Adaptive Environment -> User -> EEG Headset -> ...
```

The user wears an EEG headset. The classifier reads brain signals and outputs an emotion state. That state drives an adaptive environment conditioned on what the user is actually feeling. The environment shifts, the user's emotional state changes, the classifier picks that up, and the loop continues.

Phase 1 (this repository) is the classifier. Phase 2 is the neural environment -- a fully local Streamlit interface that responds in real time to the decoded brain state.

---

## Dataset: GAMEEMO

GAMEEMO is a publicly available EEG emotion dataset collected by Alakus, Gonen and Turkoglu (2020).

- 28 subjects wore a 14-channel Emotiv EPOC EEG headset
- Each subject played 4 video games, each designed to elicit a specific emotional response:
  - **G1: Train Sim World** -- boring/neutral
  - **G2: Unravel** -- calm/relaxed
  - **G3: Slender: The Arrival** -- horror/fear
  - **G4: Goat Simulator** -- funny/amusement
- After each game, subjects self-reported their emotional state to confirm the intended affect was induced
- EEG recorded at 128 Hz; recordings are approximately 5 minutes per game per subject
- Data was preprocessed by the dataset authors (artifact removal, bandpass filtering)

---

## Data Format

Each CSV contains a time series of EEG readings across 14 electrode channels, sampled at 128 Hz. One row equals 1/128th of a second.

**The 14 channels follow the 10-20 international electrode placement system:**

| Channel | Region | Notes |
|---------|---------|-------|
| AF3, AF4 | Prefrontal | Anterior frontal, overlies prefrontal cortex -- involved in executive function, emotional regulation |
| F3, F4 | Frontal | Overlies frontal lobe -- associated with motor planning and frontal alpha asymmetry, a marker of emotional valence |
| F7, F8 | Frontotemporal | Junction of frontal and temporal lobes -- linked to language and affective processing |
| FC5, FC6 | Frontocentral | Between frontal and central regions, overlies motor cortex and supplementary motor area |
| T7, T8 | Temporal | Over temporal lobes -- involved in auditory processing, memory, and emotional experience |
| P7, P8 | Parietal | Posterior parietal cortex -- spatial processing, attention, sensory integration |
| O1, O2 | Occipital | Primary visual cortex -- visual processing, alpha rhythms prominent here |

Each value is a floating-point microvolt reading, centered near zero after preprocessing. Typical EEG amplitude is on the order of 10--100 microvolts.

---

## Pipeline

```
Raw CSVs
   |
   v
Epoching (2s windows, 50% overlap)
   |
   v
Feature Extraction (band power or differential entropy per channel per band)
   |
   v
Model Training
   |
   v
LOSO Cross-Subject Evaluation
```

**Epoching:** Continuous EEG is segmented into 2-second windows with 50% overlap, producing 256-sample epochs per window across 14 channels. This yields 33,264 epochs total, balanced across four classes.

**Feature Extraction:** For each epoch, spectral features are computed in five frequency bands across all 14 channels. Two feature sets are evaluated: band power and differential entropy.

**Evaluation:** Leave-one-subject-out (LOSO) cross-validation. The model trains on 27 subjects and tests on the held-out subject, rotating through all 28 subjects. Reported metrics are averaged across all folds.

---

## Models and Results

| Model | Features | Accuracy | Macro F1 | AUC-ROC |
|-------|----------|----------|----------|---------|
| XGBoost | Band Power | 0.403 | 0.377 | 0.666 |
| XGBoost | Differential Entropy | 0.396 | 0.365 | 0.666 |
| EEGNet | Raw epochs | **0.546** | **0.514** | **0.796** |
| Chance baseline | -- | 0.250 | 0.250 | 0.500 |

Chance baseline is 25% (4 classes, perfectly balanced dataset). EEGNet beats the best spectral-feature model by 14 accuracy points and 0.13 AUC, so learned temporal and spatial filters carry information that fixed band summaries throw away. Per-subject spread is wide (accuracy std 0.18), which is typical for cross-subject EEG. All evaluation is cross-subject LOSO -- not within-subject. This distinction matters and is discussed in the next section.

---

## Feature Extraction

**Band Power** is the average signal power within a specific frequency range, computed via Welch's method. It captures how active a particular brain rhythm is during an epoch.

**Differential Entropy (DE)** is the entropy of a continuous probability distribution. For a Gaussian-distributed band-filtered signal, DE simplifies to the log of the variance in that band. It is more discriminative than raw band power for emotion classification and is the feature used in several state-of-the-art EEG affective computing systems.

Both features are computed for each of the five canonical EEG frequency bands:

| Band | Hz Range | Cognitive associations |
|------|----------|------------------------|
| Delta | 1--4 Hz | Deep sleep, unconscious processing |
| Theta | 4--8 Hz | Drowsiness, light sleep, meditative states, working memory |
| Alpha | 8--13 Hz | Relaxed wakefulness, idle cortex; suppressed under stress and cognitive load |
| Beta | 13--30 Hz | Active thinking, focus, alertness, anxiety |
| Gamma | 30--50 Hz | High-level processing, binding of sensory features, active engagement |

Alpha suppression is a reliable marker of arousal and stress -- alpha power drops when the brain shifts from idle to engaged. Frontal alpha asymmetry (relative left vs. right frontal alpha) correlates with emotional valence. Gamma activity increases during active cognitive and emotional processing. These relationships are why spectral features are the standard baseline. EEGNet's first layer learns its own band-pass filters, and on this dataset that beat the hand-built features.

---

## Cross-Subject Generalization

This is the hard problem in EEG-based BCI. EEG signals vary substantially between individuals -- the same mental state produces different spatial and spectral signatures depending on head geometry, electrode contact quality, and individual neural organization. A model trained and tested on the same person can exploit those individual quirks and report inflated accuracy. That accuracy is not meaningful for a real product, which must work on a user it has never seen before.

Most published EEG emotion recognition work reports within-subject accuracy. Numbers like 80--90% appear frequently in the literature and are mostly artifacts of this evaluation choice. Cross-subject LOSO is the meaningful benchmark: it tests whether the model has learned something about the relationship between brain states and emotions in general, not just for one person.

This project evaluates cross-subject only. The 40% (XGBoost) and 55% (EEGNet) accuracies are lower than numbers often cited in papers, but they reflect a harder and more honest evaluation. Closing this gap -- through better features, domain adaptation, or subject-invariant representations -- is the central technical problem.

---

## Interpretability

`src/interpret.py` asks which electrodes and frequency bands drive the decoders, and whether that matches known neuroscience.

**SHAP on the XGBoost band-power model.** XGBoost's built-in TreeSHAP was run on a class-stratified sample of 4,000 epochs, with mean |SHAP| aggregated by band and channel:

![SHAP topomaps](results/figures/shap_topomaps.png)

- Beta (13--30 Hz) carries the most attribution, then gamma and delta. Alpha and theta contribute the least.
- The strongest single features are beta at O2, gamma at T8 and beta at T8.
- **Caveat:** high-frequency power at the temporal electrodes (T7/T8) sits right over the jaw and temporalis muscles, and is a textbook EMG artifact signature. The horror and comedy games plausibly produce more facial tension and laughter than the boring and calm ones, so part of what the baseline "decodes" may be muscle activity rather than cortical emotion. A follow-up would drop gamma, or the temporal channels, and measure how much accuracy survives.

**EEGNet learned filters.** Spatial filters (depthwise conv weights) of the valence and arousal decoders are drawn as scalp topomaps, and the first-layer temporal kernels as frequency responses: `results/figures/eegnet_spatial_filters.png` and `results/figures/eegnet_temporal_filters.png`.

![EEGNet temporal filters](results/figures/eegnet_temporal_filters.png)

The first-layer kernels of both decoders peak in two places: theta (about 4 Hz) and beta (about 23 Hz). That lines up with the SHAP result, where beta carried the most attribution. The arousal decoder also keeps a kernel near 35 Hz, so the same EMG caveat applies to it.

---

## Phase 2: Neural Environment

Two parallel binary EEGNet decoders classify valence (positive/negative) and arousal (calm/excited) independently from raw EEG (`scripts/train_dual_decoders.py`). The labels follow GAMEEMO's game quadrants: boring = low arousal/negative, calm = low arousal/positive, horror = high arousal/negative, funny = high arousal/positive. Together the two outputs define a position in Russell's 2D circumplex model of emotion.

Both decoders are scored with the same 28-fold LOSO. Inside each fold, normalization statistics come from the training subjects only, and early stopping uses four whole held-out training subjects. A random epoch split would leak, because 2-second windows overlap by 50%.

| Decoder | Accuracy | Macro F1 | AUC-ROC |
|---------|----------|----------|---------|
| Valence | 0.663 | 0.647 | 0.732 |
| Arousal | **0.702** | **0.685** | **0.769** |
| Chance | 0.500 | 0.500 | 0.500 |

Both decoders beat chance for most held-out subjects (valence 26/28, arousal 25/28). Arousal is easier, which fits the quadrant design: horror and comedy versus a train simulator and a calm puzzle game differ more in engagement than in pleasantness. Spread across subjects is wide (accuracy std 0.12 valence, 0.17 arousal); S18 is above 0.90 on both, while a few subjects sit at or below chance. Per-subject numbers are in `results/metrics/dual_decoder_per_subject.csv`.

The deployment models are trained on 27 subjects and leave out S18. `app/streamlit_demo.py` replays S18's recordings window by window, so the demo always shows a person the decoders have never seen. S18 was picked because the LOSO decoders read them well (0.90 valence, 0.92 arousal accuracy): each game lands in its own quadrant 80--88% of the time. A typical subject is noisier. An earlier version replayed S28 (about 0.55 to 0.59 accuracy), and nearly every window from every game came out as aversion. Each 2-second window updates a smoothed point on the circumplex, and the environment panel changes with the quadrant. Replay stands in for a live headset; a Lab Streaming Layer inlet producing the same (14, 256) windows would make it live.

The aversion zone -- high arousal combined with negative valence -- is the neural signature of threat and discomfort. This is the closest non-invasive software approximation to the concept explored in Sword Art Online: a system that detects not what you do, but what your brain is experiencing. The NerveGear intercepts the brain's own signals. This project decodes them.

No external APIs. Fully local. The environment responds to brain signals alone.

---

## Setup and Reproduction

```bash
git clone https://github.com/chaeyoungwoon/eeg-emotion-decoder
cd eeg-emotion-decoder
conda create -n bci python=3.10
conda activate bci
pip install -r requirements.txt

# Download GAMEEMO dataset -- see data/README.md for instructions

python src/loader.py                    # verify data loads correctly
python src/features.py                  # extract band power and DE features
python src/models/baselines.py          # run XGBoost LOSO baselines
python src/models/eegnet.py             # 4-class EEGNet LOSO (MPS-accelerated on Apple Silicon)
python scripts/train_dual_decoders.py   # valence/arousal LOSO + deployment models
python src/interpret.py                 # SHAP + EEGNet filter figures
streamlit run app/streamlit_demo.py     # Phase 2 demo
```

Set `KMP_DUPLICATE_LIB_OK=TRUE` if you encounter library conflicts on macOS with MPS acceleration.

---

## References

- Alakus, T. B., Gonen, M., & Turkoglu, I. (2020). Database for an emotion recognition system based on EEG signals and various computer games -- GAMEEMO. *Biomedical Signal Processing and Control*, 60, 101951. https://doi.org/10.1016/j.bspc.2020.101951 (data: https://doi.org/10.17632/b3pn4kwpmn.3)
- Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., & Lance, B. J. (2018). EEGNet: A compact convolutional neural network for EEG-based brain-computer interfaces. *Journal of Neural Engineering*, 15(5), 056013.
- Duan, R. N., Zhu, J. Y., & Lu, B. L. (2013). Differential entropy feature for EEG-based emotion classification. *2013 6th International IEEE/EMBS Conference on Neural Engineering (NER)*, 81--84.
