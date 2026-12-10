"""
Phase 2 demo: an environment that reacts to decoded emotion.

Replays EEG from a subject the decoders never trained on (DEMO_SUBJECT in
results/models/norm_stats.npz) in 2-second windows. Each window goes through
the valence and arousal EEGNet decoders; the smoothed output is a point in
Russell's circumplex, and the environment panel changes with the quadrant.
High arousal plus negative valence (the aversion zone) makes the environment
back off.

This is a replay of recorded data, not a live headset. A live version would
swap `windows()` for a Lab Streaming Layer inlet with the same (14, 256) shape.

Run:
  KMP_DUPLICATE_LIB_OK=TRUE ~/miniforge3/envs/bci/bin/streamlit run app/streamlit_demo.py
"""

import sys
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.loader import LABEL_NAMES, STEP_SAMPLES, WINDOW_SAMPLES, load_recording
from src.models.eegnet import EEGNet

MODELS = ROOT / "results" / "models"
CHANNELS = ["AF3", "AF4", "F3", "F4", "F7", "F8", "FC5", "FC6",
            "O1", "O2", "P7", "P8", "T7", "T8"]

ZONES = {
    # (valence_positive, arousal_high): (name, background, environment response)
    (False, True):  ("Aversion", "#7f1d1d",
                     "Threat signature. The environment dims, slows down and pulls back."),
    (True,  True):  ("Excitement", "#a16207",
                     "Positive and engaged. The environment adds detail and pace."),
    (True,  False): ("Calm", "#1e3a8a",
                     "Relaxed and content. The environment holds steady."),
    (False, False): ("Boredom", "#374151",
                     "Disengaged. The environment introduces something new."),
}


@st.cache_resource
def load_decoders():
    stats = np.load(MODELS / "norm_stats.npz")
    decoders = {}
    for name in ("valence", "arousal"):
        m = EEGNet(n_classes=2)
        m.load_state_dict(torch.load(MODELS / f"{name}_eegnet.pt", map_location="cpu"))
        decoders[name] = m.eval()
    return decoders, stats["mean"], stats["std"], int(stats["demo_subject"])


@st.cache_data
def load_session(subject: int, game: int) -> np.ndarray:
    return load_recording(subject, game).T          # (14, n_samples)


def windows(signal: np.ndarray):
    for start in range(0, signal.shape[1] - WINDOW_SAMPLES + 1, STEP_SAMPLES):
        yield start, signal[:, start:start + WINDOW_SAMPLES]


def decode(decoders, window, mean, std):
    x = (window - mean[:, None]) / std[:, None]
    x = torch.from_numpy(x.astype(np.float32))[None, None]   # (1, 1, 14, 256)
    with torch.no_grad():
        return {k: torch.softmax(m(x), 1)[0, 1].item() for k, m in decoders.items()}


def circumplex(trail: pd.DataFrame):
    quad = pd.DataFrame({"x": [0.5], "y": [0.5]})
    axes = (alt.Chart(quad).mark_rule(color="#9ca3af").encode(x="x:Q")
            + alt.Chart(quad).mark_rule(color="#9ca3af").encode(y="y:Q"))
    scale = alt.Scale(domain=[0, 1])
    path = alt.Chart(trail).mark_line(opacity=0.35).encode(
        x=alt.X("valence:Q", scale=scale, title="valence  (negative → positive)"),
        y=alt.Y("arousal:Q", scale=scale, title="arousal  (low → high)"),
        order="t:Q")
    head = alt.Chart(trail.tail(1)).mark_circle(size=260, color="#ef4444").encode(
        x="valence:Q", y="arousal:Q")
    return (axes + path + head).properties(height=360)


def environment_panel(zone_key, v, a):
    name, bg, text = ZONES[zone_key]
    return f"""
    <div style="background:{bg};color:#f9fafb;border-radius:14px;padding:28px;
                min-height:180px;transition:background 0.8s;">
      <div style="font-size:13px;opacity:0.75;letter-spacing:0.08em">DECODED STATE</div>
      <div style="font-size:34px;font-weight:600;margin:4px 0 10px">{name}</div>
      <div style="font-size:16px">{text}</div>
      <div style="font-size:13px;opacity:0.75;margin-top:14px">
        P(positive valence) = {v:.2f} · P(high arousal) = {a:.2f}</div>
    </div>"""


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Neural Environment", layout="wide")
st.title("Neural Environment: Phase 2 demo")

if not (MODELS / "norm_stats.npz").exists():
    st.error("Decoders not found. Run `scripts/train_dual_decoders.py` first.")
    st.stop()

decoders, MEAN, STD, DEMO_SUBJECT = load_decoders()

with st.sidebar:
    st.markdown(f"Replaying **subject S{DEMO_SUBJECT:02d}**, who was held out of training.")
    game = st.selectbox("Stimulus the subject was playing", [1, 2, 3, 4],
                        format_func=lambda g: f"G{g}: {LABEL_NAMES[g - 1]}")
    speed = st.slider("Playback speed (x real time)", 1, 20, 8)
    smoothing = st.slider("Smoothing (EMA alpha)", 0.05, 1.0, 0.3,
                          help="Lower is steadier; 1.0 shows raw per-window output.")
    start_s = st.slider("Start at (seconds into the recording)", 0, 200, 60,
                        help="The first minute of each game is a warm-up; decoding settles after it.")
    n_windows = st.slider("Windows to play", 10, 230, 90)
    run = st.button("Play", type="primary")

st.caption("Two binary EEGNet decoders (valence, arousal) place the user in Russell's "
           "circumplex every 2 s window. Recorded GAMEEMO EEG stands in for a live headset.")

left, right = st.columns([1, 1])
env_slot, chart_slot = left.empty(), right.empty()
eeg_slot, stats_slot = st.empty(), st.empty()

if run:
    signal = load_session(DEMO_SUBJECT, game)
    trail, v_s, a_s = [], 0.5, 0.5
    signal = signal[:, start_s * 128:]
    for t, (start, w) in enumerate(windows(signal)):
        if t >= n_windows:
            break
        p = decode(decoders, w, MEAN, STD)
        v_s += smoothing * (p["valence"] - v_s)
        a_s += smoothing * (p["arousal"] - a_s)
        trail.append({"t": t, "valence": v_s, "arousal": a_s})

        env_slot.markdown(environment_panel((v_s >= 0.5, a_s >= 0.5), v_s, a_s),
                          unsafe_allow_html=True)
        chart_slot.altair_chart(circumplex(pd.DataFrame(trail[-40:])), width="stretch")
        eeg_slot.line_chart(pd.DataFrame(w[[2, 3, 12, 13]].T, columns=["F3", "F4", "T7", "T8"]),
                            height=160)
        time.sleep((STEP_SAMPLES / 128) / speed)

    df = pd.DataFrame(trail)
    zones = df.apply(lambda r: ZONES[(r.valence >= 0.5, r.arousal >= 0.5)][0], axis=1)
    stats_slot.markdown(
        f"**Session summary:** {len(df)} windows · time in each zone: "
        + " · ".join(f"{z} {100 * c / len(df):.0f}%" for z, c in zones.value_counts().items()))
