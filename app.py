import numpy as np, streamlit as st, wfdb
import matplotlib.pyplot as plt
from scipy.signal import filtfilt

from ecg.data import (BASE, CLASSES, AAMI_MAP, DS1, DS2, PACED, B_FILT, A_FILT,
                      FS, list_records)
from ecg.predict import load_models, predict_record

COLORS = {"N": "tab:green", "S": "tab:orange", "V": "tab:red", "F": "tab:purple"}

st.set_page_config(page_title="ECG arrhythmia classifier", layout="wide")
st.title("ECG arrhythmia classifier (MIT-BIH)")
st.caption("Research demo, not a medical device. Classes: N normal, S supraventricular, V ventricular, F fusion.")


@st.cache_resource
def get_models():
    return load_models()


@st.cache_data(show_spinner="Classifying record...")
def run_record(rid):
    models, scaler = get_models()
    pos, probs = predict_record(rid, models, scaler)
    rec = wfdb.read_record(BASE + rid, layout="uniform")
    lead = [s.name for s in rec.metadata.signals].index("MLII")
    sig = filtfilt(B_FILT, A_FILT, rec.signals.values[:, lead])
    ann = wfdb.read_annotations(BASE + rid + ".atr")
    truth = {int(s): AAMI_MAP[sym] for s, sym in zip(ann.sample, ann.symbol) if sym in AAMI_MAP}
    true_lbl = np.array([truth.get(int(p), "?") for p in pos])
    pred_lbl = np.array(CLASSES)[probs.argmax(1)]
    return sig, pos, probs, true_lbl, pred_lbl


records = [r for r in list_records() if r not in PACED]
rid = st.sidebar.selectbox("Record", records, index=records.index("100") if "100" in records else 0)
split = "DS2 (held-out test patient)" if rid in DS2 else "DS1 (used for training)"
st.sidebar.write(f"**Split:** {split}")
if rid in DS1:
    st.sidebar.warning("This patient was in the training data, so results here are optimistic.")

sig, pos, probs, true_lbl, pred_lbl = run_record(rid)

total_s = len(sig) / FS
win = st.sidebar.slider("Window length (s)", 5, 30, 10)
start = st.sidebar.slider("Start (s)", 0.0, float(max(total_s - win, 1)), 0.0, step=1.0)
a, b = int(start * FS), int((start + win) * FS)

fig, ax = plt.subplots(figsize=(14, 4))
t = np.arange(a, b) / FS
ax.plot(t, sig[a:b], color="black", lw=0.8)
m = (pos >= a) & (pos < b)
for c in CLASSES:
    sel = m & (pred_lbl == c)
    ax.scatter(pos[sel] / FS, sig[pos[sel]], color=COLORS[c], s=45, label=f"pred {c}", zorder=3)
wrong = m & (pred_lbl != true_lbl)
ax.scatter(pos[wrong] / FS, sig[pos[wrong]], facecolors="none", edgecolors="black",
           s=160, lw=1.5, label="disagrees with annotation", zorder=4)
ax.set_xlabel("seconds"); ax.set_ylabel("filtered MLII"); ax.legend(ncol=6, loc="upper right")
st.pyplot(fig)

st.subheader(f"Record {rid}: {len(pos)} beats")
col1, col2 = st.columns(2)
with col1:
    st.write("Beat counts")
    st.table({"class": CLASSES,
              "annotated": [int((true_lbl == c).sum()) for c in CLASSES],
              "predicted": [int((pred_lbl == c).sum()) for c in CLASSES]})
with col2:
    acc = float((pred_lbl == true_lbl).mean())
    st.metric("Beat accuracy (this record)", f"{acc:.3f}")
    for c in ["S", "V", "F"]:
        n = int((true_lbl == c).sum())
        if n:
            st.write(f"{c} recall: {float((pred_lbl[true_lbl == c] == c).mean()):.2f} ({n} beats)")

st.info("Uses the doctors' R-peak positions, offline, with next-beat timing. "
        "S and F are unreliable (few patients hold most of those beats).")