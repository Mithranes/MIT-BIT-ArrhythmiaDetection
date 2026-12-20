# src/ecg/predict.py
import numpy as np, torch, joblib, wfdb
from scipy.signal import filtfilt

from ecg.data import (BASE, MODELS_DIR, SEED, PRE, POST, CLASSES, CLASS_TO_INT, AAMI_MAP,
                      B_FILT, A_FILT, rr_features, residual_channel)
from ecg.model import ECGNetRR_2ch


def load_models():
    models = []
    for s in [SEED, SEED + 1, SEED + 2]:
        m = ECGNetRR_2ch()
        m.load_state_dict(torch.load(MODELS_DIR / f"ecgnet_rr_2ch_seed{s}.pt", map_location="cpu"))
        models.append(m.eval())
    return models, joblib.load(MODELS_DIR / "rr_scaler.joblib")


def predict_signal(sig, r, symbols=None, models=None, scaler=None):
    """sig: raw MLII at 360 Hz. r: sorted R-peak positions. symbols: optional annotation symbols
    (with them, Q beats are used for timing but not classified, exactly like training).
    Returns (positions, probs[n, 4])."""
    if models is None:
        models, scaler = load_models()
    sig, r = np.asarray(sig, dtype=np.float64), np.asarray(r)
    clean = filtfilt(B_FILT, A_FILT, sig)
    rr_all = rr_features(r)                                    # timing on ALL beats

    keep = []
    for k, s in enumerate(r):
        if symbols is not None and AAMI_MAP.get(symbols[k]) not in CLASS_TO_INT:
            continue
        if s - PRE < 0 or s + POST > len(clean):
            continue
        keep.append(k)
    if not keep:
        return r[:0], np.zeros((0, 4), dtype=np.float32)

    beats = np.array([clean[r[k]-PRE:r[k]+POST] for k in keep], dtype=np.float32)
    beats = (beats - beats.mean(1, keepdims=True)) / (beats.std(1, keepdims=True) + 1e-8)
    X2 = torch.tensor(residual_channel(beats))                 # residual on KEPT beats only
    rr = torch.tensor(scaler.transform(rr_all[keep]), dtype=torch.float32)

    probs = np.zeros((len(keep), 4), dtype=np.float32)
    with torch.no_grad():
        for m in models:
            for i in range(0, len(X2), 4096):
                probs[i:i+4096] += torch.softmax(m(X2[i:i+4096], rr[i:i+4096]), 1).numpy() / len(models)
    return r[keep], probs


def predict_record(rid, models=None, scaler=None):
    """A MIT-BIH record using its annotated beat positions (as in the notebook)."""
    rec = wfdb.read_record(BASE + rid, layout="uniform")
    lead = [s.name for s in rec.metadata.signals].index("MLII")
    ann = wfdb.read_annotations(BASE + rid + ".atr")
    idx = [i for i, s in enumerate(ann.symbol) if s in AAMI_MAP]
    r = np.array(ann.sample)[idx]
    syms = [ann.symbol[i] for i in idx]
    return predict_signal(rec.signals.values[:, lead], r, syms, models, scaler)