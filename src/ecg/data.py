# src/ecg/data.py
from pathlib import Path
import numpy as np, wfdb
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parents[2]
BASE = str(ROOT / "data" / "mit-bih-arrhythmia-database-1.0.0") + "/"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

SEED = 42
FS, PRE, POST = 360, 100, 110
W_SHORT, W_LONG = 10, 30
CLASSES = ["N", "S", "V", "F"]
CLASS_TO_INT = {c: i for i, c in enumerate(CLASSES)}
AAMI_MAP = {'N':'N','L':'N','R':'N','e':'N','j':'N',
            'A':'S','a':'S','J':'S','S':'S',
            'V':'V','E':'V','F':'F',
            '/':'Q','f':'Q','Q':'Q'}
PACED = {'102','104','107','217'}
DS1 = {'101','106','108','109','112','114','115','116','118','119','122','124',
       '201','203','205','207','208','209','215','220','223','230'}
DS2 = {'100','103','105','111','113','117','121','123','200','202','210','212',
       '213','214','219','221','222','228','231','232','233','234'}
B_FILT, A_FILT = butter(4, [0.5/180, 40.0/180], btype="band")


def list_records():
    import os
    return sorted(f.split('.')[0] for f in os.listdir(BASE) if f.endswith('.hea'))


def rr_features(r):
    """9 timing features per beat. r = positions of ALL annotated beats of one record."""
    gaps = np.diff(r) / FS
    med = np.median(gaps)
    out = []
    for k in range(len(r)):
        pre     = gaps[k-1] if k >= 1 else med
        post    = gaps[k] if k < len(gaps) else pre
        prev2   = gaps[k-2] if k >= 2 else pre
        local_s = gaps[max(0, k-1-W_SHORT):k].mean() if k >= 1 else pre
        local_l = gaps[max(0, k-1-W_LONG):k].mean() if k >= 1 else pre
        out.append([pre, post, local_s, pre/local_s, post/local_s,
                    local_l, pre/local_l, prev2, post/pre])
    return np.array(out, dtype=np.float32)


def residual_channel(beats):
    """Channel 0 = beat, channel 1 = beat minus median of the previous 30 beats (same record)."""
    X2 = np.zeros((len(beats), 2, beats.shape[1]), dtype=np.float32)
    for i in range(len(beats)):
        ref = np.median(beats[max(0, i-30):i], axis=0) if i >= 5 else np.median(beats[:30], axis=0)
        X2[i, 0], X2[i, 1] = beats[i], beats[i] - ref
    return X2


def load_record(rid):
    """One record -> (X2 [n,2,210], rr [n,9], y [n])."""
    rec = wfdb.read_record(BASE + rid, layout="uniform")
    ann = wfdb.read_annotations(BASE + rid + ".atr")
    lead = [s.name for s in rec.metadata.signals].index("MLII")
    sig = filtfilt(B_FILT, A_FILT, rec.signals.values[:, lead])

    keep = [i for i, s in enumerate(ann.symbol) if s in AAMI_MAP]
    r = np.array(ann.sample)[keep]
    syms = [ann.symbol[i] for i in keep]
    rr_all = rr_features(r)                       # timing uses ALL beats, incl. Q

    beats, y, rr = [], [], []
    for k, (s, sym) in enumerate(zip(r, syms)):
        cls = AAMI_MAP[sym]
        if cls not in CLASS_TO_INT or s - PRE < 0 or s + POST > len(sig):
            continue
        b = sig[s-PRE:s+POST]
        beats.append((b - b.mean()) / (b.std() + 1e-8))
        y.append(CLASS_TO_INT[cls]); rr.append(rr_all[k])
    beats = np.array(beats, dtype=np.float32)
    return residual_channel(beats), np.array(rr, dtype=np.float32), np.array(y)


def build_dataset():
    """All non-paced records -> X_2ch (n,2,210), RR (n,9), y (n), groups (n)."""
    parts = [(rid, *load_record(rid)) for rid in list_records() if rid not in PACED]
    X_2ch  = np.concatenate([p[1] for p in parts])
    RR     = np.concatenate([p[2] for p in parts])
    y      = np.concatenate([p[3] for p in parts])
    groups = np.concatenate([[p[0]] * len(p[3]) for p in parts])
    return X_2ch, RR, y, groups