import argparse
import numpy as np, torch, torch.nn as nn, joblib, random
import mlflow
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report
from ecg.data import (build_dataset, DS1, CLASSES, SEED, ROOT, MODELS_DIR, RESULTS_DIR)
from ecg.model import ECGNetRR_2ch, augment
import os


def train_model(X2, rr_scaled, y, seed, epochs=10):
    counts = np.bincount(y, minlength=4)
    w = np.sqrt(len(y) / (4 * np.maximum(counts, 1)))          # soft class weights
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))

    torch.manual_seed(seed)
    model = ECGNetRR_2ch()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(
        TensorDataset(torch.tensor(X2), torch.tensor(rr_scaled, dtype=torch.float32),
                      torch.tensor(y, dtype=torch.long)),
        batch_size=128, shuffle=True)

    for _ in range(epochs):
        model.train()
        for beats, timing, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(augment(beats), timing), labels)
            loss.backward()
            optimizer.step()
    return model.eval()


def predict_proba(model, X2, rr_scaled, bs=4096):
    X2 = torch.tensor(X2)
    rr = torch.tensor(rr_scaled, dtype=torch.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(X2), bs):
            out.append(torch.softmax(model(X2[i:i+bs], rr[i:i+bs]), 1).numpy())
    return np.concatenate(out)


def main(run_cv=True):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    mlflow.set_tracking_uri(os.environ.get(
    "MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"))
    mlflow.set_experiment("ecg-arrhythmia")

    X2, RR, y, groups = build_dataset()
    dev = np.isin(groups, list(DS1))
    X_dev, RR_dev, y_dev, g_dev = X2[dev], RR[dev], y[dev], groups[dev]

    with mlflow.start_run(run_name="train_2ch_9rr"):
        mlflow.log_params({"epochs": 10, "lr": 1e-3, "batch_size": 128,
                           "class_weights": "sqrt-balanced", "n_rr": 9,
                           "residual_channel": True, "augment": True,
                           "cv_folds": 5, "seed": SEED, "cv": run_cv})

        if run_cv:
            folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                         .split(X_dev, y_dev, groups=g_dev))
            oof = np.zeros((len(y_dev), 4), dtype=np.float32)
            for tr, va in folds:
                assert not set(g_dev[tr]) & set(g_dev[va])
                sc = StandardScaler().fit(RR_dev[tr])               # train fold only
                m = train_model(X_dev[tr], sc.transform(RR_dev[tr]), y_dev[tr], SEED)
                oof[va] = predict_proba(m, X_dev[va], sc.transform(RR_dev[va]))
            pred = oof.argmax(1)
            report = classification_report(y_dev, pred, target_names=CLASSES, digits=3)
            print(report)
            rep = classification_report(y_dev, pred, target_names=CLASSES, output_dict=True)
            mlflow.log_metric("cv_macro_f1", rep["macro avg"]["f1-score"])
            for c in CLASSES:
                mlflow.log_metric(f"cv_f1_{c}", rep[c]["f1-score"])
                mlflow.log_metric(f"cv_recall_{c}", rep[c]["recall"])
                mlflow.log_metric(f"cv_precision_{c}", rep[c]["precision"])
            RESULTS_DIR.mkdir(exist_ok=True)
            (RESULTS_DIR / "ds1_cv_report.txt").write_text(report)
            mlflow.log_artifact(str(RESULTS_DIR / "ds1_cv_report.txt"))

        scaler = StandardScaler().fit(RR_dev)                       # all of DS1 only
        MODELS_DIR.mkdir(exist_ok=True)
        for s in [SEED, SEED + 1, SEED + 2]:
            m = train_model(X_dev, scaler.transform(RR_dev), y_dev, s)
            path = MODELS_DIR / f"ecgnet_rr_2ch_seed{s}.pt"
            torch.save(m.state_dict(), path)
            mlflow.log_artifact(str(path), "models")
            print("saved seed", s)
        joblib.dump(scaler, MODELS_DIR / "rr_scaler.joblib")
        mlflow.log_artifact(str(MODELS_DIR / "rr_scaler.joblib"), "models")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cv", action="store_true")
    main(run_cv=not ap.parse_args().skip_cv)