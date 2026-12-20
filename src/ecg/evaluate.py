import json
import numpy as np, pandas as pd, torch, joblib
import mlflow
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import os
from ecg.data import build_dataset, DS1, CLASSES, SEED, ROOT, MODELS_DIR, RESULTS_DIR
from ecg.model import ECGNetRR_2ch
from ecg.train import predict_proba


def main():
    mlflow.set_tracking_uri(os.environ.get(
    "MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"))
    mlflow.set_experiment("ecg-arrhythmia")

    X2, RR, y, groups = build_dataset()
    te = ~np.isin(groups, list(DS1))
    X_te, RR_te, y_te, g_te = X2[te], RR[te], y[te], groups[te]

    scaler = joblib.load(MODELS_DIR / "rr_scaler.joblib")
    seeds = [SEED, SEED + 1, SEED + 2]
    probs = np.zeros((len(y_te), 4), dtype=np.float32)
    for s in seeds:
        m = ECGNetRR_2ch()
        m.load_state_dict(torch.load(MODELS_DIR / f"ecgnet_rr_2ch_seed{s}.pt", map_location="cpu"))
        m.eval()
        probs += predict_proba(m, X_te, scaler.transform(RR_te)) / len(seeds)
    pred = probs.argmax(1)

    with mlflow.start_run(run_name="final_ds2_eval", tags={"stage": "final"}):
        RESULTS_DIR.mkdir(exist_ok=True)
        report_txt = classification_report(y_te, pred, target_names=CLASSES, digits=3)
        rep = classification_report(y_te, pred, target_names=CLASSES, output_dict=True)
        print(report_txt)
        (RESULTS_DIR / "ds2_report.txt").write_text(report_txt)
        json.dump(rep, open(RESULTS_DIR / "ds2_report.json", "w"), indent=2)

        mlflow.log_param("seeds", seeds)
        mlflow.log_metric("ds2_macro_f1", rep["macro avg"]["f1-score"])
        mlflow.log_metric("ds2_accuracy", rep["accuracy"])
        for c in CLASSES:
            mlflow.log_metric(f"ds2_f1_{c}", rep[c]["f1-score"])
            mlflow.log_metric(f"ds2_recall_{c}", rep[c]["recall"])
            mlflow.log_metric(f"ds2_precision_{c}", rep[c]["precision"])

        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=CLASSES,
                                                normalize="true", values_format=".2f", cmap="Blues", ax=ax)
        ax.set_title("DS2 confusion matrix (row-normalized)")
        plt.tight_layout(); plt.savefig(RESULTS_DIR / "ds2_confusion_matrix.png", dpi=200)
        plt.close(fig)

        rows = []
        for cls, name in [(1, "S"), (3, "F")]:
            for p in sorted(set(g_te[y_te == cls])):
                mk = (g_te == p) & (y_te == cls)
                rows.append({"class": name, "patient": p, "n_beats": int(mk.sum()),
                             "recall": round(float((pred[mk] == cls).mean()), 3)})
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "ds2_per_patient_recall.csv", index=False)

        np.save(RESULTS_DIR / "ds2_probs.npy", probs)
        np.save(RESULTS_DIR / "ds2_labels.npy", y_te)
        np.save(RESULTS_DIR / "ds2_groups.npy", g_te)

        mlflow.log_artifacts(str(RESULTS_DIR))


if __name__ == "__main__":
    main()