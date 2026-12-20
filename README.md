# ECG arrhythmia classification (MIT-BIH, inter-patient evaluation)

Classifies heartbeats into four AAMI classes (**N** normal, **S** supraventricular, **V** ventricular, **F** fusion) with a small 1D CNN that combines beat shape, heart-rhythm timing features and a patient-relative "residual" channel. Evaluated with a strict inter-patient protocol: the test patients are never seen during training or model selection.

> Research project, not a medical device. Do not use for diagnosis.

## Results

**Held-out test set (DS2, 22 unseen patients, 49,689 beats):**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| N | 0.960 | 0.976 | 0.968 | 44,244 |
| S | 0.298 | 0.175 | 0.220 | 1,837 |
| V | 0.901 | 0.970 | 0.934 | 3,220 |
| F | 0.157 | 0.067 | 0.094 | 388 |

Accuracy 0.939, macro F1 0.554. Confusion matrix: `results/ds2_confusion_matrix.png`.

**Patient-wise 5-fold CV on DS1 (out-of-fold, 50,998 beats):** macro F1 0.554 (N 0.964, S 0.185, V 0.855, F 0.212).

**Honest reading:** N and V generalize well to new patients. S and F do not (see Limitations). Accuracy is misleading here because N is about 90% of the data, so judge the model by per-class recall and F1.

### Development history (exploratory)

These were single-seed runs of an earlier exploratory notebook on the DS1 CV, kept to show what each change contributed. They are not from the final code, so the last row differs slightly from the figure above.

| Step | Macro F1 (DS1 CV) | What changed |
|---|---|---|
| Beat-only CNN | 0.34 | baseline |
| + 5 RR timing features | 0.42 | S precision roughly tripled |
| + BatchNorm + augmentation | 0.42 | N recall 0.69 to 0.86 |
| 9 RR features | 0.44 | S F1 0.18 to 0.28 |
| + patient-relative residual channel | 0.53 | V precision 0.40 to 0.82 |

## Dataset

[MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) (48 records, 360 Hz). Download it and place it at:

```
data/mit-bih-arrhythmia-database-1.0.0/
```

Four paced records (102, 104, 107, 217) are excluded, leaving 44 records and 100,687 beats (N 90,096, S 2,781, V 7,008, F 802). Q beats are not classified, but are used when computing timing.

## Protocol

- **Inter-patient split** (de Chazal et al.): DS1 (22 patients) for development, DS2 (22 patients) for the final test.
- **Model selection on DS1 only**, with patient-wise `StratifiedGroupKFold` (no patient in both train and validation). Every design decision was made on these folds.
- **No model or hyperparameter decision used DS2.** The final models were evaluated on it after the setup was frozen. The RR scaler and class weights are fit on DS1 only.

## Method

1. Band-pass filter (0.5-40 Hz) on the whole MLII recording, then cut 210-sample windows (100 before, 110 after the R-peak) and z-score each beat.
2. **9 timing features** per beat (gaps before and after, short and long local averages, ratios). Computed on all beats, including Q.
3. **Residual channel:** the beat minus the median of that patient's previous 30 beats, so a patient's own normal morphology looks like baseline.
4. CNN (3 conv blocks with BatchNorm) on the 2-channel beat, concatenated with the standardized timing features, then a small classifier.
5. Soft class weights (square root of balanced), training-time augmentation (shift, scale, polarity flip, noise), 10 epochs, Adam.
6. Final model: average of 3 seeds trained on all of DS1.

## Project structure

```
src/ecg/   data.py  model.py  train.py  evaluate.py  predict.py  api.py
app.py     Streamlit demo
models/    trained weights (3 seeds) and the RR scaler
results/   DS2 report, confusion matrix, per-patient S/F recall, probabilities
notebooks/ exploration and the archived experiment history
```

## Run it

```bash
python -m pip install -r requirements.txt
```

The code lives in `src/`, so set `PYTHONPATH` in each terminal:

```powershell
# PowerShell
$env:PYTHONPATH="src"
```
```bash
# bash
export PYTHONPATH=src
```

```bash
python -m ecg.train              # CV on DS1, then trains and saves 3 seeds (--skip-cv to skip CV)
python -m ecg.evaluate           # evaluates on DS2, writes results/
mlflow ui --backend-store-uri sqlite:///mlflow.db     # experiment tracking
uvicorn ecg.api:app --reload     # API docs at http://127.0.0.1:8000/docs
streamlit run app.py             # demo: pick a record, see predicted beats
```

**Experiment tracking:** MLflow (SQLite backend). Full training runs log DS1 CV metrics. DS2 metrics are logged only in the run tagged `stage=final`, so runs are never compared on the test set.


**API:** `POST /predict` takes `{"signal": [...], "r_peaks": [...], "fs": 360, "symbols": null}` (raw MLII at 360 Hz, ascending R-peak positions, at least 40 beats). `POST /predict/record/{rid}` classifies a MIT-BIH record from the local data folder. `GET /health` and `GET /records` are also available.

## Limitations

- **S is dominated by one patient.** Record 232 holds 1,382 of the 1,837 S beats in DS2 (75%), and its S recall is only 0.017. Most other records with a meaningful number of S beats do much better (100: 1.00, 222: 0.84, 202: 0.82, 200: 0.77), but a few fail (210: 0.00, 213: 0.04, 234: 0.12). The overall S recall of 0.175 therefore mostly reflects record 232 (per-patient values in `results/ds2_per_patient_recall.csv`). A plausible cause is that S is the majority beat in that record, which corrupts the patient-relative reference. This is a hypothesis I did not test.
- **F is not reliably learned.** Nearly all F beats come from one patient in each split (208 in DS1, 213 in DS2). In DS2, patient 213 holds 362 of the 388 F beats, with recall 0.066, and no other record has more than 11 F beats. CV and test F1 (0.212 vs 0.094) are both noisy.
- **Patient 207** (inverted morphology, mixed bundle branch blocks) was the hardest record in the exploratory CV (N recall 0.07 before the residual channel, 0.43 after).
- **Offline only.** The timing features use the next beat and the residual channel uses previous beats, so a full recording is needed.
- **Uses annotated R-peaks.** The model has not been evaluated on peaks from an automatic detector, which would be slightly misaligned.
- **First 5 beats of each record** use the first 30 beats as reference, which includes future beats, so the residual channel is not strictly causal there.
- Single dataset, single lead (MLII) at 360 Hz, one train/test split. Not clinically validated.

## Data

The dataset is distributed by PhysioNet under its own terms and is not included in this repository.