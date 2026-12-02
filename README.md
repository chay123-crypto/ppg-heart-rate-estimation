# Heart-Rate Estimation from Wrist PPG under Motion (PPG-DaLiA)

Estimating heart rate from a wrist-worn PPG sensor is easy at rest and hard in motion: arm movement corrupts the signal, and a plain spectral peak often locks onto the movement frequency instead of the heartbeat. This project builds a motion-aware pipeline on the PPG-DaLiA dataset and evaluates it on **people the model has never seen**.

**Headline result:** mean absolute error drops from **12.55 bpm** (FFT baseline) to **6.64 bpm** (MLP), a **47% reduction**, under leave-one-subject-out evaluation across 15 subjects. The model beats the baseline on 13 of 15 subjects.

<!-- Add your figure here: true vs estimated heart rate for one subject -->
<!-- ![True vs estimated heart rate](figures/hr_true_vs_estimated.png) -->

---

## Results

Leave-one-subject-out (train on 14 subjects, test on the 15th, repeated for all 15). MAE is computed per subject and then averaged.

| Model | Mean MAE (bpm) | Mean MAE without S5 | Median MAE (bpm) | Subjects beating FFT | Improvement vs FFT |
|---|---|---|---|---|---|
| FFT + median filter (baseline) | 12.55 | 11.06 | 9.66 | n/a | n/a |
| LightGBM (residual over FFT) | 8.02 | 7.04 | 5.91 | 12 / 15 | 36% |
| LightGBM + temporal context | 7.10 | 6.34 | 5.83 | 13 / 15 | 43% |
| **MLP + temporal context** | **6.64** | **5.89** | 5.95 | 13 / 15 | **47%** |

### Error by activity (bpm)

| Activity | Windows | FFT + median | MLP | Change |
|---|---|---|---|---|
| Stairs | 3,242 | 32.05 | 17.02 | -15.03 |
| Walking | 4,696 | 22.99 | 9.71 | -13.28 |
| Cycling | 3,478 | 22.14 | 11.81 | -10.33 |
| Table soccer | 2,316 | 21.56 | 13.13 | -8.44 |
| Transient | 17,495 | 16.04 | 8.16 | -7.88 |
| Lunch | 13,550 | 7.10 | 3.63 | -3.46 |
| Driving | 6,846 | 6.88 | 4.08 | -2.80 |
| Working | 8,501 | 4.15 | 2.66 | -1.49 |
| Sitting | 4,573 | 2.02 | 2.64 | **+0.62 (worse)** |

The largest gains come from motion-heavy activities, where PPG is hardest. At rest the plain FFT is already accurate and the model adds a little noise.

<!-- Add your figure here: per-subject MAE bar chart -->
<!-- ![Per-subject MAE](figures/per_subject_mae.png) -->

---

## Data

**PPG-DaLiA** (Reiss et al., 2019): 15 subjects performing everyday activities (sitting, stairs, table soccer, cycling, driving, lunch, walking, working).

- Wrist device (Empatica E4): BVP/PPG at 64 Hz, 3-axis accelerometer at 32 Hz
- Ground truth: heart rate derived from a chest ECG, one value per 8-second window with a 2-second shift
- Total: 64,697 windows across 15 subjects

Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/495/ppg-dalia) (CC BY 4.0). Paper: [Deep PPG, Sensors 2019](https://www.mdpi.com/1424-8220/19/14/3079).

---

## Method

```
BVP (64 Hz) ─┐
             ├─ band-pass 0.7-3.5 Hz ─ 8 s windows (2 s shift) ─┬─ spectra (57 bins) ─┐
ACC (32 Hz) ─┘                                                    └─ std, spectral peaks ┤
                                                                                       ▼
                 FFT peak + median filter (baseline estimate)  ──►  features (122)
                                                                       + temporal context (9) = 131
                                                                                       ▼
                                          model predicts correction = true HR - baseline estimate
                                                                                       ▼
                                                          baseline + correction, median-smoothed
```

1. **Filtering.** A 4th-order Butterworth band-pass keeps 0.7 to 3.5 Hz (42 to 210 bpm), applied to BVP and each accelerometer axis.
2. **Windowing.** 8-second windows (512 BVP samples, 256 ACC samples) every 2 seconds, aligned with the ECG labels.
3. **Baseline.** Hann window, 8x zero-padded FFT, strongest peak in the heart-rate band, then a median filter over 9 windows.
4. **Accelerometer suppression.** If the BVP peak is within 0.15 Hz of the accelerometer's dominant frequency, that region is zeroed and the next peak is used. On subject S1 this reduced MAE from 7.50 to 7.18 bpm, which motivated learning the correction instead of hand-writing rules.
5. **Features.** BVP and accelerometer-magnitude spectra resampled to 57 bins and normalised, their standard deviations, the top 3 BVP and top 2 accelerometer peaks, and the smoothed baseline estimate (122 features). Temporal context adds the baseline at 8 neighbouring windows plus a 31-window running median (131 features).
6. **Models.** LightGBM and an MLP (131 → 128 → 64 → 1, ReLU, dropout 0.2) predict the **residual** relative to the baseline estimate. The MLP uses L1 loss (matching the MAE metric), AdamW (lr 1e-3, weight decay 1e-3), batch size 256, 30 epochs, with inputs standardised on training subjects only.

### Design decisions

- **Split by subject, never by window.** Neighbouring windows overlap by 6 seconds, so a random split leaks information and inflates scores. Leave-one-subject-out measures performance on unseen people.
- **Predict a correction, not heart rate.** Starting from the spectral estimate makes the learning problem easier and keeps predictions physically plausible.
- **Report per subject and per activity.** An average hides that errors are concentrated in a few subjects and in motion-heavy activities.

---

## Limitations

- **Offline only.** `filtfilt` and the future-window context features need data a live device would not have. A deployable version needs a causal filter and past-only context.
- **Subject S5 is an outlier** (MAE 17.24 even for the best model). Results without S5 are reported separately.
- **Sitting gets slightly worse** with the model (2.02 to 2.64 bpm). A simple rule could fall back to the FFT estimate when motion is low.
- **Hyperparameters were adjusted between runs using the same leave-one-subject-out folds**, with no nested validation, and results come from a single random seed.
- **Only MAE is reported.** No confidence estimate or error distribution.

## Next steps

- Causal (real-time) variant with past-only features, plus model size and per-window inference time
- Multiple random seeds and nested validation
- Fall back to the spectral estimate at rest
- A 1D-CNN on raw windows for comparison

---

## Reproduce

```bash
pip install numpy scipy pandas matplotlib scikit-learn lightgbm torch
```

1. Download PPG-DaLiA from the link above and set `ROOT` in the notebook to the `PPG_FieldStudy` folder.
2. Run the notebook top to bottom. The final cell writes `summary.csv`, `per_subject.csv` and `per_activity.csv`.

The notebook was developed on Kaggle (CPU is enough). The MLP uses `torch.manual_seed(0)`.

---

## Repository contents

```
.
├── ppg-dalia-signal-processing.ipynb   # full pipeline, from raw signals to results
├── summary.csv                         # overall results by model
├── per_subject.csv                     # MAE for each held-out subject
├── per_activity.csv                    # MAE by activity
└── README.md
```

## Citation

Reiss, A., Indlekofer, I., Schmidt, P., & Van Laerhoven, K. (2019). *Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural Networks.* Sensors, 19(14), 3079. Dataset: UCI Machine Learning Repository, DOI 10.24432/C53890.
