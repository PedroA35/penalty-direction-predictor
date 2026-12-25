# Automated Benchmark Results

Last updated: `2026-12-25 22:58 UTC`

## Dataset & Validation Summary

- **Original Annotated Clips:** 70
- **Total Augmented Samples (with Virtual Mirroring):** 140
- **Player Groups (`StratifiedGroupKFold`):** 124
- **Winning Model:** Gradient Boosting (65.7% mean accuracy, +24.3% vs baseline)

## Multi-Model Benchmark

| Model Candidate | Mean Accuracy | Gain vs Baseline | Status |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting** | **65.7%** | **+24.3%** | **Champion Model** |
| Support Vector Machine (RBF) | 64.3% | +22.9% | Evaluated |
| Random Forest (Balanced) | 59.3% | +17.9% | Evaluated |
| Logistic Regression (L2) | 50.0% | +8.6% | Evaluated |
| Majority Baseline | 41.4% | +0.0% | Zero-Rule Baseline |

## Out-of-Fold Confusion Matrix (Gradient Boosting)

Evaluated strictly on unseen players via `StratifiedGroupKFold`:

```text
Actual \ Pred       CENTER      LEFT     RIGHT    Recall
--------------------------------------------------------
CENTER                  16         3         3    72.7%
LEFT                     1        40        18    67.8%
RIGHT                    2        21        36    61.0%
--------------------------------------------------------
Precision           84.2%     62.5%     63.2% 
```

## Per-Class Classification Report

| Target Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **CENTER** | 0.84 | 0.73 | 0.78 | 22 |
| **LEFT** | 0.62 | 0.68 | 0.65 | 59 |
| **RIGHT** | 0.63 | 0.61 | 0.62 | 59 |
| **Overall Accuracy** | | | **0.66** | 140 |
| **Macro Average** | 0.70 | 0.67 | 0.68 | 140 |
| **Weighted Average** | 0.66 | 0.66 | 0.66 | 140 |

## Top Biomechanical Features (Gradient Boosting)

| Rank | Feature | Importance |
| :---: | :--- | :---: |
| 1 | `tilt_pelvis_interaction` | 7.1% |
| 2 | `hip_angular_velocity` | 6.3% |
| 3 | `knee_distance_last` | 5.7% |
| 4 | `r_knee_flex_std_end` | 4.7% |
| 5 | `abs_lateral_trunk_tilt_mean_end` | 4.6% |
