# Patient risk scoring

Compare logistic regression and random forest on `heart.csv`. The pipeline selects a model on the validation split and groups its predictions into three risk bands for this example dataset.

This is a **portfolio-grade ML system layout** (config, modules, metrics, artifacts). It is **not** clinical-grade software and must not be used for real patient decisions.

## System design

```text
configs/default.yaml
       |
       v
  load + schema validate (pipeline/data_io.py)
       |
       v
  stratified train / val / test (pipeline/split.py)
       |
       v
  StandardScaler fit on TRAIN ONLY; transform all splits (pipeline/preprocess.py)
       |
       v
  train LR + RF on train; pick by val ROC-AUC; refit winner on train+val (models/train.py)
       |
       v
  freeze cost-sensitive threshold on out-of-fold train+val scores
       |
       v
  test metrics at the frozen threshold, calibration, confidence (evaluation/metrics.py)
       |
       v
  probability -> risk_segment + recommended_action (decision_engine/risk_tiers.py)
       |
       v
outputs: predictions.csv, metrics.json, feature_importance.json, model_bundle.joblib
```

Run everything:

```bash
python run.py
```

## Decision logic

| Risk segment   | Condition (probability of heart disease)  | Recommended action   |
|----------------|-------------------------------------------|------------------------|
| `low_risk`     | below `decision.low_risk_max_probability` | `no_action`            |
| `medium_risk`  | between low and medium thresholds         | `monitor`              |
| `high_risk`    | at or above `decision.medium_risk_max_probability` | `immediate_attention` |

Thresholds are **configuration only** (see `configs/default.yaml`), not learned from data. Tuning them for a real domain would require stakeholder input and proper evaluation.

## Decision quality

**Why false negatives often matter more than false positives (in screening-style framing).**  
A **false negative** misses someone who truly has the condition: downstream harm can dominate when the event is serious and follow-up is valuable. A **false positive** triggers extra work and anxiety but is often reversible. This is not universal (over-treatment has real cost); here the system encodes an **asymmetric cost model** so evaluation matches that stance: `evaluation.cost_false_negative` is typically set **higher** than `evaluation.cost_false_positive` in `configs/default.yaml`.

**How the classification threshold affects decisions.**  
Operational **segments** (`low_risk` / `medium_risk` / `high_risk`) still come from fixed probability cutoffs in `decision.*`. Separately, for **metrics and threshold comparison**, the code scans `y_pred = (proba >= t)` over a grid and picks `t*` either to **minimize total cost** (`FN * c_FN + FP * c_FP`) or to **minimize false negatives** (then FP, then tie-break toward 0.5). The scan uses **out-of-fold predictions on the train and validation rows** and is frozen before the test set is scored, so test labels cannot influence `t*`. Top-level **`model_performance`**, **`clinical_risk_metrics`**, and **`clinical_cost_metrics`** in `metrics.json` use **`t*`** so the reported headline metrics align with that objective. **`threshold_comparison`** keeps the same blocks at **default `t = 0.5`** vs **`t*`** so you can see what changes when you prioritize cost or recall.

**Decision-quality summary (segment view).**  
`decision_quality_summary` links the **high_risk** bucket to labels: recall of true positives placed in `high_risk`, counts of true positives **not** escalated to `high_risk`, and false positives inside `high_risk`.

## Evaluation

`outputs/metrics.json` includes:

- **Model performance:** accuracy, precision/recall/F1 (macro and positive class), ROC-AUC on the **held-out test** set — computed at the **frozen classification threshold** `primary_classification_threshold`.
- **`clinical_risk_metrics`:** recall for the positive class, **false negative rate**, confusion counts, FPR.
- **`clinical_cost_metrics`:** `cost_false_negative`, `cost_false_positive`, **`total_cost`**, **`cost_per_patient`** (linear cost on FN/FP only).
- **`threshold_optimization`:** `optimal_threshold`, objective name, and scan grid metadata.
- **`threshold_comparison`:** **`default`** vs **`optimized`**, each with `threshold`, `model_performance`, `clinical_risk_metrics`, and `clinical_cost_metrics`.
- **`risk_distribution`:** percent and count by segment, mean probability per segment.
- **`confidence_analysis`:** fractions with **high** confidence (`p > 0.8` or `p < 0.2`) vs **low** (middle band).
- **`calibration_check`:** per probability bin, mean predicted probability vs mean observed positive rate (reliability-style sanity check, not full calibration training).
- **`decision_distribution`:** counts of patients per `risk_segment` on the test split.
- **`decision_quality_summary`:** recall into `high_risk` for true positives, FN missing `high_risk`, FP inside `high_risk`.
- **`validation_model_selection`:** validation ROC-AUC for both models before selection.

**Bundled-data result (60 test rows, seed 42).** Random forest, ROC-AUC 0.910. The frozen threshold is 0.32: 3 missed patients, 9 false positives, cost 24. The default 0.5 misses 7 and costs 39 on the same rows. With this few rows, differences of this size are still uncertain.

**Label direction:** `heart.csv` is the 303-row Kaggle copy of the Cleveland data. Its `target` is reversed: 1 marks patients without significant narrowing. In the file, `target = 1` rows have fewer blocked vessels (`ca` 0.36 against 1.17), less exercise angina and a higher peak heart rate. `pipeline/data_io.py` converts the label on load, so 1 means heart disease everywhere after that. Earlier versions skipped this step and marked healthier patients as `high_risk`. For a file that already uses 1 for disease, set `data.healthy_label: 0`.

**Duplicates:** the file has one pair of identical records (rows 163 and 164, zero-based) and no patient identifiers, so the pair may or may not be one patient. Both rows are kept, and identical records are never placed in different splits or folds.

**Explainability:** `outputs/feature_importance.json` holds **Random Forest Gini importances** when that model wins, or **absolute logistic coefficients** when logistic regression wins.

## Limitations

- **Small, static CSV** (~303 rows); estimates are high-variance and not representative of real clinical populations.
- **No deployment, auth, audit trail, or human-in-the-loop** workflow; no integration with EHR or operations.
- **Thresholds and actions are illustrative**; real programs need governance, calibration, monitoring, and legal/clinical review.
- **Classical ML only**; no causal claims; labels and features are highly simplified.

## Repository layout

| Path | Role |
|------|------|
| `configs/default.yaml` | Seeds, paths, model hyperparameters, decision thresholds, output paths |
| `pipeline/` | I/O + schema, preprocessing (fit on train only), stratified splits |
| `models/train.py` | Train/select/refit; save bundle |
| `decision_engine/` | Probability → risk score, segments, actions |
| `evaluation/` | Metrics report + simple explainability export |
| `run.py` | Single entrypoint |
| `tests/` | Schema, decisions, split disjointness, threshold isolation |
| `notebooks/` | Legacy exploratory notebook (historical only) |
| `outputs/` | Generated artifacts (gitignored by default) |

## Legacy notebook

The original Colab-style workbook lives under `notebooks/` and is **not** part of the execution path for `run.py`.
