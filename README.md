# Credit Default Decision Support

running : .\.venv\Scripts\Activate.ps1 
         streamlit run app/app.py

A decision-support tool that estimates the risk that a loan applicant will have **payment difficulties** and explains the
main factors behind the estimate. Built on the Kaggle *Home Credit Default Risk* data (application table only).
**It supports a human reviewer; it never approves or rejects a loan by itself.**

## Results (held-out test set, 61,503 applicants, 8.1% positives)
| Metric | Value |
|---|---|
| ROC-AUC | 0.770 |
| PR-AUC (no-skill = 0.081) | 0.260 |
| Recall / precision at the recommended threshold (0.153) | 44% / 25% |
| Calibration error (ECE), calibrated vs raw score | 0.002 vs 0.308 |

Numbers come from `reports/04_metrics_summary.json` - refresh this table if you retrain.

## Project layout
```
app/app.py            Streamlit UI (single applicant, batch CSV, model card)
src/scoring.py        loading, validation, scoring, SHAP reasons used by the app
src/features.py       add_features (Task 2)        src/pipeline.py   preprocessing pipeline (Task 3)
src/eval_utils.py     metrics, thresholds (Task 4) src/explain.py    SHAP helpers (Task 4)
models/               credit_pipeline.joblib, calibrator.joblib, shap_explainer.joblib, feature_schema.json, threshold.json
notebooks/            01_cleaning, 02_eda, 03_models, 04_eval_xai
reports/              tables, figures, 04_metrics_summary.json
tests/                smoke tests
```

## Run locally
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app/app.py
```
Run the checks: `python -m pytest tests -q`

## How scoring works
`application -> add_features -> imputation/scaling/one-hot -> LightGBM raw score -> isotonic calibrator -> estimated probability -> flag if >= threshold`

* The **threshold** (sidebar) comes from an *assumed* 5:1 cost between a missed defaulter and a false alarm. Replace it with
  real costs from the lender if available (`COST_FN`, `COST_FP` in `04_eval_xai.ipynb`) and re-run notebook 04.
* The raw boosted score is inflated by `class_weight="balanced"`, so the app only shows the **calibrated** probability.
* Explanations are SHAP values of the raw score, with one-hot columns summed back to their original column.

## Deploy on Streamlit Community Cloud
1. On the machine that trained the model run `python scripts/pin_versions.py > requirements.txt` and commit the result
   (the model files are pickles: library versions must match).
2. Push the repo to GitHub. Commit `app/`, `src/` (including `utils.py` and `__init__.py`), `models/`, `reports/`, `requirements.txt`.
   Do **not** commit `data/` (large, licensed); `.gitignore` already excludes it.
3. In Streamlit Cloud choose the repo, branch `main`, main file `app/app.py`, and the **same Python version** you trained with.
4. Open the URL, press *Assess applicant* once to check it works, then paste the link in the report.

## Limitations (also shown in the app)
Selection bias (only approved applicants), "payment difficulties" is not a final write-off, the model currently uses gender and
age (sensitive), explanations are not causal, one lender and period, assumed costs. See the *About the model* tab and `reports/`.

## Data
Kaggle competition *Home Credit Default Risk*: https://www.kaggle.com/c/home-credit-default-risk/data - used under the competition terms.
