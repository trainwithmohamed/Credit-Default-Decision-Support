"""Smoke tests for the Streamlit app. Run from the project root:   python -m pytest tests -q"""
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

pytestmark = pytest.mark.skipif(not (ROOT / "models" / "credit_pipeline.joblib").exists(), reason="model files not found")


def _record(**kw):
    rec = dict(NAME_CONTRACT_TYPE="Cash loans", AMT_CREDIT=500000.0, AMT_ANNUITY=25000.0, AMT_INCOME_TOTAL=150000.0,
               DAYS_BIRTH=-14600, DAYS_EMPLOYED=-1800.0, DAYS_EMPLOYED_ANOM=0, EXT_SOURCE_2=0.57, EXT_SOURCE_3=0.54)
    rec.update(kw)
    return rec


@pytest.fixture(scope="module")
def art():
    from src import scoring as sc
    return sc.load_artifacts()


def test_probability_is_valid_and_monotonic_in_external_scores(art):
    from src import scoring as sc
    lo = sc.frame_from_record(_record(EXT_SOURCE_2=0.15, EXT_SOURCE_3=0.15), art.schema)
    hi = sc.frame_from_record(_record(EXT_SOURCE_2=0.85, EXT_SOURCE_3=0.85), art.schema)
    p_lo = sc.score_frame(art, lo)[1][0]
    p_hi = sc.score_frame(art, hi)[1][0]
    assert 0 <= p_hi <= 1 and 0 <= p_lo <= 1
    assert p_lo > p_hi, "worse external scores must give a higher risk"


def test_input_frame_matches_schema(art):
    from src import scoring as sc
    X = sc.frame_from_record(_record(), art.schema)
    assert list(X.columns) == art.raw_columns and len(X) == 1


def test_validation_rejects_bad_input(art):
    from src import scoring as sc
    for bad in (dict(AMT_INCOME_TOTAL=-1), dict(AMT_ANNUITY=9e9), dict(DAYS_BIRTH=-100), dict(EXT_SOURCE_2=1.5)):
        errors, _ = sc.validate_frame(sc.frame_from_record(_record(**bad), art.schema), art.schema)
        assert errors[0], f"expected an error for {bad}"


def test_explanations_cover_the_main_factors(art):
    from src import scoring as sc
    X = sc.frame_from_record(_record(), art.schema)
    _, raw_view, sv, _ = sc.explain_frame(art, X)
    reasons = sc.reasons_for_row(art, sv[0], raw_view.iloc[0], k=5)
    assert len(reasons) == 5 and all("label" in r and "shap" in r for r in reasons)


def test_app_runs_and_scores():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    [b for b in at.button if b.label == "Assess applicant"][0].click()
    at.run()
    assert not at.exception and not at.error
    assert any(m.label == "Risk band" for m in at.metric)
