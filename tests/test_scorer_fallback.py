"""The graph scorer says so when it runs without its trained model, and the fallback reports its own name."""
import logging
from pathlib import Path

from e7 import scorer as scorer_mod
from e7.scorer import FALLBACK_PROMOTE, FALLBACK_SESSION_WARN, FALLBACK_VERSION, GraphScorer


def test_a_missing_artifact_warns_and_reports_the_fallback(tmp_path: Path, caplog):
    with caplog.at_level(logging.WARNING, logger=scorer_mod.log.name):
        sc = GraphScorer(model_path=tmp_path / "absent.joblib")
    assert not sc.is_trained_model
    assert sc.model_version == FALLBACK_VERSION
    assert (sc.session_warn_threshold, sc.promote_threshold) == (FALLBACK_SESSION_WARN, FALLBACK_PROMOTE)
    assert any("missing" in r.getMessage() and FALLBACK_VERSION in r.getMessage() for r in caplog.records)


def test_an_unreadable_artifact_warns_and_reports_the_fallback(tmp_path: Path, caplog):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a model")
    with caplog.at_level(logging.WARNING, logger=scorer_mod.log.name):
        sc = GraphScorer(model_path=bad)
    assert not sc.is_trained_model
    assert sc.model_version == FALLBACK_VERSION
    assert any("Failed to load" in r.getMessage() for r in caplog.records)


def test_a_failing_prediction_switches_to_the_fallback_with_a_warning(caplog):
    sc = GraphScorer()
    assert sc.is_trained_model and sc.model_version != FALLBACK_VERSION

    class Broken:
        def predict_proba(self, X):
            raise RuntimeError("boom")

    sc.model = Broken()
    with caplog.at_level(logging.WARNING, logger=scorer_mod.log.name):
        out = sc.score_batch([{"ppr_phone": 0.9, "red_1hop_count": 1.0}], with_contributions=False)
    assert 0.0 <= out[0].risk_score <= 1.0
    assert not sc.is_trained_model
    assert sc.model_version == FALLBACK_VERSION
    assert (sc.session_warn_threshold, sc.promote_threshold) == (FALLBACK_SESSION_WARN, FALLBACK_PROMOTE)
    assert any("predict failed" in r.getMessage() for r in caplog.records)
