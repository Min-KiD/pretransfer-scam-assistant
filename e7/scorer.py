"""Single GBDT Risk Scorer (`HistGradientBoostingClassifier`) shared by hot-path live chat scoring
and background BFS neighborhood updates.

- Loads one trained artifact (`e7/artifacts/graph_gbdt.joblib`) containing:
  * the fitted `HistGradientBoostingClassifier` with monotonic constraints (`MONOTONIC_CST`),
  * exact `feature_names` order (`FEATURE_NAMES`),
  * calibrated thresholds (`session_warn_threshold`, `promote_threshold`),
  * version metadata (`sklearn_version`, `model_version`, `metrics`).
- Falls back cleanly to a deterministic monotonic linear-logistic formula if the artifact file is not yet built.
- Computes fast group-level attribution (`contributions`: Graph vs Report vs per-signal deltas) for staff explainability.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from e7.multigraph import FEATURE_NAMES, MONOTONIC_CST

log = logging.getLogger("uvicorn.error")

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "graph_gbdt.joblib"

GRAPH_FEATURES = FEATURE_NAMES[:8]
REPORT_FEATURES = FEATURE_NAMES[8:]


@dataclass(frozen=True)
class ScoreOutput:
    risk_score: float
    contributions: dict[str, float]
    model_version: str


def features_to_vector(features: Mapping[str, float], names: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    return np.array([float(features.get(k, 0.0)) for k in names], dtype=np.float64)


FALLBACK_VERSION = "fallback-monotonic-v1"
FALLBACK_SESSION_WARN = 0.45  # the fallback formula's own thresholds; the trained model's come from its artifact
FALLBACK_PROMOTE = 0.50


class GraphScorer:
    """Wrapper around the single `HistGradientBoostingClassifier` model (with deterministic fallback)."""

    def __init__(self, model_path: Path | None = DEFAULT_MODEL_PATH):
        self.model_path = model_path
        self.model: Any = None
        self.feature_names: tuple[str, ...] = FEATURE_NAMES
        self.session_warn_threshold: float = FALLBACK_SESSION_WARN
        self.promote_threshold: float = FALLBACK_PROMOTE
        self.model_version: str = FALLBACK_VERSION
        self.metrics: dict[str, Any] = {}
        self._zero_row = np.zeros((1, len(FEATURE_NAMES)), dtype=np.float64)
        self._base_prob: float = 0.0
        self.reload()

    def reload(self) -> bool:
        """Load the trained GBDT joblib artifact if present and valid."""
        self._use_fallback()
        if self.model_path is None or not Path(self.model_path).exists():
            log.warning("graph model artifact %s is missing; using the fallback formula %s (session warning at %.2f, "
                        "promotion at %.2f)", self.model_path, FALLBACK_VERSION, FALLBACK_SESSION_WARN, FALLBACK_PROMOTE)
            return False
        try:
            import joblib
            import sklearn

            payload = joblib.load(self.model_path)
            saved_names = tuple(payload.get("feature_names") or ())
            if saved_names != FEATURE_NAMES:
                log.warning("graph_gbdt feature mismatch (%s != %s); using the fallback formula %s",
                            saved_names, FEATURE_NAMES, FALLBACK_VERSION)
                return False
            self.model = payload["model"]
            self.session_warn_threshold = float(payload.get("session_warn_threshold", 0.45))
            self.promote_threshold = float(payload.get("promote_threshold", 0.50))
            self.model_version = str(payload.get("model_version", f"hgb-sklearn-{sklearn.__version__}"))
            self.metrics = dict(payload.get("metrics") or {})
            self._zero_row = np.zeros((1, len(self.feature_names)), dtype=np.float64)
            self._base_prob = float(self.model.predict_proba(self._zero_row)[0, 1])
            return True
        except Exception as exc:
            log.warning("Failed to load %s (%s); using the fallback formula %s", self.model_path, exc, FALLBACK_VERSION)
            self._use_fallback()
            return False

    def _use_fallback(self) -> None:
        """The fallback's own name and thresholds, never the trained model's."""
        self.model = None
        self.feature_names = FEATURE_NAMES
        self.model_version = FALLBACK_VERSION
        self.session_warn_threshold = FALLBACK_SESSION_WARN
        self.promote_threshold = FALLBACK_PROMOTE
        self.metrics = {}
        self._zero_row = np.zeros((1, len(FEATURE_NAMES)), dtype=np.float64)
        self._base_prob = self._fallback_prob(self._zero_row[0])

    @property
    def is_trained_model(self) -> bool:
        return self.model is not None

    @staticmethod
    def _fallback_prob(x: np.ndarray) -> float:
        """Deterministic monotonic fallback when no artifact exists yet."""
        # Indices match FEATURE_NAMES order
        graph_logit = (
            3.2 * x[0]  # ppr_phone
            + 2.6 * x[1]  # ppr_domain
            + 3.8 * x[2]  # ppr_backup
            + 2.4 * x[3]  # ppr_transfer_out
            + 2.0 * x[4]  # ppr_co_collector
            + 0.7 * min(3.0, x[5])  # red_1hop_count
            + 0.25 * min(3.0, x[6])  # red_2hop_count
            + 0.35 * min(4.0, x[7])  # distinct_clue_types_to_red
        )
        rep_logit = (
            0.55 * min(4.0, x[9])  # rep_scam_count
            + 1.4 * x[10]  # rep_scam_ratio
            + 0.5 * x[11]  # rep_stop_ratio
        )
        z = -2.8 + graph_logit + rep_logit
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))

    def _predict_probs(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)
        if self.model is not None:
            try:
                return np.asarray(self.model.predict_proba(X)[:, 1], dtype=np.float64)
            except Exception as exc:
                log.warning("graph model predict failed (%s); using the fallback formula %s from now on",
                            exc, FALLBACK_VERSION)
                self._use_fallback()
        return np.array([self._fallback_prob(row) for row in X], dtype=np.float64)

    def _contributions_for(self, x: np.ndarray, full_prob: float) -> dict[str, float]:
        """Fast leave-group-out attribution for staff explainability (graph channels vs reports)."""
        if full_prob <= 0.01:
            return {}
        # Build 6 perturbation probes in one micro-batch:
        # 0: graph_only (zero report cols), 1: report_only (zero graph cols),
        # 2: drop phone, 3: drop domain, 4: drop backup, 5: drop transfer (out+co)
        probes = np.tile(x, (6, 1))
        probes[0, 8:] = 0.0  # graph only
        probes[1, :8] = 0.0  # report only
        probes[2, 0] = 0.0   # drop ppr_phone
        probes[3, 1] = 0.0   # drop ppr_domain
        probes[4, 2] = 0.0   # drop ppr_backup
        probes[5, 3:5] = 0.0  # drop transfer_out & co_collector
        p = self._predict_probs(probes)

        contrib: dict[str, float] = {
            "do_thi_tong": round(max(0.0, float(p[0] - self._base_prob)), 4),
            "bao_cao_chat": round(max(0.0, float(p[1] - self._base_prob)), 4),
        }
        deltas = {
            "sdt": float(full_prob - p[2]),
            "link": float(full_prob - p[3]),
            "tk_phu": float(full_prob - p[4]),
            "dong_tien": float(full_prob - p[5]),
        }
        for k, v in deltas.items():
            if v > 0.005:
                contrib[k] = round(v, 4)
        return contrib

    def score_one(self, features: Mapping[str, float], *, with_contributions: bool = True) -> ScoreOutput:
        x = features_to_vector(features, self.feature_names)
        prob = float(self._predict_probs(x.reshape(1, -1))[0])
        contrib = self._contributions_for(x, prob) if with_contributions else {}
        return ScoreOutput(risk_score=round(prob, 4), contributions=contrib, model_version=self.model_version)

    def score_batch(
        self,
        rows: list[Mapping[str, float]],
        *,
        with_contributions: bool = True,
    ) -> list[ScoreOutput]:
        if not rows:
            return []
        X = np.vstack([features_to_vector(r, self.feature_names) for r in rows])
        probs = self._predict_probs(X)
        out: list[ScoreOutput] = []
        for x, prob in zip(X, probs):
            p = float(prob)
            contrib = self._contributions_for(x, p) if (with_contributions and p >= 0.15) else {}
            out.append(ScoreOutput(risk_score=round(p, 4), contributions=contrib, model_version=self.model_version))
        return out
