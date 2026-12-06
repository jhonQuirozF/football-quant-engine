"""Multi-Market Quantitative Predictive Architecture for Football.

Markets covered:
1. Goals (Over/Under 2.5):
   - Two-stage Poisson ensemble (LGBMRegressor with objective='poisson' for Home & Away goals)
   - Meta-classifier (LGBMClassifier / XGBClassifier) calibrated via CalibratedClassifierCV(method='isotonic')
   - Integrates Dynamic Elo, Referee strictness, and Dixon-Coles relative expected goals
2. Total Corners (HC + AC):
   - Poisson regression (LGBMRegressor) for lambda_corners with overdispersion correction
   - Dynamic line probability calculation (P(Corners > line) via scipy.stats)
3. Total Cards (HY + AY + HR + AR):
   - Poisson regression for disciplinary count (lambda_cards) conditioned on referee strictness
   - Dynamic line probability calculation (P(Cards > line))

Hyperparameters regularized against overfitting:
max_depth=4, learning_rate=0.03, min_child_samples=50, colsample_bytree=0.7
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("football_quant.models")

FEATURE_PREFIXES = (
    "home_", "away_", "diff_", "elo_", "ref_",
    "expected_dixon_", "league_rolling_"
)

EXCLUDED_COLS = {
    "MatchId", "Date", "Time", "Div", "Season", "LeagueCode", "LeagueName",
    "HomeTeam", "AwayTeam", "Referee", "FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR",
    "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR",
    "B365H", "B365D", "B365A", "B365>2.5", "B365<2.5",
    "PSH", "PSD", "PSA", "P>2.5", "P<2.5",
    "TotalGoals", "TotalCorners", "TotalCards", "Over25"
}


def extract_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Filter out non-prematch columns to keep strictly leak-free engineered features."""
    feature_cols = [
        col for col in df.columns
        if (col.startswith(FEATURE_PREFIXES) or col in {"elo_diff"})
        and col not in EXCLUDED_COLS
    ]
    return df[feature_cols].copy(), feature_cols


class GoalsOverUnderModel:
    """Ensemble for Goals Over/Under 2.5 with regularized Poisson base regressors and isotonic calibration."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.home_regressor = LGBMRegressor(
            objective="poisson",
            n_estimators=140,
            learning_rate=0.03,
            max_depth=4,
            min_child_samples=50,
            subsample=0.80,
            colsample_bytree=0.70,
            random_state=random_state,
            verbose=-1,
        )
        self.away_regressor = LGBMRegressor(
            objective="poisson",
            n_estimators=140,
            learning_rate=0.03,
            max_depth=4,
            min_child_samples=50,
            subsample=0.80,
            colsample_bytree=0.70,
            random_state=random_state,
            verbose=-1,
        )
        # Regularized meta-classifier
        base_clf = LGBMClassifier(
            n_estimators=160,
            learning_rate=0.03,
            max_depth=4,
            min_child_samples=50,
            subsample=0.80,
            colsample_bytree=0.70,
            random_state=random_state,
            verbose=-1,
        )
        self.calibrated_classifier = CalibratedClassifierCV(
            estimator=base_clf,
            method="isotonic",
            cv=3,
        )
        self.imputer = SimpleImputer(strategy="median")
        self.feature_cols: List[str] = []

    def _compute_poisson_over25(self, lambda_h: np.ndarray, lambda_a: np.ndarray) -> np.ndarray:
        """Analytical probability of total goals > 2.5 under Poisson independence."""
        lambda_total = np.maximum(lambda_h + lambda_a, 1e-4)
        p_under25 = np.exp(-lambda_total) * (1.0 + lambda_total + (lambda_total ** 2) / 2.0)
        return np.clip(1.0 - p_under25, 0.0, 1.0)

    def fit(
        self,
        X: pd.DataFrame,
        y_home_goals: pd.Series | np.ndarray,
        y_away_goals: pd.Series | np.ndarray,
        y_over25: pd.Series | np.ndarray,
    ) -> "GoalsOverUnderModel":
        self.feature_cols = list(X.columns)
        X_imp = self.imputer.fit_transform(X)

        logger.info("Fitting Home Goals Poisson Regressor...")
        self.home_regressor.fit(X_imp, y_home_goals)

        logger.info("Fitting Away Goals Poisson Regressor...")
        self.away_regressor.fit(X_imp, y_away_goals)

        lambda_h = self.home_regressor.predict(X_imp)
        lambda_a = self.away_regressor.predict(X_imp)
        p_poisson_analytic = self._compute_poisson_over25(lambda_h, lambda_a)

        meta_features = np.column_stack([
            X_imp,
            lambda_h,
            lambda_a,
            lambda_h - lambda_a,
            lambda_h + lambda_a,
            p_poisson_analytic,
        ])

        logger.info("Fitting Isotonically Calibrated Classifier for Over 2.5 Goals...")
        self.calibrated_classifier.fit(meta_features, y_over25)
        return self

    def predict_lambdas(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        X_imp = self.imputer.transform(X[self.feature_cols])
        lambda_h = self.home_regressor.predict(X_imp)
        lambda_a = self.away_regressor.predict(X_imp)
        return lambda_h, lambda_a

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Returns array of [P(Under 2.5), P(Over 2.5)]."""
        X_imp = self.imputer.transform(X[self.feature_cols])
        lambda_h = self.home_regressor.predict(X_imp)
        lambda_a = self.away_regressor.predict(X_imp)
        p_analytic = self._compute_poisson_over25(lambda_h, lambda_a)

        meta_features = np.column_stack([
            X_imp,
            lambda_h,
            lambda_a,
            lambda_h - lambda_a,
            lambda_h + lambda_a,
            p_analytic,
        ])
        return self.calibrated_classifier.predict_proba(meta_features)


class PoissonMarketWithDispersion:
    """Poisson regression with overdispersion correction and dynamic line evaluation."""

    def __init__(self, target_name: str, random_state: int = 42) -> None:
        self.target_name = target_name
        self.regressor = LGBMRegressor(
            objective="poisson",
            n_estimators=140,
            learning_rate=0.03,
            max_depth=4,
            min_child_samples=50,
            subsample=0.80,
            colsample_bytree=0.70,
            random_state=random_state,
            verbose=-1,
        )
        self.imputer = SimpleImputer(strategy="median")
        self.dispersion_ratio: float = 1.0
        self.feature_cols: List[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "PoissonMarketWithDispersion":
        self.feature_cols = list(X.columns)
        X_imp = self.imputer.fit_transform(X)

        logger.info("Fitting Poisson Regressor for %s...", self.target_name)
        self.regressor.fit(X_imp, y)

        preds = np.maximum(self.regressor.predict(X_imp), 1e-4)
        residuals = np.array(y) - preds
        pearson_residuals = (residuals ** 2) / preds
        self.dispersion_ratio = float(max(1.0, np.mean(pearson_residuals)))
        logger.info(
            "%s model fitted. Estimated overdispersion ratio: %.3f",
            self.target_name, self.dispersion_ratio
        )
        return self

    def predict_lambda(self, X: pd.DataFrame) -> np.ndarray:
        X_imp = self.imputer.transform(X[self.feature_cols])
        return np.maximum(self.regressor.predict(X_imp), 1e-4)

    def predict_over_prob(
        self, X: pd.DataFrame, lines: Union[float, np.ndarray, pd.Series]
    ) -> np.ndarray:
        """Calculate P(Count > line) dynamically for scalar or vector of lines."""
        lambdas = self.predict_lambda(X)

        if np.isscalar(lines):
            lines_arr = np.full_like(lambdas, fill_value=float(lines))
        else:
            lines_arr = np.array(lines, dtype=float)

        probs = np.zeros_like(lambdas)

        for i, (mu, line_val) in enumerate(zip(lambdas, lines_arr)):
            k = int(np.floor(line_val))
            if self.dispersion_ratio <= 1.05:
                probs[i] = stats.poisson.sf(k, mu)
            else:
                r_param = max(0.5, mu / (self.dispersion_ratio - 1.0))
                p_param = r_param / (r_param + mu)
                probs[i] = stats.nbinom.sf(k, r_param, p_param)

        return np.clip(probs, 0.005, 0.995)


class MultiMarketEngine:
    """Orchestrator for multi-market quantitative models and persistence."""

    def __init__(self, models_dir: Path | str = Path("models")) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.goals_model = GoalsOverUnderModel()
        self.corners_model = PoissonMarketWithDispersion(target_name="TotalCorners")
        self.cards_model = PoissonMarketWithDispersion(target_name="TotalCards")
        self.feature_cols: List[str] = []

    def fit_all(self, df_train: pd.DataFrame) -> "MultiMarketEngine":
        X, self.feature_cols = extract_feature_matrix(df_train)
        logger.info("Total predictive features fed into models: %d", len(self.feature_cols))

        y_hg = pd.to_numeric(df_train["FTHG"], errors="coerce").fillna(0).values
        y_ag = pd.to_numeric(df_train["FTAG"], errors="coerce").fillna(0).values
        y_over25 = ((y_hg + y_ag) > 2.5).astype(int)

        hc = pd.to_numeric(df_train.get("HC", 0), errors="coerce").fillna(0).values
        ac = pd.to_numeric(df_train.get("AC", 0), errors="coerce").fillna(0).values
        y_corners = hc + ac

        hy = pd.to_numeric(df_train.get("HY", 0), errors="coerce").fillna(0).values
        ay = pd.to_numeric(df_train.get("AY", 0), errors="coerce").fillna(0).values
        hr = pd.to_numeric(df_train.get("HR", 0), errors="coerce").fillna(0).values
        ar = pd.to_numeric(df_train.get("AR", 0), errors="coerce").fillna(0).values
        y_cards = hy + ay + hr + ar

        logger.info("--- Training Regularized Multi-Market Engine ---")
        self.goals_model.fit(X, y_hg, y_ag, y_over25)
        self.corners_model.fit(X, y_corners)
        self.cards_model.fit(X, y_cards)

        self.save_models()
        return self

    def predict_all_markets(self, df_test: pd.DataFrame) -> pd.DataFrame:
        """Predicts expected values and probabilities across all markets."""
        X = df_test[self.feature_cols]
        results = df_test.copy()

        # 1. Goals
        goals_proba = self.goals_model.predict_proba(X)
        results["prob_under_25"] = goals_proba[:, 0]
        results["prob_over_25"] = goals_proba[:, 1]

        lambda_h, lambda_a = self.goals_model.predict_lambdas(X)
        results["expected_home_goals"] = lambda_h
        results["expected_away_goals"] = lambda_a

        # 2. Corners
        results["expected_corners"] = self.corners_model.predict_lambda(X)

        # 3. Cards
        results["expected_cards"] = self.cards_model.predict_lambda(X)

        return results

    def save_models(self) -> None:
        joblib.dump(self.goals_model, self.models_dir / "goals_overunder_model.joblib")
        joblib.dump(self.corners_model, self.models_dir / "corners_poisson_model.joblib")
        joblib.dump(self.cards_model, self.models_dir / "cards_poisson_model.joblib")
        joblib.dump(self.feature_cols, self.models_dir / "feature_columns.joblib")
        logger.info("All regularized models serialized to %s", self.models_dir)

    def load_models(self) -> "MultiMarketEngine":
        self.goals_model = joblib.load(self.models_dir / "goals_overunder_model.joblib")
        self.corners_model = joblib.load(self.models_dir / "corners_poisson_model.joblib")
        self.cards_model = joblib.load(self.models_dir / "cards_poisson_model.joblib")
        self.feature_cols = joblib.load(self.models_dir / "feature_columns.joblib")
        logger.info("All models loaded from %s", self.models_dir)
        return self
