"""Feature engineering pipeline for football quantitative modeling.

Computes:
1. Leak-free Exponentially Weighted Moving Averages (EWMA spans 5 and 10)
   across Goals, Shots on Target, Corners, and Cards (Global and Venue-specific).
2. Dynamic Elo Ratings (home_elo, away_elo, elo_diff) updated chronologically match-by-match.
3. Referee Strictness Index (historical referee cards and fouls per match up to T-1).
4. Analytical Dixon-Coles Poisson Expected Goals:
   League-normalized home attack vs away defense ratios generating
   expected_dixon_home_goals, expected_dixon_away_goals, and expected_dixon_p_over25.
5. Rolling League Baselines for dynamic line benchmarking in Corners and Cards.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple
from scipy import stats
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("football_quant.features")

CORE_METRIC_COLS = [
    "GF", "GA",
    "SoTF", "SoTA",
    "CornersF", "CornersA",
    "CardsF", "CardsA",
]


class FootballFeaturePipeline:
    """End-to-end institutional feature pipeline without data leakage."""

    def __init__(self, spans: Tuple[int, ...] = (5, 10)) -> None:
        self.spans = spans

    @staticmethod
    def _prepare_team_matches(df: pd.DataFrame) -> pd.DataFrame:
        """Unstack match-level dataframe into a team-match perspective."""
        df = df.copy()
        if "MatchId" not in df.columns:
            df["MatchId"] = np.arange(len(df))

        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(["Date", "MatchId"]).reset_index(drop=True)

        home_cards = (
            df.get("HY", 0).fillna(0) * 10 + df.get("HR", 0).fillna(0) * 25
        )
        away_cards = (
            df.get("AY", 0).fillna(0) * 10 + df.get("AR", 0).fillna(0) * 25
        )

        home_view = pd.DataFrame({
            "MatchId": df["MatchId"],
            "Date": df["Date"],
            "Team": df["HomeTeam"],
            "Opponent": df["AwayTeam"],
            "IsHome": 1,
            "GF": pd.to_numeric(df["FTHG"], errors="coerce"),
            "GA": pd.to_numeric(df["FTAG"], errors="coerce"),
            "SoTF": pd.to_numeric(df.get("HST", np.nan), errors="coerce"),
            "SoTA": pd.to_numeric(df.get("AST", np.nan), errors="coerce"),
            "CornersF": pd.to_numeric(df.get("HC", np.nan), errors="coerce"),
            "CornersA": pd.to_numeric(df.get("AC", np.nan), errors="coerce"),
            "CardsF": home_cards,
            "CardsA": away_cards,
        })

        away_view = pd.DataFrame({
            "MatchId": df["MatchId"],
            "Date": df["Date"],
            "Team": df["AwayTeam"],
            "Opponent": df["HomeTeam"],
            "IsHome": 0,
            "GF": pd.to_numeric(df["FTAG"], errors="coerce"),
            "GA": pd.to_numeric(df["FTHG"], errors="coerce"),
            "SoTF": pd.to_numeric(df.get("AST", np.nan), errors="coerce"),
            "SoTA": pd.to_numeric(df.get("HST", np.nan), errors="coerce"),
            "CornersF": pd.to_numeric(df.get("AC", np.nan), errors="coerce"),
            "CornersA": pd.to_numeric(df.get("HC", np.nan), errors="coerce"),
            "CardsF": away_cards,
            "CardsA": home_cards,
        })

        stacked = pd.concat([home_view, away_view], ignore_index=True)
        stacked = stacked.sort_values(["Date", "MatchId"]).reset_index(drop=True)
        return stacked

    def _compute_leak_free_ewma(
        self,
        stacked_df: pd.DataFrame,
        group_cols: List[str],
        prefix: str
    ) -> pd.DataFrame:
        """Compute EWMA on lagged stats within grouped partitions using transform."""
        features_df = stacked_df[["MatchId", "Team", "Date", "IsHome"]].copy()
        grouped = stacked_df.groupby(group_cols)

        for col in CORE_METRIC_COLS:
            for span in self.spans:
                feature_name = f"{prefix}_{col}_ewma{span}"
                features_df[feature_name] = grouped[col].transform(
                    lambda s: s.shift(1).ewm(span=span, min_periods=1).mean()
                )

        return features_df

    @staticmethod
    def _compute_dynamic_elo(df: pd.DataFrame, k_factor: float = 24.0, home_advantage: float = 65.0) -> pd.DataFrame:
        """Compute dynamic Elo ratings forward in time with strict lag (<= T-1)."""
        logger.info("Computing chronological Dynamic Elo ratings...")
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(["Date", "MatchId"]).reset_index(drop=True)

        current_elo: Dict[str, float] = {}
        home_elos: List[float] = []
        away_elos: List[float] = []

        for _, row in df.iterrows():
            h_team = row["HomeTeam"]
            a_team = row["AwayTeam"]

            r_h = current_elo.get(h_team, 1500.0)
            r_a = current_elo.get(a_team, 1500.0)

            # Assign PRE-MATCH rating (strictly leak-free)
            home_elos.append(r_h)
            away_elos.append(r_a)

            # Post-match update
            fthg = float(row.get("FTHG", 0))
            ftag = float(row.get("FTAG", 0))

            if fthg > ftag:
                s_h, s_a = 1.0, 0.0
            elif fthg < ftag:
                s_h, s_a = 0.0, 1.0
            else:
                s_h, s_a = 0.5, 0.5

            exp_h = 1.0 / (1.0 + 10.0 ** ((r_a - (r_h + home_advantage)) / 400.0))
            exp_a = 1.0 - exp_h

            current_elo[h_team] = r_h + k_factor * (s_h - exp_h)
            current_elo[a_team] = r_a + k_factor * (s_a - exp_a)

        df["home_elo"] = home_elos
        df["away_elo"] = away_elos
        df["elo_diff"] = df["home_elo"] - df["away_elo"]
        return df

    @staticmethod
    def _compute_referee_strictness(df: pd.DataFrame) -> pd.DataFrame:
        """Compute historical referee cards and fouls per match without future leak."""
        logger.info("Computing Referee Strictness Index...")
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(["Date", "MatchId"]).reset_index(drop=True)

        if "Referee" not in df.columns:
            df["Referee"] = "Unknown"

        # Pre-compute total match cards and fouls
        match_cards = (
            pd.to_numeric(df.get("HY", 0), errors="coerce").fillna(0) +
            pd.to_numeric(df.get("AY", 0), errors="coerce").fillna(0) +
            pd.to_numeric(df.get("HR", 0), errors="coerce").fillna(0) +
            pd.to_numeric(df.get("AR", 0), errors="coerce").fillna(0)
        )
        match_fouls = (
            pd.to_numeric(df.get("HF", 0), errors="coerce").fillna(0) +
            pd.to_numeric(df.get("AF", 0), errors="coerce").fillna(0)
        )

        df["_temp_match_cards"] = match_cards
        df["_temp_match_fouls"] = match_fouls

        # Shift(1) within referee partition
        ref_cards_lag = df.groupby("Referee")["_temp_match_cards"].transform(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        )
        ref_fouls_lag = df.groupby("Referee")["_temp_match_fouls"].transform(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        )

        # League averages for imputation of new/unseen referees
        league_card_avg = df.groupby("Div")["_temp_match_cards"].transform(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        ).fillna(4.2)

        league_foul_avg = df.groupby("Div")["_temp_match_fouls"].transform(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        ).fillna(23.0)

        df["ref_cards_mean"] = ref_cards_lag.fillna(league_card_avg)
        df["ref_fouls_mean"] = ref_fouls_lag.fillna(league_foul_avg)
        df["ref_strictness_ratio"] = df["ref_cards_mean"] / (league_card_avg + 1e-4)

        df = df.drop(columns=["_temp_match_cards", "_temp_match_fouls"])
        return df

    @staticmethod
    def _compute_dixon_coles_and_league_baselines(df: pd.DataFrame) -> pd.DataFrame:
        """Compute relative attack/defense strengths and analytical expected goals."""
        logger.info("Computing Dixon-Coles relative Poisson expected goals...")
        df = df.copy()

        # Expanding/rolling league averages of home and away goals (shifted)
        df["_fthg_num"] = pd.to_numeric(df["FTHG"], errors="coerce")
        df["_ftag_num"] = pd.to_numeric(df["FTAG"], errors="coerce")
        df["_hc_num"] = pd.to_numeric(df.get("HC", 0), errors="coerce")
        df["_ac_num"] = pd.to_numeric(df.get("AC", 0), errors="coerce")
        df["_cards_total"] = (
            pd.to_numeric(df.get("HY", 0), errors="coerce").fillna(0) +
            pd.to_numeric(df.get("AY", 0), errors="coerce").fillna(0) +
            pd.to_numeric(df.get("HR", 0), errors="coerce").fillna(0) +
            pd.to_numeric(df.get("AR", 0), errors="coerce").fillna(0)
        )

        league_group = df.groupby("Div")

        df["league_home_goals_mean"] = league_group["_fthg_num"].transform(
            lambda s: s.shift(1).expanding(min_periods=5).mean()
        ).fillna(1.50)

        df["league_away_goals_mean"] = league_group["_ftag_num"].transform(
            lambda s: s.shift(1).expanding(min_periods=5).mean()
        ).fillna(1.18)

        # Dynamic rolling benchmarks for Córners & Tarjetas
        df["league_rolling_corners"] = league_group["_hc_num"].transform(
            lambda s: s.shift(1).expanding(min_periods=5).mean()
        ) + league_group["_ac_num"].transform(
            lambda s: s.shift(1).expanding(min_periods=5).mean()
        )
        df["league_rolling_corners"] = df["league_rolling_corners"].fillna(9.8)

        df["league_rolling_cards"] = league_group["_cards_total"].transform(
            lambda s: s.shift(1).expanding(min_periods=5).mean()
        ).fillna(4.3)

        # Dixon-Coles Ratios
        h_att_raw = df.get("home_venue_GF_ewma10", df.get("home_global_GF_ewma10", 1.5))
        a_def_raw = df.get("away_venue_GA_ewma10", df.get("away_global_GA_ewma10", 1.5))
        a_att_raw = df.get("away_venue_GF_ewma10", df.get("away_global_GF_ewma10", 1.2))
        h_def_raw = df.get("home_venue_GA_ewma10", df.get("home_global_GA_ewma10", 1.2))

        home_att_strength = np.maximum(0.3, h_att_raw / (df["league_home_goals_mean"] + 1e-4))
        away_def_weakness = np.maximum(0.3, a_def_raw / (df["league_home_goals_mean"] + 1e-4))
        away_att_strength = np.maximum(0.3, a_att_raw / (df["league_away_goals_mean"] + 1e-4))
        home_def_weakness = np.maximum(0.3, h_def_raw / (df["league_away_goals_mean"] + 1e-4))

        exp_dixon_h = home_att_strength * away_def_weakness * df["league_home_goals_mean"]
        exp_dixon_a = away_att_strength * home_def_weakness * df["league_away_goals_mean"]

        df["expected_dixon_home_goals"] = np.clip(exp_dixon_h, 0.2, 5.0)
        df["expected_dixon_away_goals"] = np.clip(exp_dixon_a, 0.2, 5.0)
        df["expected_dixon_total_goals"] = df["expected_dixon_home_goals"] + df["expected_dixon_away_goals"]

        # Poisson analytic P(Over 2.5) from Dixon expectations
        df["expected_dixon_p_over25"] = 1.0 - stats.poisson.cdf(2, df["expected_dixon_total_goals"])

        df = df.drop(columns=["_fthg_num", "_ftag_num", "_hc_num", "_ac_num", "_cards_total"])
        return df

    def transform(self, matches_df: pd.DataFrame) -> pd.DataFrame:
        """Extract all leak-free features across EWMA, Elo, Referee and Dixon-Coles."""
        logger.info("Starting institutional feature engineering on %d matches...", len(matches_df))
        df = matches_df.copy()
        if "MatchId" not in df.columns:
            df["MatchId"] = np.arange(len(df))

        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(["Date", "MatchId"]).reset_index(drop=True)

        # 1. EWMA Features
        stacked = self._prepare_team_matches(df)
        global_features = self._compute_leak_free_ewma(stacked, group_cols=["Team"], prefix="global")
        venue_features = self._compute_leak_free_ewma(stacked, group_cols=["Team", "IsHome"], prefix="venue")

        team_features = pd.merge(global_features, venue_features, on=["MatchId", "Team", "Date", "IsHome"], how="inner")
        home_feats = team_features[team_features["IsHome"] == 1].drop(columns=["IsHome", "Date"])
        away_feats = team_features[team_features["IsHome"] == 0].drop(columns=["IsHome", "Date"])

        home_feats = home_feats.rename(columns={c: f"home_{c}" for c in home_feats.columns if c not in ["MatchId", "Team"]}).rename(columns={"Team": "HomeTeam"})
        away_feats = away_feats.rename(columns={c: f"away_{c}" for c in away_feats.columns if c not in ["MatchId", "Team"]}).rename(columns={"Team": "AwayTeam"})

        enriched = pd.merge(df, home_feats, on=["MatchId", "HomeTeam"], how="left")
        enriched = pd.merge(enriched, away_feats, on=["MatchId", "AwayTeam"], how="left")

        # Differentials
        for span in self.spans:
            if f"home_global_GF_ewma{span}" in enriched and f"away_global_GA_ewma{span}" in enriched:
                enriched[f"diff_global_GF_GA_ewma{span}"] = enriched[f"home_global_GF_ewma{span}"] - enriched[f"away_global_GA_ewma{span}"]
            if f"home_global_CornersF_ewma{span}" in enriched and f"away_global_CornersA_ewma{span}" in enriched:
                enriched[f"diff_global_Corners_ewma{span}"] = enriched[f"home_global_CornersF_ewma{span}"] - enriched[f"away_global_CornersA_ewma{span}"]
            if f"home_global_SoTF_ewma{span}" in enriched and f"away_global_SoTA_ewma{span}" in enriched:
                enriched[f"diff_global_SoT_ewma{span}"] = enriched[f"home_global_SoTF_ewma{span}"] - enriched[f"away_global_SoTA_ewma{span}"]

        # 2. Dynamic Elo Rating
        enriched = self._compute_dynamic_elo(enriched)

        # 3. Referee Strictness Index
        enriched = self._compute_referee_strictness(enriched)

        # 4. Dixon-Coles Poisson Expected Goals & League Baselines
        enriched = self._compute_dixon_coles_and_league_baselines(enriched)

        logger.info("Feature engineering complete. Total columns generated: %d", len(enriched.columns))
        return enriched


if __name__ == "__main__":
    from pathlib import Path
    base_path = Path(__file__).resolve().parent.parent
    processed_path = base_path / "data" / "processed" / "consolidated_matches.csv"

    if processed_path.exists():
        raw_df = pd.read_csv(processed_path)
        pipeline = FootballFeaturePipeline(spans=(5, 10))
        enriched_df = pipeline.transform(raw_df)
        out_path = base_path / "data" / "processed" / "featured_matches.csv"
        enriched_df.to_csv(out_path, index=False)
        print(f"Saved {enriched_df.shape} to {out_path}")
        sample_cols = [
            "Date", "HomeTeam", "AwayTeam", "home_elo", "away_elo", "elo_diff",
            "ref_cards_mean", "expected_dixon_total_goals", "expected_dixon_p_over25",
            "league_rolling_cards", "league_rolling_corners"
        ]
        print(enriched_df[sample_cols].tail(8))
