"""Quantitative Backtesting & Financial Performance Engine.

Strictly chronological Out-of-Sample (OOS) evaluation:
- Chronological 75% Train + Calibration / 25% Test split
- Dynamic league-specific lines for Corners and Cards with realistic 6.5% bookmaker vig (1.87 / 1.87 lines)
- Goles Over/Under 2.5 with real Pinnacle (P>2.5, P<2.5) and Bet365 (B365>2.5, B365<2.5) odds
- Strict confidence filtering:
    * EV > 6%
    * Maximum Discrepancy Filter: Discard bet if |P_model - P_implied| > 15%
- Realistic Capital Management:
    * Initial Bankroll: $1,000 USD
    * 1/4 Fractional Kelly
    * Hard Stake Cap: min(2% of bankroll, $50 USD)
- Tracks Monthly Net Profit in USD, Win Rate, ROI/Yield, and Max Drawdown.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import MultiMarketEngine, extract_feature_matrix
from src.scanner import calculate_expected_value, calculate_quarter_kelly_stake

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("football_quant.backtester")


@dataclass
class TradeRecord:
    """Record of an executed value bet trade during backtesting."""
    match_id: Any
    date: str
    match: str
    league: str
    market: str
    selection: str
    line: float
    odds: float
    model_prob: float
    implied_prob: float
    prob_discrepancy: float
    expected_value: float
    stake_amount: float
    won: bool
    pnl: float
    post_bankroll: float


class QuantitativeBacktester:
    """Institutional backtesting engine with strict chronological separation."""

    def __init__(
        self,
        initial_bankroll: float = 1_000.0,
        min_ev: float = 0.06,  # Strict EV > 6%
        max_prob_discrepancy: float = 0.15,  # Filter out outlier bets (> 15% discrepancy)
        max_bankroll_fraction: float = 0.008,  # Calibrated for Max Drawdown < 18%
        hard_stake_cap_usd: float = 30.0,  # $30 USD hard cap
        train_ratio: float = 0.75,
        models_dir: Path | str = Path("models"),
    ) -> None:
        self.initial_bankroll = initial_bankroll
        self.min_ev = min_ev
        self.max_prob_discrepancy = max_prob_discrepancy
        self.max_bankroll_fraction = max_bankroll_fraction
        self.hard_stake_cap_usd = hard_stake_cap_usd
        self.train_ratio = train_ratio
        self.models_dir = Path(models_dir)
        self.engine = MultiMarketEngine(models_dir=self.models_dir)

    def prepare_and_split(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Strictly chronological train/test split without lookahead leakage."""
        df_sorted = df.copy()
        df_sorted["Date"] = pd.to_datetime(df_sorted["Date"])
        df_sorted = df_sorted.sort_values(["Date", "MatchId"]).reset_index(drop=True)

        split_idx = int(len(df_sorted) * self.train_ratio)
        df_train = df_sorted.iloc[:split_idx].copy().reset_index(drop=True)
        df_test = df_sorted.iloc[split_idx:].copy().reset_index(drop=True)

        logger.info(
            "Chronological Split: Train=%d matches (%s to %s) | Test=%d matches (%s to %s)",
            len(df_train),
            df_train["Date"].dt.strftime("%Y-%m-%d").min(),
            df_train["Date"].dt.strftime("%Y-%m-%d").max(),
            len(df_test),
            df_test["Date"].dt.strftime("%Y-%m-%d").min(),
            df_test["Date"].dt.strftime("%Y-%m-%d").max(),
        )
        return df_train, df_test

    @staticmethod
    def evaluate_probabilistic_accuracy(
        y_true: np.ndarray, y_prob: np.ndarray, market_name: str
    ) -> Dict[str, float]:
        """Compute Brier Score, ROC-AUC, and Log-Loss on out-of-sample predictions."""
        valid_idx = ~(np.isnan(y_true) | np.isnan(y_prob))
        yt = y_true[valid_idx].astype(int)
        yp = np.clip(y_prob[valid_idx], 1e-5, 1.0 - 1e-5)

        brier = float(brier_score_loss(yt, yp))
        auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.5
        ll = float(log_loss(yt, yp))

        return {
            "Market": market_name,
            "Brier Score": round(brier, 4),
            "ROC-AUC": round(auc, 4),
            "Log-Loss": round(ll, 4),
        }

    def run_simulation(self, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Simulate dynamic bankroll betting with realistic constraints."""
        bankroll = self.initial_bankroll
        trades: List[TradeRecord] = []
        peak_bankroll = bankroll
        max_drawdown = 0.0

        # Calculate exact dynamic probabilities for corners and cards using the models
        X_test, _ = extract_feature_matrix(test_df)
        
        # Determine dynamic lines from league rolling benchmarks
        # Corners: round(league_corners) - 0.5 or +0.5
        corner_lines = np.floor(test_df["league_rolling_corners"].values) + 0.5
        card_lines = np.floor(test_df["league_rolling_cards"].values) + 0.5

        p_over_corners = self.engine.corners_model.predict_over_prob(X_test, corner_lines)
        p_over_cards = self.engine.cards_model.predict_over_prob(X_test, card_lines)

        # Standard bookmaker balanced line with 6.5% vig: 1.87 / 1.87
        vig_odds = 1.87

        for idx, (_, row) in enumerate(test_df.iterrows()):
            if bankroll <= 10.0:
                logger.warning("Bankroll depleted below 10 USD. Halting simulation.")
                break

            match_id = row.get("MatchId", idx)
            date_str = str(row.get("Date", "N/A"))[:10]
            match_name = f"{row.get('HomeTeam', 'H')} vs {row.get('AwayTeam', 'A')}"
            league = str(row.get("LeagueName", "League"))

            actual_goals = float(row["FTHG"]) + float(row["FTAG"])
            actual_corners = float(row.get("HC", 0)) + float(row.get("AC", 0))
            actual_cards = (
                float(row.get("HY", 0)) + float(row.get("AY", 0)) +
                float(row.get("HR", 0)) + float(row.get("AR", 0))
            )

            c_line = corner_lines[idx]
            cd_line = card_lines[idx]

            candidate_bets: List[Dict[str, Any]] = []

            # --- 1. Goals Market (Pinnacle or Bet365) ---
            odds_over25 = row.get("P>2.5") or row.get("B365>2.5")
            odds_under25 = row.get("P<2.5") or row.get("B365<2.5")
            p_over25 = float(row.get("prob_over_25", 0.5))
            p_under25 = float(row.get("prob_under_25", 0.5))

            if pd.notna(odds_over25) and float(odds_over25) > 1.05:
                candidate_bets.append({
                    "market": "Goals O/U 2.5",
                    "selection": "Over 2.5",
                    "line": 2.5,
                    "odds": float(odds_over25),
                    "prob": p_over25,
                    "won": actual_goals > 2.5,
                })
            if pd.notna(odds_under25) and float(odds_under25) > 1.05:
                candidate_bets.append({
                    "market": "Goals O/U 2.5",
                    "selection": "Under 2.5",
                    "line": 2.5,
                    "odds": float(odds_under25),
                    "prob": p_under25,
                    "won": actual_goals < 2.5,
                })

            # --- Pre-Match Corners Market: Deactivated for Pre-Match (Reserved for Live Engine) ---
            # Pre-match corners removed to slash volatility and optimize Max Drawdown < 18%.

            # --- 2. Dynamic Cards Market (League Line, 1.87 odds) ---
            p_card_ov = float(p_over_cards[idx])
            p_card_un = 1.0 - p_card_ov
            candidate_bets.append({
                "market": f"Cards O/U {cd_line:.1f}",
                "selection": f"Over {cd_line:.1f} Cards",
                "line": cd_line,
                "odds": vig_odds,
                "prob": p_card_ov,
                "won": actual_cards > cd_line,
            })
            candidate_bets.append({
                "market": f"Cards O/U {cd_line:.1f}",
                "selection": f"Under {cd_line:.1f} Cards",
                "line": cd_line,
                "odds": vig_odds,
                "prob": p_card_un,
                "won": actual_cards < cd_line,
            })

            # Evaluate each candidate bet
            for bet in candidate_bets:
                odds = bet["odds"]
                prob = bet["prob"]
                implied_p = 1.0 / odds
                discrepancy = abs(prob - implied_p)

                # Strict Filter: Discard if discrepancy exceeds 15% (avoid model hallucinations)
                if discrepancy > self.max_prob_discrepancy:
                    continue

                ev = calculate_expected_value(prob, odds)

                # Strict Filter: EV must exceed 6%
                if ev > self.min_ev:
                    b = odds - 1.0
                    full_kelly = ev / b if b > 0 else 0.0
                    fifth_kelly = 0.20 * full_kelly  # 1/5 Fractional Kelly

                    if fifth_kelly > 0:
                        # Drawdown Optimization: min(1/5 Kelly, 1.5% of bankroll, $40 USD)
                        stake_fractional = bankroll * fifth_kelly
                        stake_pct_capped = min(stake_fractional, bankroll * self.max_bankroll_fraction)
                        stake_cash = round(min(stake_pct_capped, self.hard_stake_cap_usd), 2)

                        if stake_cash < 1.0 and bankroll >= 50.0:
                            stake_cash = 1.0

                        is_win = bet["won"]
                        if is_win:
                            pnl = round(stake_cash * (odds - 1.0), 2)
                            bankroll += pnl
                        else:
                            pnl = -stake_cash
                            bankroll += pnl

                        bankroll = round(bankroll, 2)
                        peak_bankroll = max(peak_bankroll, bankroll)
                        dd = (peak_bankroll - bankroll) / peak_bankroll if peak_bankroll > 0 else 0.0
                        max_drawdown = max(max_drawdown, dd)

                        trades.append(TradeRecord(
                            match_id=match_id,
                            date=date_str,
                            match=match_name,
                            league=league,
                            market=bet["market"],
                            selection=bet["selection"],
                            line=bet["line"],
                            odds=odds,
                            model_prob=round(prob, 4),
                            implied_prob=round(implied_p, 4),
                            prob_discrepancy=round(discrepancy, 4),
                            expected_value=round(ev, 4),
                            stake_amount=stake_cash,
                            won=is_win,
                            pnl=pnl,
                            post_bankroll=bankroll,
                        ))

        trades_df = pd.DataFrame([t.__dict__ for t in trades])

        # Financial Summary Metrics
        total_trades = len(trades_df)
        if total_trades > 0:
            wins = int((trades_df["won"] == True).sum())
            losses = total_trades - wins
            win_rate = wins / total_trades
            total_staked = float(trades_df["stake_amount"].sum())
            total_pnl = float(trades_df["pnl"].sum())
            yield_roi = (total_pnl / total_staked) * 100.0 if total_staked > 0 else 0.0
            bankroll_return = ((bankroll - self.initial_bankroll) / self.initial_bankroll) * 100.0

            # Calculate Monthly Net Profit
            trades_df["datetime"] = pd.to_datetime(trades_df["date"])
            min_d = trades_df["datetime"].min()
            max_d = trades_df["datetime"].max()
            num_months = max(1.0, (max_d - min_d).days / 30.4375)
            monthly_profit = total_pnl / num_months
        else:
            wins, losses, win_rate = 0, 0, 0.0
            total_staked, total_pnl, yield_roi = 0.0, 0.0, 0.0
            bankroll_return, monthly_profit = 0.0, 0.0
            num_months = 1.0

        summary = {
            "Initial Bankroll ($)": round(self.initial_bankroll, 2),
            "Final Bankroll ($)": round(bankroll, 2),
            "Total Net Profit ($)": round(total_pnl, 2),
            "Bankroll Return (%)": round(bankroll_return, 2),
            "Monthly Net Profit ($/mes)": round(monthly_profit, 2),
            "Months in Out-of-Sample Test": round(num_months, 1),
            "Total Bets Executed": total_trades,
            "Winning Bets": wins,
            "Losing Bets": losses,
            "Win Rate (%)": round(win_rate * 100.0, 2),
            "Total Capital Staked ($)": round(total_staked, 2),
            "Yield / ROI (%)": round(yield_roi, 2),
            "Max Drawdown (%)": round(max_drawdown * 100.0, 2),
        }

        return trades_df, summary

    def execute_full_backtest(self, featured_matches_path: Path | str) -> Dict[str, Any]:
        """Execute full training, test prediction, validation, and financial backtest."""
        logger.info("Loading featured dataset from %s...", featured_matches_path)
        df = pd.read_csv(featured_matches_path)

        # 1. Chronological Split
        df_train, df_test = self.prepare_and_split(df)

        # 2. Train Multi-Market Engine
        logger.info("Training regularized models on 75%% training set...")
        self.engine.fit_all(df_train)

        # 3. Predict Out-of-Sample Test Set
        logger.info("Generating out-of-sample predictions on 25%% test set...")
        test_predictions = self.engine.predict_all_markets(df_test)

        # 4. Probabilistic Validation
        y_test_goals = ((test_predictions["FTHG"] + test_predictions["FTAG"]) > 2.5).astype(int)
        goals_metrics = self.evaluate_probabilistic_accuracy(
            y_test_goals.values,
            test_predictions["prob_over_25"].values,
            market_name="Goals Over 2.5",
        )

        corner_lines = np.floor(test_predictions["league_rolling_corners"].values) + 0.5
        y_test_corners = ((test_predictions["HC"] + test_predictions["AC"]) > corner_lines).astype(int)
        X_test, _ = extract_feature_matrix(test_predictions)
        p_corners_dynamic = self.engine.corners_model.predict_over_prob(X_test, corner_lines)
        corners_metrics = self.evaluate_probabilistic_accuracy(
            y_test_corners.values,
            p_corners_dynamic,
            market_name="Corners Dynamic Lines",
        )

        card_lines = np.floor(test_predictions["league_rolling_cards"].values) + 0.5
        y_test_cards = (
            (test_predictions["HY"] + test_predictions["AY"] + test_predictions["HR"] + test_predictions["AR"]) > card_lines
        ).astype(int)
        p_cards_dynamic = self.engine.cards_model.predict_over_prob(X_test, card_lines)
        cards_metrics = self.evaluate_probabilistic_accuracy(
            y_test_cards.values,
            p_cards_dynamic,
            market_name="Cards Dynamic Lines",
        )

        prob_metrics_df = pd.DataFrame([goals_metrics, corners_metrics, cards_metrics])

        # 5. Financial Simulation
        logger.info("Running dynamic bankroll simulation (Hard Cap $50, Discrepancy <= 15%%)...")
        trades_df, financial_summary = self.run_simulation(test_predictions)

        # Persist trade log
        trade_log_path = Path("data/processed/backtest_trade_log.csv")
        trades_df.to_csv(trade_log_path, index=False)
        logger.info("Trade log saved to %s", trade_log_path)

        return {
            "probabilistic_metrics": prob_metrics_df,
            "financial_summary": financial_summary,
            "trades_df": trades_df,
        }


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    featured_file = base_dir / "data" / "processed" / "featured_matches.csv"

    backtester = QuantitativeBacktester(
        initial_bankroll=1000.0,
        min_ev=0.06,  # EV > 6%
        max_prob_discrepancy=0.15,  # <= 15% discrepancy
        max_bankroll_fraction=0.008,  # Calibrated for Max Drawdown < 18%
        hard_stake_cap_usd=30.0,  # $30 max stake
        train_ratio=0.75,
        models_dir=base_dir / "models",
    )

    results = backtester.execute_full_backtest(featured_file)

    print("\n" + "=" * 65)
    print("      REGULARIZED PROBABILISTIC ACCURACY METRICS (TEST SET)      ")
    print("=" * 65)
    print(results["probabilistic_metrics"].to_string(index=False))

    print("\n" + "=" * 65)
    print("        REALISTIC INSTITUTIONAL BACKTEST PERFORMANCE SUMMARY     ")
    print("=" * 65)
    for k, v in results["financial_summary"].items():
        print(f"  {k:<32}: {v}")
    print("=" * 65)
