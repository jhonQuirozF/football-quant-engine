"""Value Betting & Risk Management Engine.

Implements mathematical formulations for:
- Expected Value (EV):
    EV = (Model_Probability * Bookmaker_Decimal_Odds) - 1
- Fractional Kelly Criterion (Quarter-Kelly, 1/4):
    f* = (p * (b + 1) - 1) / b = (p * Odds - 1) / (Odds - 1) = EV / (Odds - 1)
    f_quarter = 0.25 * f*
- Value Opportunity Scanner across Pre-Match and In-Play markets
  (Goals, Corners, Cards, 1X2).
"""

from __future__ import annotations

import logging
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("football_quant.scanner")


@dataclass
class BetOpportunity:
    """Represents a validated positive EV bet opportunity."""
    match_id: Any
    date: str
    match: str
    market: str
    selection: str
    bookmaker: str
    bookmaker_odds: float
    model_probability: float
    expected_value: float  # expressed as decimal, e.g., 0.082 = +8.2% EV
    full_kelly_stake: float  # fraction of bankroll
    quarter_kelly_stake: float  # fraction of bankroll (1/4 Kelly)
    recommended_stake_cash: float  # currency units based on current bankroll
    confidence_level: str = "🟢 NIVEL: ALTA FRECUENCIA (Más segura - Ganancia constante)"
    confidence_badge: str = "🟢"


def classify_confidence_traffic_light(
    probability: float,
    expected_value: float,
    decimal_odds: float = 2.0,
) -> Optional[Dict[str, Any]]:
    """Classify a prospective bet under transparent risk profile rules without censoring high odds.

    Rules:
    - Único filtro técnico de descarte:
        * EV < 5% (0.05): no hay ventaja matemática.
        * EV > 35% (0.35): error de cuota congelada en la API.
    - 🟢 NIVEL 1: ALTA PROBABILIDAD (Prob >= 55%):
        Jugada de alta frecuencia y menor volatilidad. Stake normal (1/5 Kelly).
    - 🟡 NIVEL 2: VALOR EQUILIBRADO (Prob 43% a 54.9%):
        Jugada estándar de valor en vivo (cuotas ~2.00 a 2.50). Stake normal (1/5 Kelly).
    - 🔴 NIVEL 3: CUOTA ALTA / CAZADOR DE SORPRESA (Prob 33% a 42.9% con Cuota >= 2.60):
        Jugada de arremetida final / sorpresa. NO se descarta. Aplica medio Stake (1/10 Kelly).

    Args:
        probability: Fair model probability [0.0, 1.0].
        expected_value: Net expected value [0.0, +inf).
        decimal_odds: Offered decimal odds.

    Returns:
        Optional[Dict[str, Any]]: Dict containing badge, tier, description, full_label,
                                  console_label, kelly_denominator, and stake_label;
                                  or None if rejected by technical EV bounds [5%, 35%].
    """
    p = float(probability)
    ev = float(expected_value)
    odds = float(decimal_odds)

    # 1. Único filtro técnico de descarte: EV < 5% o EV > 35%
    if ev < 0.05 or ev > 0.35:
        return None

    # 2. 🟢 NIVEL 1: ALTA PROBABILIDAD (Prob >= 55%)
    if p >= 0.55:
        return {
            "badge": "🟢",
            "tier": "NIVEL 1: ALTA PROBABILIDAD",
            "description": "Alta frecuencia y menor volatilidad (Ganancia constante)",
            "full_label": "🟢 *NIVEL 1: ALTA PROBABILIDAD* _(Mayor frecuencia, menor volatilidad)_",
            "console_label": "🟢 NIVEL 1: ALTA PROBABILIDAD (Mayor frecuencia, menor volatilidad)",
            "kelly_fraction_denominator": 5.0,
            "stake_label": "1/5 Kelly Normal",
            "action_advice": "ENTRAR - Jugada de alta seguridad estadística",
        }

    # 3. 🟡 NIVEL 2: VALOR EQUILIBRADO (Prob 43% a 54.9%)
    if 0.43 <= p < 0.55:
        return {
            "badge": "🟡",
            "tier": "NIVEL 2: VALOR EQUILIBRADO",
            "description": "Jugada estándar de valor en vivo (cuotas ~2.00 a 2.50)",
            "full_label": "🟡 *NIVEL 2: VALOR EQUILIBRADO* _(Cuota intermedia, valor estándar)_",
            "console_label": "🟡 NIVEL 2: VALOR EQUILIBRADO (Cuota intermedia, valor estándar)",
            "kelly_fraction_denominator": 5.0,
            "stake_label": "1/5 Kelly Normal",
            "action_advice": "ENTRAR - Cuota equilibrada de buen valor",
        }

    # 4. 🔴 NIVEL 3: CUOTA ALTA / CAZADOR DE SORPRESA (Prob 33% a 42.9% con Cuota >= 2.60)
    if (0.33 <= p < 0.43) and odds >= 2.60:
        return {
            "badge": "🔴",
            "tier": "NIVEL 3: CUOTA ALTA / CAZADOR DE SORPRESA",
            "description": "Arremetida final / Sorpresa - Cuota alta, Stake reducido 1/10 Kelly",
            "full_label": "🔴 *NIVEL 3: CUOTA ALTA / CAZADOR DE SORPRESA* _(Arremetida final - 1/10 Kelly)_",
            "console_label": "🔴 NIVEL 3: CUOTA ALTA / CAZADOR DE SORPRESA (Arremetida final - 1/10 Kelly)",
            "kelly_fraction_denominator": 10.0,
            "stake_label": "1/10 Kelly (Medio Stake Protección)",
            "action_advice": "ENTRAR CON MEDIO STAKE - Cazador de cuota alta / arremetida final",
        }

    # Descartar solo si prob < 33% o si prob < 43% pero la cuota no califica como cuota alta (< 2.60)
    return None



def calculate_expected_value(model_probability: float, decimal_odds: float) -> float:
    """Calculate the Expected Value (EV) of a prospective bet.

    EV = (Model_Probability * Bookmaker_Decimal_Odds) - 1

    Args:
        model_probability: Float between 0.0 and 1.0 representing our true estimated probability.
        decimal_odds: European decimal odds (e.g., 2.10).

    Returns:
        float: Expected Value. A value of 0.05 denotes a +5% edge.
    """
    if model_probability <= 0.0 or decimal_odds <= 1.0:
        return -1.0
    return (model_probability * decimal_odds) - 1.0


def calculate_quarter_kelly_stake(
    model_probability: float,
    decimal_odds: float,
    min_ev_threshold: float = 0.05,
    max_stake_cap: float = 0.05,
) -> Tuple[float, float]:
    """Calculate optimal capital allocation via 1/4 Fractional Kelly Criterion.

    Formula:
        b = decimal_odds - 1 (net odds)
        p = model_probability
        q = 1 - p
        f* = (b * p - q) / b = (p * decimal_odds - 1) / (decimal_odds - 1) = EV / (decimal_odds - 1)
        f_quarter = 0.25 * f*

    Args:
        model_probability: Fair probability estimated by ML/Quant model [0, 1].
        decimal_odds: Offered decimal odds (> 1.0).
        min_ev_threshold: Minimum expected value to trigger an allocation (default: 5% / 0.05).
        max_stake_cap: Risk control upper bound per individual bet (default: 5% of bankroll).

    Returns:
        Tuple[float, float]: (full_kelly_fraction, quarter_kelly_fraction)
    """
    ev = calculate_expected_value(model_probability, decimal_odds)

    # Filter out sub-threshold bets or negative expectation bets
    if ev < min_ev_threshold or decimal_odds <= 1.0 or model_probability <= 0.0:
        return 0.0, 0.0

    b = decimal_odds - 1.0
    full_kelly = ev / b

    if full_kelly <= 0.0:
        return 0.0, 0.0

    quarter_kelly = 0.25 * full_kelly

    # Apply risk management stake cap
    capped_quarter_kelly = min(quarter_kelly, max_stake_cap)

    return full_kelly, capped_quarter_kelly


class ValueBetScanner:
    """High-throughput scanner for detecting +EV betting opportunities."""

    def __init__(
        self,
        bankroll: float = 10_000.0,
        min_ev: float = 0.05,
        max_stake_cap: float = 0.05,
    ) -> None:
        self.bankroll = bankroll
        self.min_ev = min_ev
        self.max_stake_cap = max_stake_cap

    def scan_market(
        self,
        match_id: Any,
        date: str,
        match_label: str,
        market: str,
        selection: str,
        bookmaker: str,
        bookmaker_odds: float,
        model_prob: float,
    ) -> Optional[BetOpportunity]:
        """Evaluate a single bet scenario and generate an alert if +EV criteria is met."""
        ev = calculate_expected_value(model_prob, bookmaker_odds)

        # Traffic light classification and safety risk filter
        traffic = classify_confidence_traffic_light(model_prob, ev, bookmaker_odds)
        if traffic is None:
            # Discarded only if EV < 5%, EV > 35%, or out of tier boundaries
            return None

        full_k, q_k = calculate_quarter_kelly_stake(
            model_probability=model_prob,
            decimal_odds=bookmaker_odds,
            min_ev_threshold=self.min_ev,
            max_stake_cap=self.max_stake_cap,
        )

        if q_k <= 0.0:
            return None

        # Scale by Kelly fraction denominator (half stake if 1/10 Kelly)
        stake_factor = 0.5 if traffic.get("kelly_fraction_denominator") == 10.0 else 1.0
        cash_stake = round(q_k * self.bankroll * stake_factor, 2)

        return BetOpportunity(
            match_id=match_id,
            date=str(date),
            match=match_label,
            market=market,
            selection=selection,
            bookmaker=bookmaker,
            bookmaker_odds=float(bookmaker_odds),
            model_probability=float(round(model_prob, 4)),
            expected_value=float(round(ev, 4)),
            full_kelly_stake=float(round(full_k * stake_factor, 4)),
            quarter_kelly_stake=float(round(q_k * stake_factor, 4)),
            recommended_stake_cash=cash_stake,
            confidence_level=traffic["full_label"],
            confidence_badge=traffic["badge"],
        )

    def scan_predictions(
        self,
        predictions_df: pd.DataFrame,
        odds_col_mapping: Dict[str, str],
        model_prob_col_mapping: Dict[str, str],
        market_name: str,
        bookmaker_name: str = "Pinnacle",
    ) -> pd.DataFrame:
        """Scan a bulk dataframe of model predictions alongside bookmaker odds.

        Args:
            predictions_df: DataFrame containing match IDs, teams, model probabilities, and odds.
            odds_col_mapping: Dict mapping selection name -> dataframe column for odds.
                              Example: {'Over 2.5': 'P>2.5', 'Under 2.5': 'P<2.5'}
            model_prob_col_mapping: Dict mapping selection name -> dataframe column for prob.
                              Example: {'Over 2.5': 'prob_over_2.5', 'Under 2.5': 'prob_under_2.5'}
            market_name: Name of market ('Total Goals', 'Total Corners', 'Total Cards', '1X2')
            bookmaker_name: Bookmaker provider identifier.

        Returns:
            pd.DataFrame: Sorted opportunities by descending Expected Value (+EV).
        """
        opportunities: List[BetOpportunity] = []

        for _, row in predictions_df.iterrows():
            match_id = row.get("MatchId", "N/A")
            date = row.get("Date", "N/A")
            home = row.get("HomeTeam", "Home")
            away = row.get("AwayTeam", "Away")
            match_label = f"{home} vs {away}"

            for selection, odds_col in odds_col_mapping.items():
                prob_col = model_prob_col_mapping.get(selection)
                if not prob_col:
                    continue

                odds_val = row.get(odds_col)
                prob_val = row.get(prob_col)

                if pd.isna(odds_val) or pd.isna(prob_val):
                    continue

                opp = self.scan_market(
                    match_id=match_id,
                    date=date,
                    match_label=match_label,
                    market=market_name,
                    selection=selection,
                    bookmaker=bookmaker_name,
                    bookmaker_odds=float(odds_val),
                    model_prob=float(prob_val),
                )

                if opp:
                    opportunities.append(opp)

        if not opportunities:
            return pd.DataFrame()

        opps_df = pd.DataFrame([asdict(o) for o in opportunities])
        opps_df = opps_df.sort_values("expected_value", ascending=False).reset_index(drop=True)
        return opps_df


if __name__ == "__main__":
    # Test quant calculations
    test_prob = 0.58
    test_odds = 2.10  # Implied prob = 1 / 2.10 = 47.6%
    ev = calculate_expected_value(test_prob, test_odds)
    full_k, q_k = calculate_quarter_kelly_stake(test_prob, test_odds, min_ev_threshold=0.05)

    print("--- Single Bet Quantitative Validation ---")
    print(f"Model Prob: {test_prob:.2%}, Market Odds: {test_odds:.2f}")
    print(f"Calculated EV: {ev:+.2%}")
    print(f"Full Kelly: {full_k:.2%}")
    print(f"1/4 Kelly Recommended Stake: {q_k:.2%}")

    # Simulated market batch test
    sample_data = pd.DataFrame({
        "MatchId": [101, 102, 103],
        "Date": ["2026-11-09", "2026-11-09", "2026-11-10"],
        "HomeTeam": ["Arsenal", "Real Madrid", "Bayern Munich"],
        "AwayTeam": ["Chelsea", "Barcelona", "Dortmund"],
        "PS_Over25": [2.05, 1.85, 2.30],
        "PS_Under25": [1.90, 2.10, 1.70],
        "model_prob_over": [0.55, 0.48, 0.52],
        "model_prob_under": [0.45, 0.52, 0.48],
    })

    scanner = ValueBetScanner(bankroll=10_000, min_ev=0.05)
    results = scanner.scan_predictions(
        predictions_df=sample_data,
        odds_col_mapping={"Over 2.5": "PS_Over25", "Under 2.5": "PS_Under25"},
        model_prob_col_mapping={"Over 2.5": "model_prob_over", "Under 2.5": "model_prob_under"},
        market_name="Goals O/U 2.5",
        bookmaker_name="Pinnacle",
    )

    print("\n--- Value Opportunities Discovered ---")
    print(results[[
        "match", "selection", "bookmaker_odds",
        "model_probability", "expected_value", "quarter_kelly_stake", "recommended_stake_cash"
    ]])
