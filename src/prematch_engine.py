"""Quantitative Pre-Match BetPlay Prediction & Value Engine.

Evaluates upcoming scheduled fixtures BEFORE kickoff across high-liquidity
markets available in BetPlay Colombia:
- Resultado Final (1X2): Gana Local / Empate / Gana Visitante
- Doble Oportunidad: 1X (Local o Empate) / X2 (Empate o Visitante)
- Total de Goles: Más de 1.5 / Más de 2.5 / Menos de 2.5 Goles
- Ambos Equipos Marcan (BTTS): Sí / No
- Total de Tarjetas: Más de 4.5 / Menos de 4.5 Tarjetas

Uses a Dixon-Coles adjusted bivariate Poisson scoreline matrix driven by
real team-level scoring/conceding rates from API-Football /predictions,
blended with league priors and bookmaker odds from API-Football /odds.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    DEFAULT_BANKROLL_COP,
    DEFAULT_MAX_STAKE_COP,
    round_stake_cop,
    to_colombia_time,
)
from src.paper_trader import AlertRegistry
from src.scanner import calculate_expected_value, classify_confidence_traffic_light

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("football_quant.prematch_engine")


@dataclass
class PreMatchOpportunity:
    """Validated +EV pre-match betting opportunity tailored for BetPlay Colombia."""
    match_id: str
    league: str
    match: str
    match_date: str
    kickoff_col: str
    hours_to_kickoff: float
    market: str
    selection: str
    betplay_path: str
    odds: float
    fair_odds: float
    min_acceptable_odds: float
    odds_source: str
    model_prob: float
    expected_value: float
    recommended_stake_cop: int
    confidence_level: str
    confidence_badge: str
    confidence_action: str
    stake_desc: str
    rationale: str
    exp_home_goals: float
    exp_away_goals: float


@dataclass
class PreMatchMatchSummary:
    """Full quantitative pre-match breakdown for a scheduled fixture."""
    match_id: str
    league: str
    match: str
    kickoff_col: str
    hours_to_kickoff: float
    exp_home_goals: float
    exp_away_goals: float
    prob_home: float
    prob_draw: float
    prob_away: float
    prob_over25: float
    prob_btts_yes: float
    exp_corners: float
    prob_corners_over95: float
    odds_source: str
    top_lean: str
    opportunities_count: int



def _dixon_coles_score_matrix(
    lambda_home: float,
    lambda_away: float,
    rho: float = -0.05,
    max_goals: int = 8,
) -> np.ndarray:
    """Build a (max_goals+1 x max_goals+1) scoreline probability matrix with Dixon-Coles low-score correction."""
    h_probs = stats.poisson.pmf(np.arange(max_goals + 1), lambda_home)
    a_probs = stats.poisson.pmf(np.arange(max_goals + 1), lambda_away)
    matrix = np.outer(h_probs, a_probs)

    # Dixon-Coles adjustment for low-scoring outcomes (0-0, 1-0, 0-1, 1-1)
    tau_00 = max(0.01, 1.0 - lambda_home * lambda_away * rho)
    tau_01 = max(0.01, 1.0 + lambda_home * rho)
    tau_10 = max(0.01, 1.0 + lambda_away * rho)
    tau_11 = max(0.01, 1.0 - rho)

    matrix[0, 0] *= tau_00
    matrix[0, 1] *= tau_01
    matrix[1, 0] *= tau_10
    matrix[1, 1] *= tau_11

    total = matrix.sum()
    if total > 0:
        matrix /= total
    return matrix


def _compute_hours_to_kickoff(date_str: str) -> float:
    """Return hours remaining from now (UTC) until kickoff."""
    try:
        clean = str(date_str).replace("T", " ")[:16]
        dt_utc = datetime.strptime(clean, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        delta = (dt_utc - datetime.now(timezone.utc)).total_seconds() / 3600.0
        return round(max(0.0, delta), 2)
    except Exception:
        return 0.0


class PreMatchBetPlayEngine:
    """Quantitative Pre-Match Inference & Value Engine tailored for BetPlay Colombia."""

    def __init__(
        self,
        bankroll: float = DEFAULT_BANKROLL_COP,
        alert_registry: Optional[AlertRegistry] = None,
        max_picks_per_match: int = 2,
    ) -> None:
        self.bankroll = bankroll
        self.registry = alert_registry or AlertRegistry()
        self.max_picks_per_match = max_picks_per_match

    def _estimate_goal_intensities(self, f: Dict[str, Any]) -> Tuple[float, float, str]:
        """Compute team-specific expected goals (lambda_home, lambda_away) from real stats or league priors."""
        league_exp_g = float(f.get("exp_goals", 2.50))
        league_home_base = league_exp_g * 0.56
        league_away_base = league_exp_g * 0.44

        pred = f.get("predictions_data") or {}
        if pred:
            # Extract real scoring/conceding averages from API-Football /predictions
            h_for = float(pred.get("home_goals_for_avg", league_home_base))
            h_ag = float(pred.get("home_goals_against_avg", league_away_base))
            a_for = float(pred.get("away_goals_for_avg", league_away_base))
            a_ag = float(pred.get("away_goals_against_avg", league_home_base))

            # Attack/defense strength blend with empirical Bayes shrinkage toward league mean
            raw_lh = 0.50 * ((h_for + a_ag) / 2.0) + 0.50 * league_home_base
            raw_la = 0.50 * ((a_for + h_ag) / 2.0) + 0.50 * league_away_base

            # Incorporate comparison percentages if provided (e.g., att_home vs att_away)
            att_h = float(pred.get("comp_att_home", 50.0))
            att_a = float(pred.get("comp_att_away", 50.0))
            att_tilt = np.clip((att_h - att_a) / 200.0, -0.22, 0.22)

            lh = float(np.clip(raw_lh * (1.0 + att_tilt), 0.45, 3.20))
            la = float(np.clip(raw_la * (1.0 - att_tilt), 0.35, 2.80))
            source_note = "Estadísticas reales de ataque/defensa y forma reciente"
            return lh, la, source_note

        # Fallback: league baseline + slight Elo differential
        elo_diff = float(f.get("home_elo", 1650.0)) - float(f.get("away_elo", 1640.0))
        elo_adj = np.clip(elo_diff / 800.0, -0.25, 0.25)
        lh = float(np.clip(league_home_base * (1.0 + elo_adj), 0.50, 3.00))
        la = float(np.clip(league_away_base * (1.0 - elo_adj), 0.40, 2.60))
        return lh, la, "Perfil histórico de liga"

    def evaluate_fixture(
        self,
        f: Dict[str, Any],
        use_dedup: bool = True,
    ) -> Tuple[PreMatchMatchSummary, List[PreMatchOpportunity]]:
        """Evaluate all core BetPlay pre-match markets for a single upcoming fixture."""
        fixture_id = str(f.get("fixture_id", "PRE"))
        league = f.get("league", "Liga")
        home = f.get("home_team", "Local")
        away = f.get("away_team", "Visitante")
        match_name = f"{home} vs {away}"
        match_date = f.get("date", "")
        kickoff_col = to_colombia_time(match_date)
        hours_left = _compute_hours_to_kickoff(match_date)

        lh, la, stats_note = self._estimate_goal_intensities(f)
        exp_total_g = lh + la
        exp_cards = float(f.get("exp_cards", 4.80))

        # Scoreline matrix probabilities
        mat = _dixon_coles_score_matrix(lh, la)
        p_home = float(np.tril(mat, k=-1).sum())
        p_draw = float(np.trace(mat))
        p_away = float(np.triu(mat, k=1).sum())

        # Blend 1X2 gently with API-Football prediction percentages if available
        pred = f.get("predictions_data") or {}
        if pred.get("pct_home") is not None and pred.get("pct_draw") is not None and pred.get("pct_away") is not None:
            api_h = float(pred["pct_home"]) / 100.0
            api_d = float(pred["pct_draw"]) / 100.0
            api_a = float(pred["pct_away"]) / 100.0
            if 0.95 <= (api_h + api_d + api_a) <= 1.05:
                p_home = 0.70 * p_home + 0.30 * api_h
                p_draw = 0.70 * p_draw + 0.30 * api_d
                p_away = 0.70 * p_away + 0.30 * api_a
                s = p_home + p_draw + p_away
                p_home, p_draw, p_away = p_home / s, p_draw / s, p_away / s

        p_1x = p_home + p_draw
        p_x2 = p_draw + p_away

        # Goals & BTTS probabilities from scoreline matrix
        max_g = mat.shape[0]
        goals_sum = np.add.outer(np.arange(max_g), np.arange(max_g))
        p_over15 = float(mat[goals_sum >= 2].sum())
        p_over25 = float(mat[goals_sum >= 3].sum())
        p_under25 = 1.0 - p_over25
        p_btts_yes = float(mat[1:, 1:].sum())
        p_btts_no = 1.0 - p_btts_yes

        # Cards Poisson probabilities
        p_over45_k = float(stats.poisson.sf(4, exp_cards))
        p_under45_k = 1.0 - p_over45_k

        # Real market odds dict (from API-Football /odds) or empty
        real_odds: Dict[str, float] = f.get("real_odds") or {}
        odds_source = f.get("odds_source", "REAL_API_ODDS" if real_odds else "BENCHMARK_ODDS")

        # Build candidate BetPlay markets (only evaluate markets where we have real odds,
        # plus Goals O/U 2.5 and Cards O/U 4.5 if real odds aren't returned for that league)
        candidates: List[Dict[str, Any]] = []

        def _add_cand(
            market: str,
            selection: str,
            betplay_path: str,
            odds_val: Optional[float],
            prob_val: float,
            rationale: str,
            group: str,
        ) -> None:
            if odds_val is None or odds_val <= 1.15:
                return
            candidates.append({
                "market": market,
                "selection": selection,
                "betplay_path": betplay_path,
                "odds": float(odds_val),
                "prob": float(np.clip(prob_val, 0.05, 0.95)),
                "rationale": rationale,
                "group": group,
            })

        # 1. Resultado Final (1X2) — solo con cuotas reales
        _add_cand(
            "Resultado Final (1X2)",
            f"Gana {home} (1)",
            f"Fútbol > {league} > {match_name} > Resultado del Partido",
            real_odds.get("odds_home"),
            p_home,
            f"Proyección de goles {home} ({lh:.2f}) vs {away} ({la:.2f}). {stats_note}.",
            "OUTCOME",
        )
        _add_cand(
            "Resultado Final (1X2)",
            "Empate (X)",
            f"Fútbol > {league} > {match_name} > Resultado del Partido",
            real_odds.get("odds_draw"),
            p_draw,
            f"Duelo parejo ({lh:.2f} vs {la:.2f} goles esperados). Cuota de empate con valor.",
            "OUTCOME",
        )
        _add_cand(
            "Resultado Final (1X2)",
            f"Gana {away} (2)",
            f"Fútbol > {league} > {match_name} > Resultado del Partido",
            real_odds.get("odds_away"),
            p_away,
            f"Ventaja visitante proyectada ({la:.2f} vs {lh:.2f} goles). {stats_note}.",
            "OUTCOME",
        )

        # 2. Doble Oportunidad (1X / X2) — muy líquida en BetPlay (mismo grupo OUTCOME que 1X2 para evitar duplicar riesgo)
        _add_cand(
            "Doble Oportunidad",
            f"{home} o Empate (1X)",
            f"Fútbol > {league} > {match_name} > Doble Oportunidad",
            real_odds.get("odds_1x"),
            p_1x,
            f"Probabilidad combinada local/empate de {p_1x * 100:.1f}%. Cobertura sólida en BetPlay.",
            "OUTCOME",
        )
        _add_cand(
            "Doble Oportunidad",
            f"Empate o {away} (X2)",
            f"Fútbol > {league} > {match_name} > Doble Oportunidad",
            real_odds.get("odds_x2"),
            p_x2,
            f"Probabilidad combinada empate/visitante de {p_x2 * 100:.1f}%. Valor en visitante sin caer.",
            "OUTCOME",
        )

        # 3. Total de Goles (Más/Menos 2.5 y Más 1.5) — SOLO con cuotas reales de mercado
        _add_cand(
            "Total de Goles",
            "Más de 2.5 Goles",
            f"Fútbol > {league} > {match_name} > Total de Goles",
            real_odds.get("odds_over25"),
            p_over25,
            f"Goles esperados: {exp_total_g:.2f} ({home} {lh:.2f} - {away} {la:.2f}). {stats_note}.",
            "GOALS",
        )
        under_rat = (
            f"Partido cerrado proyectado ({exp_total_g:.2f} goles esperados). {stats_note}."
            if exp_total_g < 2.45
            else f"Cuota sobrepagada para Menos de 2.5 ({exp_total_g:.2f} goles esperados, prob. modelo {p_under25*100:.1f}%). {stats_note}."
        )
        _add_cand(
            "Total de Goles",
            "Menos de 2.5 Goles",
            f"Fútbol > {league} > {match_name} > Total de Goles",
            real_odds.get("odds_under25"),
            p_under25,
            under_rat,
            "GOALS",
        )

        _add_cand(
            "Total de Goles",
            "Más de 1.5 Goles",
            f"Fútbol > {league} > {match_name} > Total de Goles",
            real_odds.get("odds_over15"),
            p_over15,
            f"Alta probabilidad de al menos 2 goles ({exp_total_g:.2f} esperados).",
            "GOALS",
        )

        # 4. Ambos Equipos Marcan (BTTS) — SOLO con cuotas reales
        _add_cand(
            "Ambos Equipos Marcan",
            "Ambos Marcan: SÍ",
            f"Fútbol > {league} > {match_name} > Ambos Equipos Marcan",
            real_odds.get("odds_btts_yes"),
            p_btts_yes,
            f"Ambos ataques activos ({lh:.2f} y {la:.2f} goles esperados). {stats_note}.",
            "BTTS",
        )
        _add_cand(
            "Ambos Equipos Marcan",
            "Ambos Marcan: NO",
            f"Fútbol > {league} > {match_name} > Ambos Equipos Marcan",
            real_odds.get("odds_btts_no"),
            p_btts_no,
            f"Alta probabilidad de al menos una portería en cero ({lh:.2f} vs {la:.2f}).",
            "BTTS",
        )

        # 5. Total de Tiros de Esquina (Córners 8.5 / 9.5 / 10.5) — SOLO con cuotas reales
        league_corners_base = float(f.get("exp_corners", 9.60))
        league_goals_base = float(f.get("exp_goals", 2.50))
        # Ajuste de córners por volumen ofensivo relativo y asimetría de ataque
        pace_ratio = np.clip(exp_total_g / max(1.80, league_goals_base), 0.82, 1.22)
        dominance_boost = 1.0 + min(0.08, abs(lh - la) * 0.05)
        exp_corners = float(np.clip(league_corners_base * (0.55 + 0.45 * pace_ratio) * dominance_boost, 7.20, 13.00))

        p_corners_o85 = float(stats.poisson.sf(8, exp_corners))
        p_corners_u85 = 1.0 - p_corners_o85
        p_corners_o95 = float(stats.poisson.sf(9, exp_corners))
        p_corners_u95 = 1.0 - p_corners_o95
        p_corners_o105 = float(stats.poisson.sf(10, exp_corners))
        p_corners_u105 = 1.0 - p_corners_o105

        corners_path = f"Fútbol > {league} > {match_name} > Tiros de Esquina"
        _add_cand(
            "Tiros de Esquina",
            "Más de 8.5 Tiros de Esquina",
            corners_path,
            real_odds.get("odds_corners_over85"),
            p_corners_o85,
            f"Proyección de {exp_corners:.1f} tiros de esquina totales (ritmo ofensivo en {league}).",
            "CORNERS",
        )
        _add_cand(
            "Tiros de Esquina",
            "Menos de 8.5 Tiros de Esquina",
            corners_path,
            real_odds.get("odds_corners_under85"),
            p_corners_u85,
            f"Proyección baja de {exp_corners:.1f} tiros de esquina totales.",
            "CORNERS",
        )
        _add_cand(
            "Tiros de Esquina",
            "Más de 9.5 Tiros de Esquina",
            corners_path,
            real_odds.get("odds_corners_over95"),
            p_corners_o95,
            f"Córners esperados: {exp_corners:.1f}. Alto volumen ofensivo y ataques por bandas.",
            "CORNERS",
        )
        _add_cand(
            "Tiros de Esquina",
            "Menos de 9.5 Tiros de Esquina",
            corners_path,
            real_odds.get("odds_corners_under95"),
            p_corners_u95,
            f"Córners esperados: {exp_corners:.1f}. Ritmo moderado y menor volumen por bandas.",
            "CORNERS",
        )
        _add_cand(
            "Tiros de Esquina",
            "Más de 10.5 Tiros de Esquina",
            corners_path,
            real_odds.get("odds_corners_over105"),
            p_corners_o105,
            f"Córners esperados: {exp_corners:.1f}. Alta proyección de llegadas y centros al área.",
            "CORNERS",
        )
        _add_cand(
            "Tiros de Esquina",
            "Menos de 10.5 Tiros de Esquina",
            corners_path,
            real_odds.get("odds_corners_under105"),
            p_corners_u105,
            f"Córners esperados: {exp_corners:.1f}. Línea alta de 10.5 difícil de superar.",
            "CORNERS",
        )

        # 6. Total de Tarjetas (3.5 / 4.5 / 5.5) — SOLO con cuotas reales de mercado
        p_over35_k = float(stats.poisson.sf(3, exp_cards))
        p_under35_k = 1.0 - p_over35_k
        p_over55_k = float(stats.poisson.sf(5, exp_cards))
        p_under55_k = 1.0 - p_over55_k

        cards_path = f"Fútbol > {league} > {match_name} > Tarjetas"
        _add_cand(
            "Total de Tarjetas",
            "Más de 3.5 Tarjetas",
            cards_path,
            real_odds.get("odds_over35_cards"),
            p_over35_k,
            f"Tarjetas esperadas: {exp_cards:.2f}. Línea 3.5 favorable en {league}.",
            "CARDS",
        )
        _add_cand(
            "Total de Tarjetas",
            "Menos de 3.5 Tarjetas",
            cards_path,
            real_odds.get("odds_under35_cards"),
            p_under35_k,
            f"Tarjetas esperadas: {exp_cards:.2f}. Partido limpio proyectado en {league}.",
            "CARDS",
        )
        _add_cand(
            "Total de Tarjetas",
            "Más de 4.5 Tarjetas",
            cards_path,
            real_odds.get("odds_over45_cards"),
            p_over45_k,
            f"Tarjetas esperadas: {exp_cards:.2f}. Alta intensidad disciplinaria en {league}.",
            "CARDS",
        )
        _add_cand(
            "Total de Tarjetas",
            "Menos de 4.5 Tarjetas",
            cards_path,
            real_odds.get("odds_under45_cards"),
            p_under45_k,
            f"Tarjetas esperadas: {exp_cards:.2f}. Tendencia limpia en {league}.",
            "CARDS",
        )
        _add_cand(
            "Total de Tarjetas",
            "Más de 5.5 Tarjetas",
            cards_path,
            real_odds.get("odds_over55_cards"),
            p_over55_k,
            f"Tarjetas esperadas: {exp_cards:.2f}. Duelo de alta fricción en {league}.",
            "CARDS",
        )
        _add_cand(
            "Total de Tarjetas",
            "Menos de 5.5 Tarjetas",
            cards_path,
            real_odds.get("odds_under55_cards"),
            p_under55_k,
            f"Tarjetas esperadas: {exp_cards:.2f}. Línea alta de 5.5 tarjetas.",
            "CARDS",
        )

        # Evaluate EV + Traffic Light across all candidates applying BetPlay/Kambi -3% margin adjustment
        betplay_odds_factor = 0.97
        validated: List[Tuple[float, str, PreMatchOpportunity]] = []
        for c in candidates:
            raw_odds = c["odds"]
            # Ajuste realista BetPlay/Kambi (-3%) sobre cuota internacional de referencia
            odds = round(max(1.05, raw_odds * betplay_odds_factor), 2)
            prob = c["prob"]
            ev = calculate_expected_value(prob, odds)

            # Único filtro técnico: EV entre 5% y 35%
            if ev < 0.05 or ev > 0.35:
                continue

            traffic = classify_confidence_traffic_light(prob, ev, odds)
            if traffic is None:
                continue

            # Dynamic Fractional Kelly (1/5 Kelly para Niveles 1 y 2; 1/10 Kelly para Nivel 3)
            b = odds - 1.0
            q = 1.0 - prob
            f_kelly = (b * prob - q) / b
            denom = float(traffic.get("kelly_fraction_denominator", 5.0))
            f_fractional = max(0.0, f_kelly / denom)
            cap_limit = DEFAULT_MAX_STAKE_COP if denom == 5.0 else min(DEFAULT_MAX_STAKE_COP, 25_000.0)
            raw_stake = min(self.bankroll * f_fractional, self.bankroll * 0.015, cap_limit)
            stake_cop = round_stake_cop(raw_stake, min_stake=1_000.0, max_stake=cap_limit)

            fair_odds = round(1.0 / max(0.001, prob), 2)
            min_odds = round(1.05 / max(0.001, prob), 2)
            stake_desc = "1/10 Kelly (Medio Stake)" if denom == 10.0 else "1/5 Kelly Normal"
            action_advice = f"ENTRAR solo si BetPlay paga >= `{min_odds:.2f}` ({stake_desc})"

            opp = PreMatchOpportunity(
                match_id=f"PRE_{fixture_id}",
                league=league,
                match=match_name,
                match_date=match_date,
                kickoff_col=kickoff_col,
                hours_to_kickoff=hours_left,
                market=c["market"],
                selection=c["selection"],
                betplay_path=c["betplay_path"],
                odds=round(odds, 2),
                fair_odds=fair_odds,
                min_acceptable_odds=min_odds,
                odds_source=odds_source,
                model_prob=round(prob, 4),
                expected_value=round(ev, 4),
                recommended_stake_cop=stake_cop,
                confidence_level=traffic["full_label"],
                confidence_badge=traffic["badge"],
                confidence_action=action_advice,
                stake_desc=stake_desc,
                rationale=c["rationale"],
                exp_home_goals=round(lh, 2),
                exp_away_goals=round(la, 2),
            )
            validated.append((ev, c["group"], opp))

        # Sort by EV descending and select up to max_picks_per_match from distinct market groups
        validated.sort(key=lambda x: x[0], reverse=True)
        final_opps: List[PreMatchOpportunity] = []
        used_groups = set()

        for _, grp, opp in validated:
            if len(final_opps) >= self.max_picks_per_match:
                break
            if grp in used_groups:
                continue

            if use_dedup:
                if not self.registry.can_dispatch_alert(
                    match_id=opp.match_id,
                    market=opp.market,
                    selection=opp.selection,
                    current_minute=0,
                    current_score="PRE",
                    cooldown_minutes=999,
                ):
                    continue
                self.registry.record_dispatched_alert(
                    match_id=opp.match_id,
                    market=opp.market,
                    selection=opp.selection,
                    minute=0,
                    score="PRE",
                )

            used_groups.add(grp)
            final_opps.append(opp)

        # Build human-readable top lean for the match summary table
        if final_opps:
            best = final_opps[0]
            top_lean = f"{best.confidence_badge} {best.selection} @ {best.odds:.2f} (+{best.expected_value * 100:.1f}% EV)"
        else:
            # Show strongest statistical lean even if no +EV edge over BetPlay odds
            leans = [
                (p_home, f"Local ({p_home*100:.0f}%)"),
                (p_away, f"Visitante ({p_away*100:.0f}%)"),
                (p_over25, f"+2.5 Goles ({p_over25*100:.0f}%)"),
                (p_under25, f"-2.5 Goles ({p_under25*100:.0f}%)"),
            ]
            leans.sort(key=lambda x: x[0], reverse=True)
            top_lean = f"Sin +EV claro | Tendencia: {leans[0][1]}"

        summary = PreMatchMatchSummary(
            match_id=fixture_id,
            league=league,
            match=match_name,
            kickoff_col=kickoff_col,
            hours_to_kickoff=hours_left,
            exp_home_goals=round(lh, 2),
            exp_away_goals=round(la, 2),
            prob_home=round(p_home, 3),
            prob_draw=round(p_draw, 3),
            prob_away=round(p_away, 3),
            prob_over25=round(p_over25, 3),
            prob_btts_yes=round(p_btts_yes, 3),
            exp_corners=round(exp_corners, 1),
            prob_corners_over95=round(p_corners_o95, 3),
            odds_source=odds_source,
            top_lean=top_lean,
            opportunities_count=len(final_opps),
        )

        return summary, final_opps
