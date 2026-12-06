"""Main Quantitative Engine & Orchestration CLI.

Modes of Operation:
1. --scan-prematch        : Scans pre-match fixtures for +EV value bets.
2. --live-monitor         : Real-time daemon monitoring in-play matches every 60s.
3. --simulate-live-session: Full end-to-end interactive demo session simulating live match flow.
4. --settle-bets          : Settles all pending paper bets and outputs the daily P&L summary.
5. --test-telegram        : Sends a test ping to Telegram to confirm bot credentials and daily P&L.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List
import pandas as pd
import requests
from scipy import stats

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DEFAULT_BANKROLL_COP, DEFAULT_MAX_STAKE_COP, format_cop, round_stake_cop, to_colombia_time
from src.features import FootballFeaturePipeline
from src.live_engine import LiveMatchState, LiveMomentumEngine, LiveValueOpportunity
from src.live_ingestor import LiveSportsIngestor
from src.models import MultiMarketEngine, extract_feature_matrix
from src.notifier import TelegramValueNotifier
from src.paper_trader import AlertRegistry, PaperTradingAuditor
from src.prematch_engine import PreMatchBetPlayEngine
from src.scanner import ValueBetScanner, calculate_expected_value, classify_confidence_traffic_light

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("football_quant.main")


def run_prematch_scanner(
    bankroll: float = DEFAULT_BANKROLL_COP,
    hours_ahead: int = 36,
    max_fixtures: int = 8,
    ingestor: LiveSportsIngestor | None = None,
    registry: AlertRegistry | None = None,
    notifier: TelegramValueNotifier | None = None,
    auditor: PaperTradingAuditor | None = None,
) -> int:
    """Scan upcoming scheduled fixtures (before kickoff) for BetPlay Colombia +EV opportunities."""
    print("\n" + "=" * 72)
    print("      ANALIZADOR CUANTITATIVO PRE-PARTIDO - BETPLAY COLOMBIA")
    print("=" * 72)

    ingestor = ingestor or LiveSportsIngestor()
    registry = registry or AlertRegistry()
    notifier = notifier or TelegramValueNotifier()
    auditor = auditor or PaperTradingAuditor()
    prematch_engine = PreMatchBetPlayEngine(bankroll=bankroll, alert_registry=registry)

    fixtures = ingestor.fetch_upcoming_prematch_fixtures(
        hours_ahead=hours_ahead,
        max_enrich=max_fixtures,
    )
    if not fixtures:
        print("\n" + "=" * 72)
        print("  [INFO] 0 alertas de valor pre-partido en este ciclo.")
        print(f"  API Daily Budget Status: {ingestor.budget.get_remaining_budget()} requests remaining today.")
        print("=" * 72 + "\n")
        return 0

    print(f"\nEvaluando mercados BetPlay (1X2, Doble Oportunidad, Goles, BTTS, Tiros de Esquina, Tarjetas) en {len(fixtures)} partidos:\n")

    found_opps = 0
    summaries = []

    for f in fixtures:
        summary, opps = prematch_engine.evaluate_fixture(f, use_dedup=True)
        summaries.append(summary)

        print(
            f"  * [{summary.league}] {summary.match}\n"
            f"      Hora COL: {summary.kickoff_col} (en {summary.hours_to_kickoff:.1f}h) | "
            f"xG: {summary.exp_home_goals:.2f}-{summary.exp_away_goals:.2f} | "
            f"1X2: {summary.prob_home*100:.0f}% / {summary.prob_draw*100:.0f}% / {summary.prob_away*100:.0f}% | "
            f"+2.5G: {summary.prob_over25*100:.0f}% | BTTS: {summary.prob_btts_yes*100:.0f}% | "
            f"xCórners: {summary.exp_corners:.1f} (+9.5C: {summary.prob_corners_over95*100:.0f}%) [{summary.odds_source}]\n"
            f"      Lectura BetPlay: {summary.top_lean}"
        )

        for opp in opps:
            found_opps += 1
            notifier.send_prematch_alert(
                match=opp.match,
                league=opp.league,
                match_date=opp.match_date,
                market=opp.market,
                selection=opp.selection,
                odds=opp.odds,
                model_prob=opp.model_prob,
                ev=opp.expected_value,
                stake_usd=float(opp.recommended_stake_cop),
                rationale=opp.rationale,
                confidence_level=opp.confidence_level,
                confidence_action=opp.confidence_action,
                betplay_path=opp.betplay_path,
                odds_source=opp.odds_source,
                hours_to_kickoff=opp.hours_to_kickoff,
            )
            auditor.log_bet(
                match_id=opp.match_id,
                match_name=opp.match,
                minute=0,
                score="PRE",
                market=opp.market,
                selection=opp.selection,
                odds=opp.odds,
                model_prob=opp.model_prob,
                ev=opp.expected_value,
                stake_usd=float(opp.recommended_stake_cop),
            )

    print("\n" + "=" * 72)
    if found_opps == 0:
        print("  [INFO] 0 alertas de valor pre-partido nuevas en este ciclo.")
    else:
        print(f"  [COMPLETED] Escaneo Pre-Partido BetPlay finalizado. Alertas +EV enviadas: {found_opps}")
    print(f"  API Daily Budget Status: {ingestor.budget.get_remaining_budget()} requests remaining today.")
    print("=" * 72 + "\n")
    return found_opps


def run_live_monitor(
    bankroll: float = DEFAULT_BANKROLL_COP,
    include_prematch: bool = True,
    hours_ahead: int = 36,
) -> None:
    """Unified Smart-Polling daemon: evaluates Pre-Match BetPlay fixtures + In-Play Live matches."""
    print("\n" + "=" * 72)
    print("   MONITOR CUANTITATIVO UNIFICADO: PRE-PARTIDO BETPLAY + EN VIVO")
    print("=" * 72)
    print("Esquema Inteligente (Ahorro de Cuota API):")
    if include_prematch:
        print(f"  * Pre-Partido BetPlay        : Escaneo al iniciar y cada 2 horas (ventana {hours_ahead}h).")
    else:
        print("  * Pre-Partido BetPlay        : Desactivado (--no-prematch).")
    print("  * En Vivo (2do tiempo activo): Escaneo cada 360s (6 min).")
    print("  * En Vivo (1er tiempo/Idle)  : Escaneo cada 600s (10 min).")
    print("  * Presiona Ctrl+C para detener de forma segura.\n")

    ingestor = LiveSportsIngestor()
    registry = AlertRegistry()
    engine = LiveMomentumEngine(bankroll=bankroll, alert_registry=registry)
    notifier = TelegramValueNotifier()
    auditor = PaperTradingAuditor()

    last_prematch_ts = 0.0
    prematch_interval_sec = 7200.0  # Re-scan upcoming BetPlay fixtures every 2 hours

    try:
        while True:
            # 1. Pre-Match BetPlay Analysis (on startup and every 2 hours)
            now_ts = time.time()
            if include_prematch and (now_ts - last_prematch_ts) >= prematch_interval_sec:
                run_prematch_scanner(
                    bankroll=bankroll,
                    hours_ahead=hours_ahead,
                    max_fixtures=6,
                    ingestor=ingestor,
                    registry=registry,
                    notifier=notifier,
                    auditor=auditor,
                )
                last_prematch_ts = time.time()

            # 2. Live In-Play Monitoring
            live_states = ingestor.scan_live_now()
            alerts_in_round = 0
            for state in live_states:
                opps = engine.evaluate_live_match(state)
                for opp in opps:
                    notifier.send_alert(opp)
                    alerts_in_round += 1
                    auditor.log_bet(
                        match_id=opp.match_id,
                        match_name=opp.match,
                        minute=opp.minute,
                        score=opp.current_score,
                        market=opp.market,
                        selection=opp.selection,
                        odds=opp.live_odds,
                        model_prob=opp.model_prob,
                        ev=opp.expected_value,
                        stake_usd=float(opp.recommended_stake_cop),
                    )

            if alerts_in_round == 0:
                print("\n[INFO] 0 alertas de valor en vivo en este ciclo. Esperando siguiente escaneo...")

            interval = ingestor.get_smart_poll_interval()
            mins = interval // 60
            if ingestor.has_second_half_active:
                print(f"\n[SMART POLLING] Partidos en 2do tiempo detectados. Próximo escaneo en {interval}s ({mins} min).")
            else:
                print(f"\n[SMART POLLING] Sin partidos en 2do tiempo (ahorro de cuota). Próximo escaneo en {interval}s ({mins} min).")
            print(f"[BUDGET] Peticiones API restantes hoy: {ingestor.budget.get_remaining_budget()} / 95\n")
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n[STOPPED] Monitor unificado detenido por el usuario.")



def run_scan_live_now(bankroll: float = DEFAULT_BANKROLL_COP) -> None:
    """One-shot scan of in-play matches globally & across Americas to conserve API quota."""
    ingestor = LiveSportsIngestor()
    registry = AlertRegistry()
    engine = LiveMomentumEngine(bankroll=bankroll, alert_registry=registry)
    notifier = TelegramValueNotifier()
    auditor = PaperTradingAuditor()

    live_states = ingestor.scan_live_now()
    alerts_found = 0

    if not live_states:
        print("\n" + "=" * 65)
        print("  [INFO] 0 alertas de valor en este ciclo. Esperando siguiente escaneo...")
        print(f"  API Daily Budget Status: {ingestor.budget.get_remaining_budget()} requests remaining today.")
        print("=" * 65 + "\n")
        return

    print(f"\nEvaluating in-play quantitative momentum across {len(live_states)} candidate fixtures...")
    for state in live_states:
        lpi = engine.calculate_live_pressure_index(state)
        opps = engine.evaluate_live_match(state)

        dang_rate = (state.home_dangerous_attacks + state.away_dangerous_attacks) / max(1, state.minute)
        print(f"  * {state.home_team} {state.score_home}-{state.score_away} {state.away_team} "
              f"| Min: {state.minute}' | LPI: {lpi:.2f} (damped) | DangAtt/min: {dang_rate:.2f} | SOT: {state.home_sot+state.away_sot} | [{state.odds_source}]")

        for opp in opps:
            notifier.send_alert(opp)
            alerts_found += 1
            auditor.log_bet(
                match_id=opp.match_id,
                match_name=opp.match,
                minute=opp.minute,
                score=opp.current_score,
                market=opp.market,
                selection=opp.selection,
                odds=opp.live_odds,
                model_prob=opp.model_prob,
                ev=opp.expected_value,
                stake_usd=float(opp.recommended_stake_cop),
            )

    print("\n" + "=" * 65)
    if alerts_found == 0:
        print("  [INFO] 0 alertas de valor en este ciclo. Esperando siguiente escaneo...")
    else:
        print(f"  [COMPLETED] Live scan finished. Total +EV Alerts Dispatched: {alerts_found}")
    print(f"  API Daily Budget Status: {ingestor.budget.get_remaining_budget()} requests remaining today.")
    print("=" * 65 + "\n")


def run_simulate_live_session(bankroll: float = 1_000.0) -> None:
    """Full End-to-End demonstration simulating a live Saturday matchday."""
    print("\n" + "=" * 65)
    print("       STARTING SIMULATED LIVE IN-PLAY SATURDAY SESSION      ")
    print("=" * 65)
    print("Simulating in-play stream across 2nd half (Minutes 58' to 74')...")
    print("Applied: Damped LPI (max 1.45), Effective Time Decay (0.82), SQLite Deduplication & Cooldown.\n")

    ingestor = LiveSportsIngestor()
    # Reset alert registry for clean demo run if desired or retain history
    registry = AlertRegistry()
    engine = LiveMomentumEngine(bankroll=bankroll, alert_registry=registry)
    notifier = TelegramValueNotifier()
    auditor = PaperTradingAuditor()

    alerts_triggered = 0

    for tick, live_states in enumerate(ingestor.generate_demo_live_stream(step_minutes=[58, 64, 69, 74])):
        minute = live_states[0].minute
        print(f"\n>>> [MATCH CLOCK: {minute}'] In-play telemetric stream for {len(live_states)} concurrent fixtures...")

        for state in live_states:
            lpi = engine.calculate_live_pressure_index(state)
            opps = engine.evaluate_live_match(state)

            dang_rate = (state.home_dangerous_attacks + state.away_dangerous_attacks) / max(1, state.minute)
            print(f"  * {state.home_team} {state.score_home}-{state.score_away} {state.away_team} "
                  f"| Min: {state.minute}' | LPI: {lpi:.2f} (damped) | DangAtt/min: {dang_rate:.2f} | SOT: {state.home_sot+state.away_sot}")

            for opp in opps:
                # Dispatch alert
                notifier.send_alert(opp)
                alerts_triggered += 1

                # Log trade in SQLite paper trading auditor
                auditor.log_bet(
                    match_id=opp.match_id,
                    match_name=opp.match,
                    minute=opp.minute,
                    score=opp.current_score,
                    market=opp.market,
                    selection=opp.selection,
                    odds=opp.live_odds,
                    model_prob=opp.model_prob,
                    ev=opp.expected_value,
                    stake_usd=opp.recommended_stake_usd,
                )

        time.sleep(1.0)

    print("\n" + "=" * 65)
    print(f"  [COMPLETED] Live simulation session finished.")
    print(f"  Total High-Value In-Play Alerts Dispatched (Filtered & Deduplicated): {alerts_triggered}")
    print("=" * 65 + "\n")

    # Show paper trading summary
    summary = auditor.get_performance_summary()
    print(">>> Paper Trading Database Audit (data/quant_paper_trading.db):")
    for k, v in summary.items():
        print(f"    {k:<28}: {v}")
    print("=" * 65 + "\n")


def run_settle_bets() -> None:
    """Settle all PENDING paper trades and output P&L report."""
    print("\n" + "=" * 65)
    print("            SETTLING PENDING QUANT PAPER TRADES              ")
    print("=" * 65)
    auditor = PaperTradingAuditor()
    settle_res = auditor.settle_bets()

    print(f"Settled {settle_res['settled_count']} pending trades.")
    print(f"Session Net P&L: {settle_res['total_pnl']:+.2f} USD\n")

    summary = auditor.get_performance_summary()
    print("Cumulative Paper Trading Summary:")
    for k, v in summary.items():
        print(f"  {k:<28}: {v}")
    print("=" * 65 + "\n")


def run_test_telegram() -> None:
    """Send test ping to Telegram bot and verify communication."""
    print("\n" + "=" * 65)
    print("             TESTING TELEGRAM BOT CONNECTION                 ")
    print("=" * 65)

    notifier = TelegramValueNotifier()
    auditor = PaperTradingAuditor()
    summary = auditor.get_performance_summary()

    pnl_str = summary.get("Total P&L", format_cop(summary.get("Total P&L ($)", 0.0), show_sign=True))
    test_msg = (
        "🔥 *MOTOR CUANTITATIVO DE APUESTAS - TELEGRAM ACTIVO* 🔥\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "📡 *Estado:* Conectado y Monitoreando en Tiempo Real\n"
        "🇨🇴 *Huso Horario:* Hora Colombia (Bogotá UTC-5)\n"
        "🎰 *Casas Adaptadas:* BetPlay / Rushbet\n"
        f"💵 *Banca Base:* `{format_cop(DEFAULT_BANKROLL_COP)}`\n"
        f"🛡 *Tope por Apuesta:* `{format_cop(DEFAULT_MAX_STAKE_COP)}`\n"
        f"📊 *Operaciones Registradas:* `{summary['Total Trades Recorded']}`\n"
        f"💰 *Balance Acumulado (P&L):* `{pnl_str}`\n"
        f"🎯 *Tasa de Acierto (Win Rate):* `{summary['Win Rate (%)']:.1f}%`\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    )

    if not notifier.is_configured():
        print("[!] Telegram credentials are NOT configured in .env file.")
        print("    Please set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env.")
        print("\nSimulated Telegram message content:")
        print(test_msg)
        return

    telegram_url = f"https://api.telegram.org/bot{notifier.bot_token}/sendMessage"
    payload = {
        "chat_id": notifier.chat_id,
        "text": test_msg,
        "parse_mode": "Markdown",
    }

    try:
        resp = requests.post(telegram_url, json=payload, timeout=6)
        resp.raise_for_status()
        print("[+] SUCCESS! Telegram status ping delivered to your device.")

        # Also dispatch a sample Live Alert Card demonstrating the Confidence Traffic Light
        demo_opportunity = LiveValueOpportunity(
            match_id="DEMO_TEST",
            minute=66,
            match="Millonarios vs Santa Fe",
            league="Liga BetPlay Colombia",
            current_score="1-1",
            market="Total Goles en Vivo",
            selection="Más de 0.5 Goles Restantes (Total Goles: Más de 2.5)",
            exact_bet_advice="Entrar a: Más de 2.5 Goles Totales",
            live_odds=2.15,
            min_acceptable_odds=1.85,
            model_prob=0.585,
            expected_value=0.145,
            recommended_stake_cop=32_000,
            pressure_index=1.28,
            total_sot=10,
            total_corners=9,
            rationale="Clásico de alta presión ofensiva (LPI 1.28). Ataques peligrosos constantes en segundo tiempo.",
            odds_source="REAL_API_ODDS",
            confidence_level="🟢 *NIVEL 1: ALTA PROBABILIDAD* _(Mayor frecuencia, menor volatilidad)_",
            confidence_badge="🟢",
            confidence_action="ENTRAR solo si BetPlay/Rushbet paga >= `1.85` (1/5 Kelly Normal)",
            match_date=datetime.now(timezone.utc).isoformat(),
        )
        notifier.send_alert(demo_opportunity)
        print("[+] SUCCESS! Sample card with Confidence Traffic Light dispatched to Telegram.")
    except Exception as exc:
        print(f"[ERROR] Failed to send Telegram message: {exc}")
    print("=" * 65 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantitative Football Predictive & In-Play Value Betting Engine (Colombia COP)."
    )
    parser.add_argument(
        "--scan-prematch", action="store_true", help="Analyze upcoming scheduled matches before kickoff for BetPlay +EV bets."
    )
    parser.add_argument(
        "--scan-live-now", action="store_true", help="Run a single-pass real-time scan of live fixtures."
    )
    parser.add_argument(
        "--live-monitor", action="store_true", help="Run unified daemon: Pre-Match BetPlay analysis + Live In-Play monitoring."
    )
    parser.add_argument(
        "--no-prematch", action="store_true", help="Disable automatic Pre-Match scans inside --live-monitor."
    )
    parser.add_argument(
        "--hours", type=int, default=36, help="Lookahead window in hours for pre-match analysis (default: 36)."
    )
    parser.add_argument(
        "--max-prematch", type=int, default=8, help="Max upcoming fixtures to enrich with real stats/odds per pre-match scan (default: 8)."
    )
    parser.add_argument(
        "--simulate-live-session", action="store_true", help="Run simulated live match session."
    )
    parser.add_argument(
        "--settle-bets", action="store_true", help="Settle all pending paper bets and output P&L."
    )
    parser.add_argument(
        "--test-telegram", action="store_true", help="Send test message to Telegram bot and show P&L."
    )
    parser.add_argument(
        "--bankroll", type=float, default=DEFAULT_BANKROLL_COP, help=f"Initial bankroll in COP (default: {format_cop(DEFAULT_BANKROLL_COP)})."
    )

    args = parser.parse_args()

    if args.scan_prematch:
        run_prematch_scanner(
            bankroll=args.bankroll,
            hours_ahead=args.hours,
            max_fixtures=args.max_prematch,
        )
    elif args.scan_live_now:
        run_scan_live_now(bankroll=args.bankroll)
    elif args.live_monitor:
        run_live_monitor(
            bankroll=args.bankroll,
            include_prematch=not args.no_prematch,
            hours_ahead=args.hours,
        )
    elif args.simulate_live_session:
        run_simulate_live_session(bankroll=args.bankroll)
    elif args.settle_bets:
        run_settle_bets()
    elif args.test_telegram:
        run_test_telegram()
    else:
        run_simulate_live_session(bankroll=args.bankroll)



if __name__ == "__main__":
    main()
