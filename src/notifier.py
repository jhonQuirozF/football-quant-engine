"""Telegram Real-Time Value Bet Alert Notifier.

Dispatches formatted Markdown alert cards to a designated Telegram channel or bot.
Falls back to high-visibility terminal formatting if credentials are not configured in .env.
Safely handles Windows cp1252 stdout encodings.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional

# Reconfigure stdout for UTF-8 on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

from datetime import datetime, timezone, timedelta
import requests

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import format_cop, to_colombia_time
from src.live_engine import LiveValueOpportunity
from src.scanner import classify_confidence_traffic_light

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("football_quant.notifier")


class TelegramValueNotifier:
    """Dispatches quantitative value alerts to Telegram and terminal in Spanish."""

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
    ) -> None:
        self.bot_token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID", "")

    def is_configured(self) -> bool:
        return bool(self.bot_token and self.chat_id and len(self.bot_token) > 15)

    @staticmethod
    def format_telegram_card(alert: LiveValueOpportunity) -> str:
        """Construct the standardized live in-play card in 100% clear Spanish for Telegram."""
        cuota_tipo = "Cuota Real (Bookmaker)" if alert.odds_source == "REAL_API_ODDS" else "Cuota Estimada (Benchmark)"
        apuesta_txt = alert.exact_bet_advice if alert.exact_bet_advice else alert.selection
        stake_val = getattr(alert, "recommended_stake_cop", alert.recommended_stake_usd)
        stake_display = format_cop(stake_val)
        fecha_hora = to_colombia_time(getattr(alert, "match_date", None))

        # Semáforo de Confianza institucional
        traffic_level = getattr(alert, "confidence_level", None)
        if not traffic_level:
            traffic = classify_confidence_traffic_light(alert.model_prob, alert.expected_value, alert.live_odds)
            traffic_level = traffic["full_label"] if traffic else "🟢 *NIVEL 1: ALTA PROBABILIDAD* _(Mayor frecuencia, menor volatilidad)_"

        action_txt = getattr(alert, "confidence_action", None)
        if not action_txt:
            action_txt = f"ENTRAR solo si BetPlay/Rushbet paga >= `{alert.min_acceptable_odds:.2f}`"
        elif not action_txt.startswith("`") and not "`" in action_txt and f"{alert.min_acceptable_odds:.2f}" in action_txt:
            action_txt = action_txt.replace(f"{alert.min_acceptable_odds:.2f}", f"`{alert.min_acceptable_odds:.2f}`")

        is_half_stake = ("1/10" in action_txt) or (getattr(alert, "confidence_badge", "") == "🔴")
        stake_desc = "1/10 Kelly (Medio Stake)" if is_half_stake else "1/5 Kelly Capped"

        card = (
            f"🔥 *ALERTA DE VALOR EN VIVO (+EV)* | ⏱ *Minuto: {alert.minute}'*\n"
            f"{traffic_level}\n"
            f"✅ *Acción:* {action_txt}\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"🏆 *Liga:* `{alert.league}`\n"
            f"⚽ *Partido:* *{alert.match}* `({alert.current_score})`\n"
            f"📅 *Fecha y Hora:* `{fecha_hora}`\n"
            f"📊 *Presión en Cancha (LPI):* `{alert.pressure_index:.2f}` (Tiros al arco: `{alert.total_sot}` | Córners: `{alert.total_corners}`)\n"
            "────────────────────────────\n"
            f"🎯 *Apuesta Exacta:*\n"
            f"👉 *{apuesta_txt}*\n"
            f"💰 *Cuota Actual:* `{alert.live_odds:.2f}` `[{cuota_tipo}]`\n"
            f"🛑 *Cuota Mínima para Entrar:* `{alert.min_acceptable_odds:.2f}` _(No apostar si paga menos de esto)_\n"
            "────────────────────────────\n"
            f"🧠 *Probabilidad del Modelo:* `{alert.model_prob * 100:.1f}%`  |  *Ventaja (+EV):* `+{alert.expected_value * 100:.1f}%`\n"
            f"💵 *Inversión Sugerida (Stake):* *{stake_display}* _({stake_desc})_\n"
            f"📝 *Análisis:* _{alert.rationale}_\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        )
        return card

    @staticmethod
    def format_console_card(alert: LiveValueOpportunity) -> str:
        """Construct safe ASCII alert box in Spanish for terminal."""
        cuota_tipo = "Cuota Real" if alert.odds_source == "REAL_API_ODDS" else "Cuota Estimada"
        apuesta_txt = alert.exact_bet_advice if alert.exact_bet_advice else alert.selection
        stake_val = getattr(alert, "recommended_stake_cop", alert.recommended_stake_usd)
        stake_display = format_cop(stake_val)
        fecha_hora = to_colombia_time(getattr(alert, "match_date", None))

        # Semáforo de Confianza
        traffic_level = getattr(alert, "confidence_level", "").replace("*", "")
        if not traffic_level:
            traffic = classify_confidence_traffic_light(alert.model_prob, alert.expected_value, alert.live_odds)
            traffic_level = traffic["console_label"] if traffic else "🟢 NIVEL 1: ALTA PROBABILIDAD (Mayor frecuencia, menor volatilidad)"

        action_txt = getattr(alert, "confidence_action", f"ENTRAR solo si BetPlay/Rushbet paga >= {alert.min_acceptable_odds:.2f}").replace("`", "")
        is_half_stake = ("1/10" in action_txt) or (getattr(alert, "confidence_badge", "") == "🔴")
        stake_desc = "1/10 Kelly (Medio Stake)" if is_half_stake else "1/5 Kelly Capped"

        sep = "=" * 58
        dash = "-" * 58
        lines = [
            "",
            sep,
            f"  [+] ALERTA DE VALOR EN VIVO (+EV) | MINUTO: {alert.minute}'",
            f"  {traffic_level}",
            f"  Accion: {action_txt}",
            sep,
            f"  Liga               : {alert.league}",
            f"  Partido            : {alert.match}",
            f"  Fecha y Hora       : {fecha_hora}",
            f"  Marcador           : {alert.current_score}",
            f"  Presion en Cancha  : LPI {alert.pressure_index:.2f} (SOT: {alert.total_sot} | Corn: {alert.total_corners})",
            dash,
            f"  Mercado            : {alert.market}",
            f"  Apuesta Exacta     : {apuesta_txt}",
            f"  Cuota Actual       : {alert.live_odds:.2f} [{cuota_tipo}]",
            f"  Cuota Minima       : {alert.min_acceptable_odds:.2f} (No entrar por debajo)",
            dash,
            f"  Probabilidad Modelo: {alert.model_prob * 100:.1f}%",
            f"  Ventaja (+EV)      : +{alert.expected_value * 100:.1f}%",
            f"  Inversion Sugerida : {stake_display} ({stake_desc})",
            f"  Analisis Cuant.    : {alert.rationale}",
            sep,
            ""
        ]
        return "\n".join(lines)

    def send_alert(self, alert: LiveValueOpportunity) -> bool:
        """Send the alert card via Telegram or output to stdout."""
        print(self.format_console_card(alert))

        if not self.is_configured():
            return False

        telegram_url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": self.format_telegram_card(alert),
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        }

        try:
            resp = requests.post(telegram_url, json=payload, timeout=5)
            resp.raise_for_status()
            logger.info("Successfully dispatched Telegram alert for %s", alert.match)
            return True
        except Exception as exc:
            logger.warning("Failed to dispatch Telegram message: %s", exc)
            return False

    @staticmethod
    def format_prematch_telegram_card(
        match: str,
        league: str,
        match_date: str,
        market: str,
        selection: str,
        odds: float,
        model_prob: float,
        ev: float,
        stake_usd: float,
        rationale: str,
        confidence_level: Optional[str] = None,
        confidence_action: Optional[str] = None,
        betplay_path: Optional[str] = None,
        odds_source: str = "REAL_API_ODDS",
        hours_to_kickoff: Optional[float] = None,
    ) -> str:
        """Construct the standardized pre-match card in Telegram Markdown format tailored for BetPlay Colombia."""
        fair_odds = 1.0 / max(0.001, model_prob)
        min_odds = round(1.05 / max(0.001, model_prob), 2)
        hora_col = to_colombia_time(match_date)
        cuota_tipo = "Cuota Real Mercado" if odds_source == "REAL_API_ODDS" else "Cuota Estimada"

        if not confidence_level:
            traffic = classify_confidence_traffic_light(model_prob, ev, odds)
            confidence_level = traffic["full_label"] if traffic else "🟢 *NIVEL 1: ALTA PROBABILIDAD* _(Mayor frecuencia, menor volatilidad)_"

        if not confidence_action:
            confidence_action = f"ENTRAR solo si BetPlay paga >= `{min_odds:.2f}`"
        elif not confidence_action.startswith("`") and "`" not in confidence_action and f"{min_odds:.2f}" in confidence_action:
            confidence_action = confidence_action.replace(f"{min_odds:.2f}", f"`{min_odds:.2f}`")

        is_half_stake = ("1/10" in confidence_action) or ("🔴" in confidence_level)
        stake_desc = "1/10 Kelly (Medio Stake)" if is_half_stake else "1/5 Kelly Normal"

        countdown_line = ""
        if hours_to_kickoff is not None and hours_to_kickoff > 0:
            hrs = int(hours_to_kickoff)
            mins = int(round((hours_to_kickoff - hrs) * 60))
            countdown_line = f"⏳ *Inicia en:* `{hrs}h {mins}m`\n"

        ruta_line = f"🎰 *Ruta BetPlay:* `{betplay_path}`\n" if betplay_path else ""

        card = (
            "🎯 *ALERTA PRE-PARTIDO BETPLAY (+EV)* 🎯\n"
            f"{confidence_level}\n"
            f"✅ *Acción:* {confidence_action}\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"🏆 *Liga:* `{league}`\n"
            f"⚽ *Partido:* *{match}*\n"
            f"📅 *Fecha y Hora COL:* `{hora_col}`\n"
            f"{countdown_line}"
            f"{ruta_line}"
            "────────────────────────────\n"
            f"🎯 *Apuesta Exacta en BetPlay:*\n"
            f"👉 *{selection}* _({market})_\n"
            f"💰 *Cuota Referencia:* `{odds:.2f}` `[{cuota_tipo}]`\n"
            f"🛡 *Cuota Justa del Modelo:* `{fair_odds:.2f}`\n"
            f"🛑 *Cuota Mínima en BetPlay:* `{min_odds:.2f}` _(No apostar si BetPlay paga menos)_\n"
            "────────────────────────────\n"
            f"🧠 *Probabilidad del Modelo:* `{model_prob * 100:.1f}%`  |  *Ventaja (+EV):* `+{ev * 100:.1f}%`\n"
            f"💵 *Inversión Sugerida (Stake):* *{format_cop(stake_usd)}* _({stake_desc})_\n"
            f"📝 *Análisis:* _{rationale}_\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        )
        return card

    @staticmethod
    def format_prematch_console_card(
        match: str,
        league: str,
        match_date: str,
        market: str,
        selection: str,
        odds: float,
        model_prob: float,
        ev: float,
        stake_usd: float,
        rationale: str,
        confidence_level: Optional[str] = None,
        confidence_action: Optional[str] = None,
        betplay_path: Optional[str] = None,
        odds_source: str = "REAL_API_ODDS",
        hours_to_kickoff: Optional[float] = None,
    ) -> str:
        """Construct safe ASCII-compatible pre-match alert box for terminal in Spanish."""
        hora_col = to_colombia_time(match_date)
        fair_odds = 1.0 / max(0.001, model_prob)
        min_odds = round(1.05 / max(0.001, model_prob), 2)
        cuota_tipo = "Cuota Real" if odds_source == "REAL_API_ODDS" else "Cuota Estimada"

        if not confidence_level:
            traffic = classify_confidence_traffic_light(model_prob, ev, odds)
            confidence_level = traffic["console_label"] if traffic else "🟢 NIVEL 1: ALTA PROBABILIDAD"
        else:
            confidence_level = confidence_level.replace("*", "")

        if not confidence_action:
            confidence_action = f"ENTRAR solo si BetPlay paga >= {min_odds:.2f}"
        else:
            confidence_action = confidence_action.replace("`", "")

        is_half_stake = ("1/10" in confidence_action) or ("🔴" in confidence_level)
        stake_desc = "1/10 Kelly (Medio Stake)" if is_half_stake else "1/5 Kelly Normal"

        sep = "=" * 62
        dash = "-" * 62
        lines = [
            "",
            sep,
            "  [+] ALERTA PRE-PARTIDO BETPLAY (+EV)",
            f"  {confidence_level}",
            f"  Accion: {confidence_action}",
            sep,
            f"  Liga               : {league}",
            f"  Partido            : {match}",
            f"  Fecha y Hora COL   : {hora_col}",
        ]
        if hours_to_kickoff is not None and hours_to_kickoff > 0:
            hrs = int(hours_to_kickoff)
            mins = int(round((hours_to_kickoff - hrs) * 60))
            lines.append(f"  Inicia en          : {hrs}h {mins}m")
        if betplay_path:
            lines.append(f"  Ruta BetPlay       : {betplay_path}")
        lines.extend([
            dash,
            f"  Mercado            : {market}",
            f"  Apuesta Exacta     : {selection}",
            f"  Cuota Referencia   : {odds:.2f} [{cuota_tipo}]",
            f"  Cuota Justa Modelo : {fair_odds:.2f}",
            f"  Cuota Minima BetPl : {min_odds:.2f} (No entrar por debajo)",
            dash,
            f"  Probabilidad Modelo: {model_prob * 100:.1f}%",
            f"  Ventaja (+EV)      : +{ev * 100:.1f}%",
            f"  Inversion Sugerida : {format_cop(stake_usd)} ({stake_desc})",
            f"  Analisis Cuant.    : {rationale}",
            sep,
            "",
        ])
        return "\n".join(lines)

    def send_prematch_alert(
        self,
        match: str,
        league: str,
        match_date: str,
        market: str,
        selection: str,
        odds: float,
        model_prob: float,
        ev: float,
        stake_usd: float,
        rationale: str,
        confidence_level: Optional[str] = None,
        confidence_action: Optional[str] = None,
        betplay_path: Optional[str] = None,
        odds_source: str = "REAL_API_ODDS",
        hours_to_kickoff: Optional[float] = None,
    ) -> bool:
        """Send pre-match BetPlay alert via console and Telegram."""
        print(self.format_prematch_console_card(
            match=match,
            league=league,
            match_date=match_date,
            market=market,
            selection=selection,
            odds=odds,
            model_prob=model_prob,
            ev=ev,
            stake_usd=stake_usd,
            rationale=rationale,
            confidence_level=confidence_level,
            confidence_action=confidence_action,
            betplay_path=betplay_path,
            odds_source=odds_source,
            hours_to_kickoff=hours_to_kickoff,
        ))

        if not self.is_configured():
            return False

        telegram_url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": self.format_prematch_telegram_card(
                match=match,
                league=league,
                match_date=match_date,
                market=market,
                selection=selection,
                odds=odds,
                model_prob=model_prob,
                ev=ev,
                stake_usd=stake_usd,
                rationale=rationale,
                confidence_level=confidence_level,
                confidence_action=confidence_action,
                betplay_path=betplay_path,
                odds_source=odds_source,
                hours_to_kickoff=hours_to_kickoff,
            ),
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        }

        try:
            resp = requests.post(telegram_url, json=payload, timeout=5)
            resp.raise_for_status()
            logger.info("Successfully dispatched Telegram Pre-Match alert for %s", match)
            return True
        except Exception as exc:
            logger.warning("Failed to dispatch Telegram message: %s", exc)
            return False



if __name__ == "__main__":
    notifier = TelegramValueNotifier()
    sample_alert = LiveValueOpportunity(
        match_id="TEST_001",
        minute=66,
        match="Flamengo vs Palmeiras",
        league="Brasileirão Serie A",
        current_score="1-1",
        market="Total Goles en Vivo",
        selection="Más de 0.5 Goles Restantes (Total Goles: Más de 2.5)",
        exact_bet_advice="Entrar a: Más de 2.5 Goles Totales",
        live_odds=2.45,
        min_acceptable_odds=2.15,
        model_prob=0.485,
        expected_value=0.188,
        recommended_stake_usd=12.0,
        pressure_index=1.22,
        total_sot=9,
        total_corners=10,
        rationale="Presión ofensiva alta (LPI 1.22). Urgencia de victoria con Palmeiras empatando de visita.",
        odds_source="REAL_API_ODDS",
    )
    notifier.send_alert(sample_alert)
