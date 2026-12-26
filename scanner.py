"""Read-only async Solana Memecoin Scanner & Paper-Trade Telegram Bot.

Pipeline:
  DexScreener latest Solana profiles (60 req/min limiter)
    -> DexScreener token pairs
    -> RugCheck full report (fail-closed)
    -> Gemini structured Pydantic scorer (alert only if conviction_score >= 70)
    -> SQLite paper-trade log (`db.sqlite`, `signals` table)
    -> Telegram Bot HTTP API alert

No wallet private keys, signing, or auto-trading code.
"""

from __future__ import annotations

import argparse
import asyncio
import html
import logging
import os
from pathlib import Path
import time
from typing import Any

import aiohttp
from dotenv import load_dotenv

from ai_scorer import MIN_CONVICTION_SCORE, TokenEvaluation, score_token, should_alert
from filters import (
    AsyncRateLimiter,
    FilterConfig,
    build_rugcheck_summary,
    evaluate_pair,
    evaluate_rugcheck,
    extract_mcap,
    fetch_latest_solana_profiles,
    fetch_rugcheck_report,
    fetch_token_pairs,
    select_best_pair,
)
from paper_trader import (
    check_active_positions,
    check_outcomes,
    get_daily_realized_loss_sol,
    get_open_positions_count,
    get_stats,
    has_signal,
    init_db,
    open_position,
    save_scored_token,
    save_signal,
)
from trader import buy_token, get_trading_config, sell_token

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("memecoin-scanner")

TELEGRAM_SEND_URL = "https://api.telegram.org/bot{token}/sendMessage"
PUMPPORTAL_WS_URL = "wss://pumpportal.fun/api/data"
SMART_WALLETS_PATH = Path(__file__).resolve().parent / "smart_wallets.txt"
DEFAULT_PUMP_BUFFER_SECONDS = 150
MAX_PUMP_PENDING = 2_000
MAX_PUMP_READY_PER_CYCLE = 25


def load_smart_wallets(path: Path = SMART_WALLETS_PATH) -> set[str]:
    """Load public Solana wallet addresses from smart_wallets.txt (ignoring comments)."""
    if not path.exists():
        return set()
    wallets: set[str] = set()
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            clean = line.split("#", 1)[0].strip()
            if clean:
                wallets.add(clean)
    except Exception as exc:
        log.warning("Could not read %s: %s", path, exc)
    return wallets


def find_smart_wallet_overlap(
    report: dict[str, Any] | None,
    smart_wallets: set[str],
) -> list[str]:
    """Return any watched smart wallets found in RugCheck's topHolders."""
    if not report or not smart_wallets:
        return []
    holders = report.get("topHolders")
    if not isinstance(holders, list):
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for holder in holders:
        if not isinstance(holder, dict):
            continue
        for key in ("owner", "address"):
            addr = str(holder.get(key) or "").strip()
            if addr and addr in smart_wallets and addr not in seen:
                seen.add(addr)
                hits.append(addr)
    return hits


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def format_telegram_alert(
    *,
    mint: str,
    pair: dict[str, Any],
    metrics: dict[str, Any],
    evaluation: TokenEvaluation,
) -> str:
    """Format a clean HTML alert message for Telegram."""
    base = pair.get("baseToken") or {}
    symbol = html.escape(str(base.get("symbol") or "UNKNOWN"))
    name = html.escape(str(base.get("name") or ""))
    dex_url = html.escape(
        str(pair.get("url") or f"https://dexscreener.com/solana/{mint}")
    )

    mcap = extract_mcap(pair)
    liq = float((pair.get("liquidity") or {}).get("usd") or 0.0)
    vol_5m = float((pair.get("volume") or {}).get("m5") or 0.0)
    vol_1h = float((pair.get("volume") or {}).get("h1") or 0.0)
    txns_5m = (pair.get("txns") or {}).get("m5") or {}
    buys_5m = int(txns_5m.get("buys") or 0)
    sells_5m = int(txns_5m.get("sells") or 0)

    top10 = metrics.get("top10_holders_pct")
    top10_text = f"{top10:.2f}%" if top10 is not None else "N/A"
    copycat_text = "YES" if evaluation.is_likely_copycat else "No"

    reasons = "\n".join(
        f"  + {html.escape(r)}" for r in evaluation.reasons_pass[:3]
    ) or "  + None listed"
    flags = "\n".join(
        f"  - {html.escape(f)}" for f in evaluation.red_flags[:3]
    ) or "  - None flagged"

    return (
        f"<b>PAPER SIGNAL: ${symbol}</b> ({name})\n"
        f"Conviction: <b>{evaluation.conviction_score}/100</b> | "
        f"Narrative: {evaluation.narrative_score}/10 | "
        f"Copycat: {copycat_text}\n\n"
        f"MCap: <b>${mcap:,.0f}</b> | Liq: ${liq:,.0f}\n"
        f"Vol 5m: ${vol_5m:,.0f} | Vol 1h: ${vol_1h:,.0f}\n"
        f"5m Txns: {buys_5m}B / {sells_5m}S | Top 10: {top10_text}\n\n"
        f"<b>Why it passed:</b>\n{reasons}\n"
        f"<b>Red flags:</b>\n{flags}\n\n"
        f"Mint: <code>{html.escape(mint)}</code>\n"
        f"<a href=\"{dex_url}\">DexScreener</a> | "
        f"<a href=\"https://rugcheck.xyz/tokens/{html.escape(mint)}\">RugCheck</a>"
    )


async def send_telegram_message(
    session: aiohttp.ClientSession,
    *,
    bot_token: str,
    chat_id: str,
    text: str,
) -> bool:
    """Send an HTML message via the Telegram Bot HTTP API."""
    if (
        not bot_token
        or not chat_id
        or bot_token == "your_telegram_bot_token_here"
        or chat_id == "your_telegram_chat_id_here"
    ):
        log.info("Telegram credentials not configured; alert logged locally only.")
        return False

    url = TELEGRAM_SEND_URL.format(token=bot_token)
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        async with session.post(
            url,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=15),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                log.warning("Telegram HTTP %s: %s", resp.status, body[:300])
                return False
            return True
    except Exception as exc:
        log.error("Telegram request failed: %s", exc)
        return False


def print_stats() -> None:
    """Print paper-trade statistics for `--stats`."""
    stats = get_stats()
    s30 = stats["mcap_30m"]
    s2h = stats["mcap_2h"]
    print("=== Solana Paper-Trade Stats ===")
    print(f"Total paper trades : {stats['total_trades']} (open: {stats['open_trades']}, closed: {stats['closed_trades']})")
    print(f"+30m               : {s30['count']} checked | win rate {s30['win_rate_pct']:.1f}% | avg return {s30['avg_return_pct']:+.2f}%")
    print(f"+2h                : {s2h['count']} checked | win rate {s2h['win_rate_pct']:.1f}% | avg return {s2h['avg_return_pct']:+.2f}%")


async def pumpportal_listener(
    session: aiohttp.ClientSession,
    pending_mints: dict[str, tuple[float, dict[str, Any]]],
    seen_mints: set[str],
    stop_event: asyncio.Event,
    *,
    buffer_seconds: int = DEFAULT_PUMP_BUFFER_SECONDS,
) -> None:
    """Subscribe to PumpPortal real-time new token creations with reconnect + backoff."""
    import json

    backoff = 2.0
    received = 0

    while not stop_event.is_set():
        try:
            async with session.ws_connect(
                PUMPPORTAL_WS_URL,
                heartbeat=30.0,
                timeout=aiohttp.ClientTimeout(total=20),
            ) as ws:
                await ws.send_json({"method": "subscribeNewToken"})
                log.info(
                    "PumpPortal WS connected & subscribed to new tokens (buffer=%ds)",
                    buffer_seconds,
                )
                backoff = 2.0

                async for msg in ws:
                    if stop_event.is_set():
                        break
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        try:
                            data = json.loads(msg.data)
                        except ValueError:
                            continue
                        if not isinstance(data, dict):
                            continue
                        mint = str(data.get("mint") or "").strip()
                        if not mint or len(mint) < 32:
                            continue
                        if mint in seen_mints or mint in pending_mints:
                            continue
                        if len(pending_mints) >= MAX_PUMP_PENDING:
                            oldest_mint = next(iter(pending_mints))
                            del pending_mints[oldest_mint]
                        profile_hint = {
                            "tokenAddress": mint,
                            "chainId": "solana",
                            "description": str(data.get("name") or "").strip(),
                            "source": "pumpportal",
                        }
                        pending_mints[mint] = (time.time() + buffer_seconds, profile_hint)
                        received += 1
                        if received <= 5 or received % 25 == 0:
                            sym = str(data.get("symbol") or mint[:6])
                            log.info(
                                "PumpPortal WS mint #%d queued: $%s (%s) | pending=%d",
                                received,
                                sym,
                                mint[:8],
                                len(pending_mints),
                            )
                    elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        log.warning("PumpPortal WS closed/error: %s", msg.type)
                        break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("PumpPortal WS disconnected: %s (reconnecting in %.0fs)", exc, backoff)

        if stop_event.is_set():
            break
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=backoff)
        except asyncio.TimeoutError:
            pass
        backoff = min(backoff * 2.0, 30.0)


def _pop_ready_pump_mints(
    pending_mints: dict[str, tuple[float, dict[str, Any]]],
    *,
    now_ts: float | None = None,
    max_items: int = MAX_PUMP_READY_PER_CYCLE,
) -> list[dict[str, Any]]:
    """Pop buffered PumpPortal mints whose cooldown has elapsed."""
    now = time.time() if now_ts is None else now_ts
    ready: list[dict[str, Any]] = []
    ready_keys: list[str] = []
    for mint, (ready_at, profile) in pending_mints.items():
        if ready_at <= now:
            ready_keys.append(mint)
            ready.append(profile)
            if len(ready) >= max_items:
                break
    for mint in ready_keys:
        del pending_mints[mint]
    return ready


async def scan_once(
    session: aiohttp.ClientSession,
    rate_limiter: AsyncRateLimiter,
    seen_mints: set[str],
    pending_mints: dict[str, tuple[float, dict[str, Any]]] | None = None,
    *,
    config: FilterConfig,
    min_conviction: int,
    smart_wallets: set[str],
    telegram_token: str,
    telegram_chat_id: str,
) -> dict[str, int]:
    """Run one scan pass: ready PumpPortal launches (primary) + DexScreener fallback."""
    counts = {
        "profiles": 0,
        "ws_ready": 0,
        "ws_pending": len(pending_mints) if pending_mints is not None else 0,
        "unseen": 0,
        "pair_pass": 0,
        "rug_pass": 0,
        "ai_scored": 0,
        "alerted": 0,
    }

    candidates: list[dict[str, Any]] = []
    if pending_mints is not None:
        ready_pump = _pop_ready_pump_mints(pending_mints)
        counts["ws_ready"] = len(ready_pump)
        counts["ws_pending"] = len(pending_mints)
        candidates.extend(ready_pump)

    profiles = await fetch_latest_solana_profiles(session, rate_limiter)
    counts["profiles"] = len(profiles) + counts["ws_ready"]
    seen_in_batch = {str(c.get("tokenAddress") or "").strip() for c in candidates}
    for prof in profiles:
        m = str(prof.get("tokenAddress") or "").strip()
        if m and m not in seen_in_batch:
            seen_in_batch.add(m)
            candidates.append(prof)

    for profile in candidates:
        mint = str(profile.get("tokenAddress") or "").strip()
        if not mint or mint in seen_mints or has_signal(mint):
            continue

        seen_mints.add(mint)
        counts["unseen"] += 1

        try:
            pairs = await fetch_token_pairs(session, mint, rate_limiter)
            pair = select_best_pair(pairs)
            pair_result = evaluate_pair(pair, config=config)
            if not pair_result.passed or pair is None:
                log.info("SKIP %s (pair): %s", mint[:8], pair_result.reason)
                continue
            counts["pair_pass"] += 1

            report = await fetch_rugcheck_report(session, mint)
            rug_result = evaluate_rugcheck(report, pair=pair, config=config)
            if not rug_result.passed or report is None:
                log.info("SKIP %s (rugcheck): %s", mint[:8], rug_result.reason)
                continue
            counts["rug_pass"] += 1

            rug_summary = build_rugcheck_summary(report, rug_result.metrics)
            wallet_hits = find_smart_wallet_overlap(report, smart_wallets)
            if wallet_hits:
                log.info(
                    "SMART WALLET OVERLAP %s: %s",
                    mint[:8],
                    ", ".join(w[:8] for w in wallet_hits),
                )
            evaluation = await asyncio.to_thread(
                score_token,
                pair=pair,
                rugcheck_summary=rug_summary,
                profile=profile,
                pair_metrics=pair_result.metrics,
                smart_wallet_hits=wallet_hits,
            )
            if evaluation is None:
                continue
            counts["ai_scored"] += 1

            symbol = str((pair.get("baseToken") or {}).get("symbol") or mint[:6])
            name = str((pair.get("baseToken") or {}).get("name") or "")
            mcap = extract_mcap(pair)
            liq = float((pair.get("liquidity") or {}).get("usd") or 0.0)
            alert_triggered = should_alert(evaluation, min_conviction=min_conviction)

            save_scored_token(
                mint=mint,
                symbol=symbol,
                name=name,
                market_cap=mcap,
                liquidity=liq,
                conviction_score=evaluation.conviction_score,
                narrative_score=evaluation.narrative_score,
                is_likely_copycat=evaluation.is_likely_copycat,
                reasons_pass=evaluation.reasons_pass,
                red_flags=evaluation.red_flags,
                alerted=alert_triggered,
            )

            log.info(
                "SCORED $%s | conviction=%d/100 narrative=%d/10 copycat=%s",
                symbol,
                evaluation.conviction_score,
                evaluation.narrative_score,
                evaluation.is_likely_copycat,
            )

            if not alert_triggered:
                continue

            saved = save_signal(
                mint=mint,
                symbol=symbol,
                alert_mcap=mcap,
                conviction_score=evaluation.conviction_score,
            )
            if not saved:
                continue
            counts["alerted"] += 1

            message = format_telegram_alert(
                mint=mint,
                pair=pair,
                metrics=rug_result.metrics,
                evaluation=evaluation,
            )
            await send_telegram_message(
                session,
                bot_token=telegram_token,
                chat_id=telegram_chat_id,
                text=message,
            )

            # Trigger auto-buy (respects DRY_RUN, MAX_OPEN_TRADES, DAILY_MAX_LOSS_SOL)
            open_count = get_open_positions_count()
            daily_loss = get_daily_realized_loss_sol()
            buy_res = await asyncio.to_thread(
                buy_token,
                mint,
                open_trades_count=open_count,
                daily_loss_sol=daily_loss,
            )
            if buy_res.get("ok"):
                tcfg = get_trading_config()
                open_position(
                    mint=mint,
                    symbol=symbol,
                    entry_mcap=mcap,
                    amount_sol=float(buy_res.get("amount_sol", tcfg["trade_amount_sol"])),
                    dry_run=bool(buy_res.get("dry_run", True)),
                    buy_sig=str(buy_res.get("signature") or ""),
                )
                mode_tag = "DRY RUN" if buy_res.get("dry_run", True) else "LIVE"
                buy_msg = (
                    f"<b>[{mode_tag}] BUY ${html.escape(symbol)}</b>\n"
                    f"Amount: {float(buy_res.get('amount_sol', tcfg['trade_amount_sol'])):.4f} SOL | "
                    f"Entry MCap: ${mcap:,.0f}\n"
                    f"Tx: <code>{html.escape(str(buy_res.get('signature') or ''))}</code>"
                )
                await send_telegram_message(
                    session,
                    bot_token=telegram_token,
                    chat_id=telegram_chat_id,
                    text=buy_msg,
                )
            elif buy_res.get("error"):
                skip_msg = (
                    f"<b>AUTO-BUY SKIPPED: ${html.escape(symbol)}</b>\n"
                    f"Reason: {html.escape(str(buy_res['error']))}"
                )
                await send_telegram_message(
                    session,
                    bot_token=telegram_token,
                    chat_id=telegram_chat_id,
                    text=skip_msg,
                )
        except Exception as exc:
            log.exception("Unexpected error processing %s: %s", mint, exc)

    return counts


async def run_loop(*, once: bool = False) -> None:
    poll_interval = _env_int("POLL_INTERVAL_SECONDS", 60)
    outcome_interval = _env_int("OUTCOME_CHECK_INTERVAL_SECONDS", 300)
    min_conviction = _env_int("MIN_CONVICTION_SCORE", MIN_CONVICTION_SCORE)
    pump_buffer_seconds = _env_int("PUMPPORTAL_BUFFER_SECONDS", DEFAULT_PUMP_BUFFER_SECONDS)

    config = FilterConfig(
        min_market_cap_usd=_env_float("MIN_MARKET_CAP_USD", 8_000.0),
        max_market_cap_usd=_env_float("MAX_MARKET_CAP_USD", 60_000.0),
        min_liquidity_usd=_env_float("MIN_LIQUIDITY_USD", 500.0),
        max_price_change_5m_pct=_env_float("MAX_PRICE_CHANGE_5M_PCT", 150.0),
        max_age_minutes=_env_float("MAX_AGE_MINUTES", 30.0),
        min_volume_5m_usd=_env_float("MIN_VOLUME_5M_USD", 3_000.0),
        min_buy_sell_ratio_5m=_env_float("MIN_BUY_SELL_RATIO_5M", 1.5),
        max_top10_holders_pct=_env_float("MAX_TOP10_PCT", 30.0),
        max_insiders_detected=_env_int("MAX_INSIDERS_DETECTED", 30),
        max_rugcheck_score=_env_int("MAX_RUGCHECK_SCORE", 1_500),
        dexscreener_rpm=60,
    )

    smart_wallets = load_smart_wallets()
    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    init_db()
    rate_limiter = AsyncRateLimiter(max_calls=config.dexscreener_rpm, period_seconds=60.0)
    seen_mints: set[str] = set()
    pending_mints: dict[str, tuple[float, dict[str, Any]]] = {}
    stop_event = asyncio.Event()
    last_outcome_check = 0.0
    position_watch_interval = _env_int("POSITION_WATCH_INTERVAL_SECONDS", 30)
    take_profit_pct = _env_float("TAKE_PROFIT_PCT", 45.0)
    trailing_arm_pct = _env_float("TRAILING_STOP_ARM_PCT", 15.0)
    trailing_drop_pct = _env_float("TRAILING_STOP_DROP_PCT", 20.0)
    stop_loss_pct = _env_float("STOP_LOSS_PCT", 20.0)
    momentum_sell_ratio = _env_float("MOMENTUM_SELL_RATIO", 1.8)
    trade_cfg = get_trading_config()
    mode_label = "DRY RUN" if trade_cfg["dry_run"] else "LIVE"

    headers = {"User-Agent": "solana-memecoin-scanner/1.0 (read-only)"}
    log.info(
        f"Starting EARLY Solana scanner [{mode_label}] | mcap=${config.min_market_cap_usd:,.0f}-${config.max_market_cap_usd:,.0f} "
        f"| max_age={config.max_age_minutes:.0f}m | min_5m_vol=${config.min_volume_5m_usd:,.0f} "
        f"| min_buy_ratio={config.min_buy_sell_ratio_5m:.2f}x | top10<={config.max_top10_holders_pct:.1f}% "
        f"| insiders<={config.max_insiders_detected} | min_conviction={min_conviction} "
        f"| trade={trade_cfg['trade_amount_sol']} SOL | max_open={trade_cfg['max_open_trades']} "
        f"| daily_loss_cap={trade_cfg['daily_max_loss_sol']} SOL | pump_buffer={pump_buffer_seconds}s "
        f"| wallets={len(smart_wallets)} | poll={poll_interval}s"
    )

    async def position_watcher_loop() -> None:
        while not stop_event.is_set():
            try:
                exits = await asyncio.to_thread(
                    check_active_positions,
                    sell_fn=sell_token,
                    take_profit_pct=take_profit_pct,
                    trailing_arm_pct=trailing_arm_pct,
                    trailing_drop_pct=trailing_drop_pct,
                    stop_loss_pct=stop_loss_pct,
                    momentum_sell_ratio=momentum_sell_ratio,
                )
                for ex in exits:
                    ex_mode = "DRY RUN" if ex["dry_run"] else "LIVE"
                    sell_msg = (
                        f"<b>[{ex_mode}] SELL ${html.escape(ex['symbol'])}</b>\n"
                        f"Reason: {html.escape(ex['exit_reason'])}\n"
                        f"MCap: ${ex['entry_mcap']:,.0f} → ${ex['exit_mcap']:,.0f} (peak ${ex['peak_mcap']:,.0f})\n"
                        f"PnL: <b>{ex['pnl_pct']:+.2f}%</b> ({ex['pnl_sol']:+.4f} SOL)\n"
                        f"Tx: <code>{html.escape(ex['signature'])}</code>"
                    )
                    await send_telegram_message(
                        session,
                        bot_token=telegram_token,
                        chat_id=telegram_chat_id,
                        text=sell_msg,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.error("position_watcher_loop error: %s", exc)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=position_watch_interval)
            except asyncio.TimeoutError:
                pass

    async with aiohttp.ClientSession(headers=headers) as session:
        ws_task: asyncio.Task[None] | None = None
        watch_task: asyncio.Task[None] | None = None
        if not once:
            ws_task = asyncio.create_task(
                pumpportal_listener(
                    session,
                    pending_mints,
                    seen_mints,
                    stop_event,
                    buffer_seconds=pump_buffer_seconds,
                )
            )
            watch_task = asyncio.create_task(position_watcher_loop())
        try:
            while True:
                cycle_start = time.monotonic()

                counts = await scan_once(
                    session,
                    rate_limiter,
                    seen_mints,
                    pending_mints,
                    config=config,
                    min_conviction=min_conviction,
                    smart_wallets=smart_wallets,
                    telegram_token=telegram_token,
                    telegram_chat_id=telegram_chat_id,
                )
                log.info(
                    "Scan done | profiles=%d ws_ready=%d ws_pending=%d unseen=%d pair_pass=%d rug_pass=%d ai=%d alerted=%d",
                    counts["profiles"],
                    counts["ws_ready"],
                    counts["ws_pending"],
                    counts["unseen"],
                    counts["pair_pass"],
                    counts["rug_pass"],
                    counts["ai_scored"],
                    counts["alerted"],
                )

                now_mono = time.monotonic()
                if (now_mono - last_outcome_check) >= outcome_interval:
                    try:
                        outcome = await asyncio.to_thread(check_outcomes)
                        log.info(
                            "Outcomes checked | +30m=%d +2h=%d | total=%d",
                            outcome["updated_30m"],
                            outcome["updated_2h"],
                            outcome["stats"]["total_trades"],
                        )
                    except Exception as exc:
                        log.error("check_outcomes() failed: %s", exc)
                    last_outcome_check = now_mono

                if once:
                    break

                elapsed = time.monotonic() - cycle_start
                sleep_for = max(poll_interval - elapsed, 1.0)
                await asyncio.sleep(sleep_for)
        finally:
            stop_event.set()
            for task in (ws_task, watch_task):
                if task is not None:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only Solana Memecoin Scanner & Paper-Trade Telegram Bot"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print paper-trade stats (total trades, +30m/+2h win rates, avg returns) and exit.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single scan cycle and exit.",
    )
    args = parser.parse_args()

    if args.stats:
        print_stats()
        return

    try:
        asyncio.run(run_loop(once=args.once))
    except KeyboardInterrupt:
        log.info("Scanner stopped by user.")


if __name__ == "__main__":
    main()
