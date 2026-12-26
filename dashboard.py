"""Full-screen command-center trading terminal dashboard for the Solana Memecoin Scanner."""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

from fastapi import Body, FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

from paper_trader import (
    DEFAULT_DB_PATH,
    _pct_return,
    get_daily_realized_loss_sol,
    get_open_positions_count,
    get_stats,
    init_db,
    open_position,
)
from trader import buy_token, get_trading_config, is_dry_run, sell_token

DEFAULT_LOG_PATH = Path(
    os.getenv(
        "SCANNER_LOG_PATH",
        "/home/koffeee/.gemini/antigravity/brain/b4abf590-2007-4cad-b578-75eeb2c070f1/.system_generated/tasks/task-257.log",
    )
)

LOG_LINE_RE = re.compile(
    r"^(?P<time>\d{2}:\d{2}:\d{2})\s*\|\s*(?P<level>\w+)\s*\|\s*(?P<msg>.+)$"
)
SCAN_DONE_RE = re.compile(
    r"Scan done \| profiles=(?P<profiles>\d+)\s+(?:ws_ready=\d+\s+ws_pending=\d+\s+)?unseen=(?P<unseen>\d+) "
    r"pair_pass=(?P<pair_pass>\d+) rug_pass=(?P<rug_pass>\d+) "
    r"ai=(?P<ai>\d+) alerted=(?P<alerted>\d+)"
)
SKIP_RE = re.compile(r"SKIP\s+(?P<mint>\S+)\s+\((?P<stage>pair|rugcheck)\):\s*(?P<reason>.+)")
MINT_RE = re.compile(r"PumpPortal WS mint #\d+ queued:\s*\$(?P<sym>\S+)\s*\((?P<mint>[^)]+)\)")

app = FastAPI(title="Solana Memecoin Scanner Terminal")


def _normalize_skip_reason(reason: str) -> str:
    low = reason.lower()
    if "already pumped" in low:
        return "MCAP > MAX"
    if "market cap" in low:
        return "MCAP < MIN"
    if "token age" in low:
        return "AGE > MAX"
    if "vertical candle" in low or "5m price change" in low:
        return "5M SPIKE"
    if "5m volume" in low:
        return "LOW 5M VOL"
    if "weak 5m buy pressure" in low:
        return "WEAK BUYS"
    if "liquidity missing" in low:
        return "NO LIQ"
    if "no solana pair" in low:
        return "NO PAIR"
    if "graphinsidersdetected" in low:
        return "INSIDERS"
    if "insider/bundler network" in low:
        return "BUNDLERS"
    if "insider/bundler risk" in low:
        return "INSIDER RISK"
    if "top 10 holders" in low:
        return "TOP10 > 30%"
    if "mint authority" in low:
        return "MINT AUTH"
    if "freeze authority" in low:
        return "FREEZE AUTH"
    if "creator history of rugged" in low:
        return "RUG CREATOR"
    if "critical/danger risks" in low:
        return "DANGER RISK"
    if "flagged as rugged" in low:
        return "RUGGED"
    if "missing or errored" in low:
        return "RC ERROR"
    return reason[:26]


def _parse_logs(log_path: Path, max_lines: int = 200) -> dict[str, Any]:
    if not log_path.exists():
        return {
            "exists": False,
            "path": str(log_path),
            "last_update_ts": None,
            "seconds_since_update": None,
            "entries": [],
            "recent_events": [],
            "totals": {
                "cycles": 0,
                "unseen": 0,
                "pair_pass": 0,
                "rug_pass": 0,
                "ai_scored": 0,
                "alerted": 0,
                "last_profiles": 0,
                "last_scan_time": None,
            },
            "skip_reasons": [],
            "stage_counts": {"pair": 0, "rugcheck": 0},
        }

    raw_text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = [ln.rstrip("\r\n") for ln in raw_text.splitlines() if ln.strip()]

    entries: list[dict[str, str]] = []
    recent_events: list[dict[str, Any]] = []
    totals = {
        "cycles": 0,
        "unseen": 0,
        "pair_pass": 0,
        "rug_pass": 0,
        "ai_scored": 0,
        "alerted": 0,
        "last_profiles": 0,
        "last_scan_time": None,
    }
    skip_reasons: Counter[str] = Counter()
    stage_counts = {"pair": 0, "rugcheck": 0}

    for line in lines:
        match = LOG_LINE_RE.match(line)
        if not match:
            entries.append({"time": "", "level": "INFO", "category": "other", "msg": line})
            continue

        ts = match.group("time")
        level = match.group("level").upper()
        msg = match.group("msg")
        category = "info"

        scan_match = SCAN_DONE_RE.search(msg)
        if scan_match:
            totals["cycles"] += 1
            totals["last_profiles"] = int(scan_match.group("profiles"))
            totals["unseen"] += int(scan_match.group("unseen"))
            totals["pair_pass"] += int(scan_match.group("pair_pass"))
            totals["rug_pass"] += int(scan_match.group("rug_pass"))
            totals["ai_scored"] += int(scan_match.group("ai"))
            totals["alerted"] += int(scan_match.group("alerted"))
            totals["last_scan_time"] = ts
            category = "cycle"
        else:
            skip_match = SKIP_RE.search(msg)
            mint_match = MINT_RE.search(msg)
            if skip_match:
                stage = skip_match.group("stage")
                mint_short = skip_match.group("mint")
                reason = skip_match.group("reason")
                short_reason = _normalize_skip_reason(reason)
                stage_counts[stage] += 1
                skip_reasons[short_reason] += 1
                category = f"skip_{stage}"
                is_rug_red = stage == "rugcheck" and any(
                    k in reason.lower() for k in ("rug", "danger", "critical", "insider", "bundler", "mint auth", "freeze auth")
                )
                recent_events.append(
                    {
                        "id": f"skip-{ts}-{mint_short}",
                        "mint": mint_short,
                        "symbol": mint_short[:6],
                        "stage": "rugcheck" if stage == "rugcheck" else "pair",
                        "status": "stop" if is_rug_red else "skip",
                        "badge": "RUGGED" if is_rug_red else "SKIPPED",
                        "reason": reason,
                        "short_reason": short_reason,
                        "time": ts,
                        "entry_mcap": 0.0,
                        "peak_mcap": 0.0,
                        "current_mcap": 0.0,
                        "pnl_pct": None,
                        "pnl_sol": None,
                        "score": None,
                        "is_open": False,
                        "dry_run": True,
                    }
                )
            elif mint_match:
                sym = mint_match.group("sym")
                mshort = mint_match.group("mint")
                recent_events.append(
                    {
                        "id": f"mint-{ts}-{mshort}",
                        "mint": mshort,
                        "symbol": sym[:10],
                        "stage": "mint",
                        "status": "ai",
                        "badge": "FRESH MINT",
                        "reason": "Queued from PumpPortal WS (waiting buffer)",
                        "short_reason": "QUEUED",
                        "time": ts,
                        "entry_mcap": 0.0,
                        "peak_mcap": 0.0,
                        "current_mcap": 0.0,
                        "pnl_pct": None,
                        "pnl_sol": None,
                        "score": None,
                        "is_open": False,
                        "dry_run": True,
                    }
                )
            elif msg.startswith("SCORED "):
                category = "scored"
            elif msg.startswith("Outcome "):
                category = "outcome"
            elif level in {"WARNING", "ERROR", "CRITICAL"}:
                category = "warn"

        entries.append({"time": ts, "level": level, "category": category, "msg": msg})

    mtime = log_path.stat().st_mtime
    return {
        "exists": True,
        "path": str(log_path),
        "last_update_ts": mtime,
        "seconds_since_update": round(max(time.time() - mtime, 0.0), 1),
        "entries": list(reversed(entries[-max_lines:])),
        "recent_events": list(reversed(recent_events[-40:])),
        "totals": totals,
        "skip_reasons": [
            {"reason": k, "count": v} for k, v in skip_reasons.most_common(8)
        ],
        "stage_counts": stage_counts,
    }


def _safe_json_list(raw: Any) -> list[str]:
    if not raw:
        return []
    try:
        val = json.loads(str(raw))
        return [str(x) for x in val] if isinstance(val, list) else []
    except Exception:
        return []


def _fetch_scored_tokens(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT mint, symbol, name, scored_time, market_cap, liquidity,
                   conviction_score, narrative_score, is_likely_copycat,
                   reasons_pass, red_flags, alerted
            FROM scored_tokens
            ORDER BY scored_time DESC
            LIMIT 200
            """
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        results.append(
            {
                "mint": row["mint"],
                "symbol": row["symbol"],
                "name": row["name"] or "",
                "scored_time": int(row["scored_time"]),
                "market_cap": float(row["market_cap"] or 0.0),
                "liquidity": float(row["liquidity"] or 0.0),
                "conviction_score": int(row["conviction_score"]),
                "narrative_score": int(row["narrative_score"]),
                "is_likely_copycat": bool(row["is_likely_copycat"]),
                "reasons_pass": _safe_json_list(row["reasons_pass"]),
                "red_flags": _safe_json_list(row["red_flags"]),
                "alerted": bool(row["alerted"]),
            }
        )
    return results


def _fetch_signals(
    db_path: Path = DEFAULT_DB_PATH,
    scored_map: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT mint, symbol, alert_time, alert_mcap, conviction_score,
                   mcap_30m, mcap_2h, status
            FROM signals
            ORDER BY alert_time DESC
            LIMIT 100
            """
        ).fetchall()

    scored_map = scored_map or {}
    results: list[dict[str, Any]] = []
    for row in rows:
        mint = row["mint"]
        entry = float(row["alert_mcap"])
        m30 = float(row["mcap_30m"]) if row["mcap_30m"] is not None else None
        m2h = float(row["mcap_2h"]) if row["mcap_2h"] is not None else None
        ret30 = round(((m30 - entry) / entry) * 100.0, 2) if (m30 is not None and entry > 0) else None
        ret2h = round(((m2h - entry) / entry) * 100.0, 2) if (m2h is not None and entry > 0) else None
        meta = scored_map.get(mint) or {}
        reasons = meta.get("reasons_pass") or []
        summary = reasons[0] if reasons else "Passed all safety checks & AI score threshold."
        results.append(
            {
                "mint": mint,
                "symbol": row["symbol"],
                "name": meta.get("name") or "",
                "alert_time": int(row["alert_time"]),
                "alert_mcap": entry,
                "conviction_score": int(row["conviction_score"]),
                "mcap_30m": m30,
                "ret_30m_pct": ret30,
                "mcap_2h": m2h,
                "ret_2h_pct": ret2h,
                "status": row["status"],
                "summary": summary,
                "is_likely_copycat": bool(meta.get("is_likely_copycat", False)),
            }
        )
    return results


def _fetch_open_position_mints(db_path: Path = DEFAULT_DB_PATH) -> set[str]:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT mint FROM positions WHERE status = 'open'").fetchall()
    return {str(r[0]) for r in rows}


def _fetch_positions(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT mint, symbol, entry_time, entry_mcap, peak_mcap, last_mcap, amount_sol,
                   dry_run, status, exit_time, exit_mcap, exit_reason, pnl_pct, pnl_sol,
                   buy_sig, sell_sig
            FROM positions
            ORDER BY entry_time DESC
            LIMIT 50
            """
        ).fetchall()
    return [
        {
            "mint": row["mint"],
            "symbol": row["symbol"],
            "entry_time": int(row["entry_time"]),
            "entry_mcap": float(row["entry_mcap"]),
            "peak_mcap": float(row["peak_mcap"]),
            "last_mcap": float(row["last_mcap"]) if row["last_mcap"] is not None else None,
            "amount_sol": float(row["amount_sol"]),
            "dry_run": bool(row["dry_run"]),
            "status": row["status"],
            "exit_time": int(row["exit_time"]) if row["exit_time"] is not None else None,
            "exit_mcap": float(row["exit_mcap"]) if row["exit_mcap"] is not None else None,
            "exit_reason": row["exit_reason"] or "",
            "pnl_pct": float(row["pnl_pct"]) if row["pnl_pct"] is not None else None,
            "pnl_sol": float(row["pnl_sol"]) if row["pnl_sol"] is not None else None,
        }
        for row in rows
    ]


@app.post("/api/trade/buy")
def api_trade_buy(payload: dict[str, Any] = Body(...)) -> JSONResponse:
    mint = str(payload.get("mint") or "").strip()
    symbol = str(payload.get("symbol") or mint[:6]).strip()
    try:
        entry_mcap = float(payload.get("entry_mcap") or 0.0)
    except (TypeError, ValueError):
        entry_mcap = 0.0

    if not mint:
        return JSONResponse({"ok": False, "error": "Missing mint address."}, status_code=400)

    open_mints = _fetch_open_position_mints(DEFAULT_DB_PATH)
    if mint in open_mints:
        return JSONResponse({"ok": False, "error": f"${symbol} already has an open position."}, status_code=409)

    open_count = get_open_positions_count(DEFAULT_DB_PATH)
    daily_loss = get_daily_realized_loss_sol(DEFAULT_DB_PATH)
    res = buy_token(mint, open_trades_count=open_count, daily_loss_sol=daily_loss)

    if res.get("ok"):
        tcfg = get_trading_config()
        amt = float(res.get("amount_sol", tcfg["trade_amount_sol"]))
        open_position(
            mint=mint,
            symbol=symbol,
            entry_mcap=entry_mcap if entry_mcap > 0 else 1.0,
            amount_sol=amt,
            dry_run=bool(res.get("dry_run", True)),
            buy_sig=str(res.get("signature") or ""),
            db_path=DEFAULT_DB_PATH,
        )
        mode = "DRY RUN" if res.get("dry_run", True) else "LIVE"
        return JSONResponse(
            {
                "ok": True,
                "dry_run": bool(res.get("dry_run", True)),
                "signature": str(res.get("signature") or ""),
                "message": f"[{mode}] Bought {amt:.4f} SOL of ${symbol}",
            }
        )

    return JSONResponse(
        {"ok": False, "error": str(res.get("error") or "Buy failed.")},
        status_code=400,
    )


@app.post("/api/trade/sell")
def api_trade_sell(payload: dict[str, Any] = Body(...)) -> JSONResponse:
    mint = str(payload.get("mint") or "").strip()
    if not mint:
        return JSONResponse({"ok": False, "error": "Missing mint address."}, status_code=400)

    init_db(DEFAULT_DB_PATH)
    with sqlite3.connect(DEFAULT_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM positions WHERE mint = ? AND status = 'open'",
            (mint,),
        ).fetchone()
        if not row:
            return JSONResponse({"ok": False, "error": "No open position for this coin."}, status_code=404)

        symbol = str(row["symbol"])
        entry_mcap = float(row["entry_mcap"])
        peak_mcap = float(row["peak_mcap"])
        amount_sol = float(row["amount_sol"])

        res = sell_token(mint, "100%")
        if not res.get("ok"):
            return JSONResponse({"ok": False, "error": str(res.get("error") or "Sell failed.")}, status_code=400)

        from filters import extract_mcap, fetch_token_pairs_sync, select_best_pair

        best = select_best_pair(fetch_token_pairs_sync(mint))
        exit_mcap = extract_mcap(best) if best else peak_mcap
        pnl_pct = _pct_return(entry_mcap, exit_mcap)
        pnl_sol = round(amount_sol * (pnl_pct / 100.0), 6)
        conn.execute(
            """
            UPDATE positions
            SET status = 'closed', exit_time = ?, exit_mcap = ?, exit_reason = 'Manual sell',
                pnl_pct = ?, pnl_sol = ?, sell_sig = ?
            WHERE mint = ?
            """,
            (int(time.time()), exit_mcap, pnl_pct, pnl_sol, str(res.get("signature") or ""), mint),
        )

    mode = "DRY RUN" if res.get("dry_run", True) else "LIVE"
    return JSONResponse(
        {
            "ok": True,
            "message": f"[{mode}] Sold ${symbol} ({pnl_pct:+.1f}%, {pnl_sol:+.4f} SOL)",
        }
    )


def _build_radar_items(
    positions: list[dict[str, Any]],
    scored_tokens: list[dict[str, Any]],
    recent_events: list[dict[str, Any]],
    min_conviction: int,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_mints: set[str] = set()

    for p in positions:
        mint = p["mint"]
        seen_mints.add(mint)
        pnl = p["pnl_pct"]
        is_open = p["status"] == "open"
        current = p["last_mcap"] if is_open else (p["exit_mcap"] or p["peak_mcap"])
        if current is None or current <= 0:
            current = p["entry_mcap"]
        if is_open:
            badge = "WATCHING"
            st = "buy"
        elif pnl is not None and pnl >= 0:
            badge = f"TAKE PROFIT ({pnl:+.1f}%)" if "take profit" in p["exit_reason"].lower() else f"CLOSED ({pnl:+.1f}%)"
            st = "buy"
        else:
            badge = "STOP LOSS HIT" if "stop loss" in p["exit_reason"].lower() else f"CLOSED ({(pnl or 0):+.1f}%)"
            st = "stop"
        items.append(
            {
                "id": f"pos-{mint}",
                "mint": mint,
                "symbol": p["symbol"],
                "stage": "ai",
                "status": st,
                "badge": badge,
                "entry_mcap": p["entry_mcap"],
                "peak_mcap": p["peak_mcap"],
                "current_mcap": current,
                "pnl_pct": pnl,
                "pnl_sol": p["pnl_sol"],
                "reason": p["exit_reason"] or "Active position watched every 30s",
                "short_reason": p["exit_reason"].split("(")[0].strip()[:18] if p["exit_reason"] else "OPEN",
                "score": None,
                "is_open": is_open,
                "dry_run": p["dry_run"],
                "entry_time": p["entry_time"],
                "exit_time": p["exit_time"],
                "time": time.strftime("%H:%M:%S", time.localtime(p["entry_time"])),
            }
        )

    for s in scored_tokens[:16]:
        mint = s["mint"]
        if mint in seen_mints:
            continue
        seen_mints.add(mint)
        is_alert = s["alerted"] or s["conviction_score"] >= min_conviction
        reasons = s["reasons_pass"] or []
        flags = s["red_flags"] or []
        reason_text = reasons[0] if is_alert and reasons else (flags[0] if flags else (reasons[0] if reasons else "Scored by Gemini"))
        items.append(
            {
                "id": f"ai-{mint}",
                "mint": mint,
                "symbol": s["symbol"],
                "stage": "ai",
                "status": "buy" if is_alert else "ai",
                "badge": f"GOOD PICK ({s['conviction_score']})" if is_alert else f"AI SCORED ({s['conviction_score']})",
                "entry_mcap": s["market_cap"],
                "peak_mcap": s["market_cap"],
                "current_mcap": s["market_cap"],
                "pnl_pct": None,
                "pnl_sol": None,
                "reason": reason_text,
                "short_reason": f"SCORE {s['conviction_score']}",
                "score": s["conviction_score"],
                "is_open": False,
                "dry_run": is_dry_run(),
                "can_buy": is_alert,
                "time": time.strftime("%H:%M:%S", time.localtime(s["scored_time"])),
            }
        )

    for ev in recent_events[:22]:
        if len(items) >= 34:
            break
        items.append(ev)

    return items


@app.get("/api/status")
@app.get("/api/state")
def api_status(lines: int = Query(default=200, ge=20, le=500)) -> JSONResponse:
    log_data = _parse_logs(DEFAULT_LOG_PATH, max_lines=lines)
    stats = get_stats(db_path=DEFAULT_DB_PATH)
    scored_tokens = _fetch_scored_tokens(DEFAULT_DB_PATH)
    scored_map = {t["mint"]: t for t in scored_tokens}
    signals = _fetch_signals(DEFAULT_DB_PATH, scored_map=scored_map)
    open_mints = _fetch_open_position_mints(DEFAULT_DB_PATH)
    positions = _fetch_positions(DEFAULT_DB_PATH)
    tcfg = get_trading_config()
    min_conviction = int(os.getenv("MIN_CONVICTION_SCORE", "70") or "70")
    poll_seconds = int(os.getenv("POLL_INTERVAL_SECONDS", "60") or "60")

    closed_pos = [p for p in positions if p["status"] == "closed" and p["pnl_pct"] is not None]
    wins = sum(1 for p in closed_pos if (p["pnl_pct"] or 0.0) > 0)
    total_pnl_sol = round(sum((p["pnl_sol"] or 0.0) for p in positions), 6)
    win_rate = round((wins / len(closed_pos)) * 100.0, 1) if closed_pos else 0.0

    radar_items = _build_radar_items(
        positions, scored_tokens, log_data.get("recent_events", []), min_conviction
    )

    ws_connected = False
    if DEFAULT_LOG_PATH.exists():
        raw_log = DEFAULT_LOG_PATH.read_text(encoding="utf-8", errors="replace")
        last_conn = max(raw_log.rfind("PumpPortal WS connected"), raw_log.rfind("PumpPortal WS mint #"))
        last_disc = max(raw_log.rfind("PumpPortal WS disconnected"), raw_log.rfind("PumpPortal WS closed/error"))
        ws_connected = last_conn > last_disc and last_conn >= 0
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    tg_connected = bool(
        tg_token and tg_chat and tg_token != "your_telegram_bot_token_here" and tg_chat != "your_telegram_chat_id_here"
    )
    filters_cfg = {
        "min_mcap": float(os.getenv("MIN_MARKET_CAP_USD", "8000") or "8000"),
        "max_mcap": float(os.getenv("MAX_MARKET_CAP_USD", "60000") or "60000"),
        "max_age_min": float(os.getenv("MAX_AGE_MINUTES", "30") or "30"),
        "min_vol_5m": float(os.getenv("MIN_VOLUME_5M_USD", "3000") or "3000"),
        "min_buy_ratio": float(os.getenv("MIN_BUY_SELL_RATIO_5M", "1.5") or "1.5"),
        "max_top10_pct": float(os.getenv("MAX_TOP10_PCT", "30") or "30"),
        "max_insiders": int(os.getenv("MAX_INSIDERS_DETECTED", "30") or "30"),
        "buffer_sec": int(os.getenv("PUMPPORTAL_BUFFER_SECONDS", "150") or "150"),
    }
    exit_cfg = {
        "take_profit_pct": float(os.getenv("TAKE_PROFIT_PCT", "0") or "0"),
        "trailing_arm_pct": float(os.getenv("TRAILING_STOP_ARM_PCT", "15") or "15"),
        "trailing_drop_pct": float(os.getenv("TRAILING_STOP_DROP_PCT", "20") or "20"),
        "stop_loss_pct": float(os.getenv("STOP_LOSS_PCT", "20") or "20"),
        "momentum_sell_ratio": float(os.getenv("MOMENTUM_SELL_RATIO", "1.8") or "1.8"),
    }

    return JSONResponse(
        {
            "server_time": time.strftime("%H:%M:%S"),
            "dry_run": is_dry_run(),
            "ws_connected": ws_connected,
            "telegram_connected": tg_connected,
            "min_conviction": min_conviction,
            "poll_seconds": poll_seconds,
            "slippage_pct": tcfg["slippage_pct"],
            "trade_amount_sol": tcfg["trade_amount_sol"],
            "max_open_trades": tcfg["max_open_trades"],
            "daily_max_loss_sol": tcfg["daily_max_loss_sol"],
            "priority_fee_sol": tcfg["priority_fee_sol"],
            "filters_cfg": filters_cfg,
            "exit_cfg": exit_cfg,
            "total_pnl_sol": total_pnl_sol,
            "win_rate_pct": win_rate,
            "total_positions": len(positions),
            "open_position_mints": sorted(open_mints),
            "positions": positions,
            "radar_items": radar_items,
            "logs": log_data,
            "stats": stats,
            "signals": signals,
            "scored_tokens": scored_tokens,
        }
    )


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(TERMINAL_HTML)


TERMINAL_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SOL MEME SCANNER</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet" />
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<style>
  :root {
    --bg: #050811;
    --bg-2: #070C17;
    --panel: rgba(11, 17, 31, 0.78);
    --panel-solid: #0B111F;
    --panel-hi: rgba(16, 24, 44, 0.85);
    --border: rgba(56, 82, 122, 0.34);
    --border-hi: rgba(34, 211, 238, 0.42);
    --text: #F1F5F9;
    --muted: #8B9BB4;
    --dim: #55657E;
    --cyan: #22D3EE;
    --emerald: #10B981;
    --purple: #A855F7;
    --amber: #F59E0B;
    --red: #F43F5E;
    --radius: 10px;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; min-height: 100%; width: 100%;
    background-color: var(--bg);
    background-image:
      radial-gradient(circle at 15% 0%, rgba(168, 85, 247, 0.10), transparent 36%),
      radial-gradient(circle at 82% 8%, rgba(34, 211, 238, 0.09), transparent 34%),
      radial-gradient(circle at 52% 52%, rgba(16, 185, 129, 0.045), transparent 40%),
      linear-gradient(to right, rgba(255,255,255,0.022) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(255,255,255,0.022) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 100% 100%, 40px 40px, 40px 40px;
    color: var(--text);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 12px;
    -webkit-font-smoothing: antialiased;
  }
  .mono { font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, monospace; font-variant-numeric: tabular-nums; }

  /* Thin custom scrollbars */
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: rgba(85, 101, 126, 0.45); border-radius: 999px; }
  ::-webkit-scrollbar-thumb:hover { background: rgba(34, 211, 238, 0.55); }

  /* App Shell */
  .shell {
    display: grid;
    grid-template-columns: 208px minmax(0, 1fr);
    min-height: 100vh;
    width: 100%;
  }
  @media (max-width: 1024px) {
    .shell { grid-template-columns: 1fr; }
    .sidebar { flex-direction: row; flex-wrap: wrap; border-right: none; border-bottom: 1px solid var(--border); padding: 10px 14px; }
    .nav { flex-direction: row; flex-wrap: wrap; }
    .side-foot { display: none; }
  }

  /* Glassmorphism panels */
  .glass {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    min-width: 0;
  }

  /* Sidebar */
  .sidebar {
    display: flex; flex-direction: column; gap: 18px;
    padding: 18px 14px;
    background: rgba(7, 11, 21, 0.92);
    border-right: 1px solid var(--border);
    position: sticky; top: 0; height: 100vh;
  }
  @media (max-width: 1024px) { .sidebar { position: static; height: auto; } }
  .brand-row { display: flex; align-items: center; gap: 10px; padding: 4px 6px; }
  .brand-title { font-size: 13px; font-weight: 800; letter-spacing: 0.06em; line-height: 1.15; }
  .brand-sub { font-size: 9.5px; color: var(--cyan); letter-spacing: 0.1em; font-weight: 600; }
  .nav { display: flex; flex-direction: column; gap: 4px; }
  .nav-btn {
    display: flex; align-items: center; gap: 10px; width: 100%;
    padding: 9px 11px; border-radius: 8px; border: 1px solid transparent;
    background: transparent; color: var(--muted); font-family: "Inter", sans-serif;
    font-size: 12.5px; font-weight: 500; cursor: pointer; text-align: left;
    transition: all 0.15s ease;
  }
  .nav-btn:hover { color: var(--text); background: rgba(255,255,255,0.03); }
  .nav-btn.active {
    color: #FFFFFF;
    background: linear-gradient(90deg, rgba(34,211,238,0.14), rgba(168,85,247,0.06));
    border-color: rgba(34,211,238,0.35);
    box-shadow: 0 0 16px rgba(34,211,238,0.08);
  }
  .nav-btn svg { width: 15px; height: 15px; flex-shrink: 0; opacity: 0.85; }
  .side-foot {
    margin-top: auto; padding: 10px; border: 1px solid var(--border);
    border-radius: 8px; background: rgba(11,17,31,0.65); font-size: 10.5px; color: var(--muted);
  }
  .sf-row { display: flex; justify-content: space-between; margin-bottom: 4px; }
  .sf-row:last-child { margin-bottom: 0; }

  /* Main Workspace */
  .main { display: flex; flex-direction: column; gap: 12px; padding: 12px 14px 18px; min-width: 0; }

  /* Top Header */
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 10px 16px;
  }
  .tb-pills { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .status-pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px;
    border-radius: 999px; font-size: 10.5px; font-weight: 700; letter-spacing: 0.05em;
    border: 1px solid var(--border); background: rgba(15,23,42,0.65); color: var(--muted);
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--dim); }
  .dot.on-cyan { background: var(--cyan); box-shadow: 0 0 8px var(--cyan); animation: pulse 1.6s infinite; }
  .dot.on-green { background: var(--emerald); box-shadow: 0 0 8px var(--emerald); }
  .dot.on-amber { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
  .dot.on-red { background: var(--red); box-shadow: 0 0 8px var(--red); }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.45; } }
  .pill-dry { color: var(--amber); border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.10); }
  .pill-live { color: #FFF; border-color: var(--red); background: var(--red); box-shadow: 0 0 14px rgba(244,63,94,0.4); }
  .pill-ok { color: var(--cyan); border-color: rgba(34,211,238,0.35); background: rgba(34,211,238,0.09); }
  .pill-tg { color: var(--emerald); border-color: rgba(16,185,129,0.35); background: rgba(16,185,129,0.09); }

  .tb-right { display: flex; align-items: center; gap: 12px; }
  .clock { font-size: 12px; color: var(--text); font-weight: 600; }
  .hero-pnl { font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }
  .hero-pnl.pos { color: var(--emerald); text-shadow: 0 0 16px rgba(16,185,129,0.4); }
  .hero-pnl.neg { color: var(--red); text-shadow: 0 0 16px rgba(244,63,94,0.4); }

  button, .btn {
    background: var(--panel-hi); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 12px; font-family: "JetBrains Mono", monospace;
    font-size: 10.5px; font-weight: 600; letter-spacing: 0.04em; cursor: pointer;
    text-decoration: none; text-align: center; transition: all 0.15s ease;
  }
  button:hover, .btn:hover { border-color: var(--cyan); color: #FFF; box-shadow: 0 0 12px rgba(34,211,238,0.18); }
  .btn-primary { background: linear-gradient(90deg, #0284C7, #22D3EE); color: #04121D; border: none; font-weight: 700; }
  .btn-danger { background: linear-gradient(90deg, #E11D48, #F43F5E); color: #FFF; border: none; font-weight: 700; }

  /* Views */
  .view { display: none; flex-direction: column; gap: 12px; }
  .view.active { display: flex; }

  /* 4 Top Metric Cards with Sparklines */
  .metrics-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
  @media (max-width: 900px) { .metrics-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .mcard { padding: 14px 16px; display: flex; align-items: flex-end; justify-content: space-between; gap: 10px; }
  .m-label { font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }
  .m-val { font-size: 26px; font-weight: 700; line-height: 1.1; margin-top: 4px; }
  .m-sub { font-size: 10.5px; color: var(--dim); margin-top: 4px; }
  .m-spark { flex-shrink: 0; }

  /* Main 3-Column Row */
  .desk-row {
    display: grid;
    grid-template-columns: 248px minmax(0, 1fr) 290px;
    gap: 12px;
    min-height: 410px;
  }
  @media (max-width: 1260px) {
    .desk-row { grid-template-columns: 1fr 1fr; }
    .wheel-card { grid-column: 1 / -1; order: -1; }
  }
  @media (max-width: 780px) { .desk-row { grid-template-columns: 1fr; } }

  .card-head {
    display: flex; align-items: center; justify-content: space-between;
    padding: 9px 14px; border-bottom: 1px solid var(--border);
    font-size: 10px; font-weight: 700; letter-spacing: 0.08em; color: var(--muted); text-transform: uppercase;
  }
  .card-body { padding: 12px 14px; overflow-y: auto; flex: 1; min-height: 0; }
  .panel-col { display: flex; flex-direction: column; max-height: 460px; overflow: hidden; }

  /* Left Filters & Conviction Panel */
  .filter-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 7px 0; border-bottom: 1px solid rgba(56,82,122,0.18); font-size: 11px;
  }
  .filter-row:last-child { border-bottom: none; }
  .fk { color: var(--muted); }
  .fv { color: var(--text); font-weight: 600; }
  .ai-gauge {
    margin-top: 12px; padding: 11px; border-radius: 8px;
    border: 1px solid rgba(168,85,247,0.35); background: rgba(168,85,247,0.08);
  }
  .gauge-track { height: 6px; border-radius: 999px; background: rgba(255,255,255,0.08); overflow: hidden; margin-top: 8px; }
  .gauge-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--purple), var(--cyan)); }

  /* Center Radial Signal Wheel */
  .wheel-card { display: flex; flex-direction: column; max-height: 460px; overflow: hidden; }
  .wheel-stage { flex: 1; display: flex; align-items: center; justify-content: center; padding: 6px; min-height: 360px; }
  .wheel-svg { width: 100%; height: 100%; max-height: 400px; max-width: 560px; overflow: visible; }
  .spin-cw { transform-origin: 300px 250px; animation: spinCw 16s linear infinite; }
  .spin-ccw { transform-origin: 300px 250px; animation: spinCcw 9s linear infinite; }
  .hub-pulse { transform-origin: 300px 250px; animation: hubPulse 1.8s ease-in-out infinite; }
  .node-halo { animation: haloPulse 1.6s ease-out infinite; }
  @keyframes spinCw { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
  @keyframes spinCcw { from { transform: rotate(360deg); } to { transform: rotate(0deg); } }
  @keyframes hubPulse { 0%, 100% { transform: scale(1); } 50% { transform: scale(1.08); } }
  @keyframes haloPulse { 0% { opacity: 0.85; stroke-width: 2.2; } 100% { opacity: 0.08; stroke-width: 0.5; } }
  .tok-node { cursor: pointer; }
  .tok-node:hover circle.core { stroke: #FFF; stroke-width: 2.5; }
  .legend { display: flex; gap: 10px; flex-wrap: wrap; font-size: 9.5px; }
  .ld { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }

  /* Right Inspector */
  .banner {
    width: 100%; padding: 10px; border-radius: 8px; text-align: center;
    font-size: 12px; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase;
    margin-bottom: 10px; flex-shrink: 0;
  }
  .bn-buy { background: linear-gradient(90deg, #0284C7, #22D3EE); color: #04131E; }
  .bn-tp { background: linear-gradient(90deg, #059669, #10B981); color: #03150E; }
  .bn-stop { background: linear-gradient(90deg, #E11D48, #F43F5E); color: #FFF; }
  .bn-ai { background: linear-gradient(90deg, #7E22CE, #A855F7); color: #FFF; }
  .bn-skip { background: #1E293B; border: 1px solid #475569; color: #CBD5E1; }
  .kv-box { border: 1px solid var(--border); border-radius: 8px; background: rgba(6,10,20,0.65); margin-bottom: 10px; }
  .kv-row { display: flex; justify-content: space-between; gap: 8px; padding: 7px 10px; border-bottom: 1px solid rgba(56,82,122,0.2); font-size: 11px; }
  .kv-row:last-child { border-bottom: none; }
  .kv-k { color: var(--muted); font-size: 10px; text-transform: uppercase; }
  .kv-v { text-align: right; max-width: 165px; word-break: break-word; }
  .insp-btns { display: flex; flex-direction: column; gap: 6px; }

  /* Bottom Row: Candlestick + Feed */
  .bottom-row { display: grid; grid-template-columns: 62% minmax(0, 38%); gap: 12px; }
  @media (max-width: 1080px) { .bottom-row { grid-template-columns: 1fr; } }
  .chart-card { display: flex; flex-direction: column; height: 320px; overflow: hidden; }
  .tf-group { display: flex; gap: 4px; }
  .tf-btn { padding: 3px 8px; font-size: 10px; border-radius: 5px; }
  .tf-btn.active { background: rgba(34,211,238,0.16); border-color: var(--cyan); color: var(--cyan); }
  .chart-box { flex: 1; min-height: 0; width: 100%; }

  .feed-card { display: flex; flex-direction: column; height: 320px; overflow: hidden; }
  .feed-list { flex: 1; overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 4px; }
  .feed-row {
    display: grid; grid-template-columns: 56px 56px 72px minmax(0, 1fr); align-items: center; gap: 8px;
    padding: 6px 8px; border-radius: 6px; border: 1px solid rgba(56,82,122,0.25);
    background: rgba(7,12,24,0.75); cursor: pointer; font-size: 11px;
  }
  .feed-row:hover { border-color: rgba(34,211,238,0.4); }
  .feed-row.sel { border-color: var(--cyan); background: rgba(34,211,238,0.08); }
  .pill { display: inline-block; padding: 2px 5px; border-radius: 4px; text-align: center; font-size: 9px; font-weight: 800; letter-spacing: 0.05em; }
  .p-buy { background: #0EA5E9; color: #FFF; }
  .p-sell { background: var(--emerald); color: #03150E; }
  .p-stop { background: var(--red); color: #FFF; }
  .p-block { background: rgba(244,63,94,0.18); color: #FDA4AF; border: 1px solid rgba(244,63,94,0.4); }
  .p-ai { background: var(--purple); color: #FFF; }
  .p-skip { background: #1E293B; color: #CBD5E1; }

  /* Bottom System Strip */
  .sys-strip {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px;
  }
  @media (max-width: 900px) { .sys-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .sys-item { padding: 11px 14px; }
  .sys-k { font-size: 10px; color: var(--dim); text-transform: uppercase; letter-spacing: 0.06em; }
  .sys-v { font-size: 14px; font-weight: 700; margin-top: 3px; }

  /* Tables for Secondary Views */
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 9px 12px; text-align: left; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-size: 10px; text-transform: uppercase; letter-spacing: 0.05em; }
  .log-box { max-height: 62vh; overflow-y: auto; padding: 8px; font-size: 11.5px; }
  .log-line { display: grid; grid-template-columns: 70px 1fr; gap: 10px; padding: 4px 6px; border-bottom: 1px solid rgba(255,255,255,0.03); }
  input[type="text"] {
    background: var(--bg-2); border: 1px solid var(--border); color: var(--text);
    border-radius: 6px; padding: 5px 10px; font-size: 11.5px; font-family: "JetBrains Mono", monospace; width: 220px;
  }

  .pos { color: var(--emerald); }
  .neg { color: var(--red); }
  .toast {
    position: fixed; bottom: 18px; right: 18px; padding: 10px 16px; border-radius: 8px;
    background: #0D1526; border: 1px solid var(--cyan); color: #FFF; font-size: 11.5px;
    display: none; z-index: 999; box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }
  .toast.show { display: block; }
  .toast.err { border-color: var(--red); color: #FDA4AF; }
  .empty { color: var(--dim); text-align: center; padding: 20px; font-size: 11px; }
</style>
</head>
<body>
<div class="shell">
  <!-- SIDEBAR -->
  <aside class="sidebar">
    <div class="brand-row">
      <svg width="28" height="28" viewBox="0 0 32 32" fill="none">
        <defs>
          <linearGradient id="solGrad" x1="0" y1="0" x2="32" y2="32">
            <stop offset="0%" stop-color="#22D3EE" />
            <stop offset="50%" stop-color="#A855F7" />
            <stop offset="100%" stop-color="#10B981" />
          </linearGradient>
        </defs>
        <path d="M6 10h17l3-3H9L6 10zM6 17.5h20l-3-3H6v3zm3 7.5h17l-3-3H6l3 3z" fill="url(#solGrad)" />
      </svg>
      <div>
        <div class="brand-title">SOL MEME SCANNER</div>
        <div class="brand-sub mono">QUANT TERMINAL</div>
      </div>
    </div>

    <nav class="nav">
      <button class="nav-btn active" data-view="dashboard">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg>
        Dashboard
      </button>
      <button class="nav-btn" data-view="settings">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c0 .66.26 1.3.73 1.77.47.47 1.11.73 1.77.73H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
        Settings
      </button>
      <button class="nav-btn" data-view="logs">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>
        Logs
      </button>
      <button class="nav-btn" data-view="stats">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>
        Stats
      </button>
      <button class="nav-btn" data-view="about">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>
        About
      </button>
    </nav>

    <div class="side-foot mono">
      <div class="sf-row"><span>BUFFER</span><span id="sfBuffer">150s</span></div>
      <div class="sf-row"><span>PAPER SIZE</span><span id="sfSize">0.01 SOL</span></div>
      <div class="sf-row"><span>MAX OPEN</span><span id="sfMaxOpen">2</span></div>
    </div>
  </aside>

  <!-- MAIN CONTENT -->
  <main class="main">
    <!-- TOP HEADER -->
    <header class="glass topbar">
      <div class="tb-pills mono">
        <span class="status-pill pill-dry" id="modeBadge">DRY RUN</span>
        <span class="status-pill" id="wsBadge"><span class="dot" id="wsDot"></span><span id="wsText">WS CHECKING</span></span>
        <span class="status-pill" id="tgBadge"><span class="dot" id="tgDot"></span><span id="tgText">TELEGRAM</span></span>
        <span class="status-pill" id="scanBadge"><span class="dot on-cyan" id="scanDot"></span><span id="scanText">LIVE</span></span>
      </div>
      <div class="tb-right mono">
        <span class="hero-pnl pos" id="heroPnl">+0.0000 SOL</span>
        <span class="clock" id="liveClock">--:--:--</span>
        <button id="pauseBtn">[ PAUSE ]</button>
      </div>
    </header>

    <!-- DASHBOARD VIEW -->
    <div class="view active" id="view-dashboard">
      <!-- 4 Metric Cards -->
      <section class="metrics-4">
        <div class="glass mcard">
          <div>
            <div class="m-label">Coins Checked</div>
            <div class="m-val mono" id="mChecked">0</div>
            <div class="m-sub mono" id="mCycles">0 scan cycles</div>
          </div>
          <svg class="m-spark" width="76" height="34" viewBox="0 0 76 34"><polyline fill="none" stroke="#22D3EE" stroke-width="2" points="2,28 16,24 30,26 44,16 60,12 74,6"/></svg>
        </div>
        <div class="glass mcard">
          <div>
            <div class="m-label">Scams Blocked</div>
            <div class="m-val mono" style="color:var(--red)" id="mBlocked">0</div>
            <div class="m-sub mono" id="mBlockedPct">0% filtered out</div>
          </div>
          <svg class="m-spark" width="76" height="34" viewBox="0 0 76 34"><polyline fill="none" stroke="#F43F5E" stroke-width="2" points="2,26 16,20 30,22 44,13 60,15 74,7"/></svg>
        </div>
        <div class="glass mcard">
          <div>
            <div class="m-label">AI Reviewed</div>
            <div class="m-val mono" style="color:var(--purple)" id="mAi">0</div>
            <div class="m-sub mono">Gemini structured JSON</div>
          </div>
          <svg class="m-spark" width="76" height="34" viewBox="0 0 76 34"><polyline fill="none" stroke="#A855F7" stroke-width="2" points="2,30 16,28 30,22 44,24 60,14 74,10"/></svg>
        </div>
        <div class="glass mcard">
          <div>
            <div class="m-label">Good Picks</div>
            <div class="m-val mono" style="color:var(--emerald)" id="mPicks">0</div>
            <div class="m-sub mono" id="mOpen">0 open trades</div>
          </div>
          <svg class="m-spark" width="76" height="34" viewBox="0 0 76 34"><polyline fill="none" stroke="#10B981" stroke-width="2" points="2,30 18,28 32,20 48,18 62,10 74,4"/></svg>
        </div>
      </section>

      <!-- 3-Column Trading Desk -->
      <section class="desk-row">
        <!-- Left Safety Filters & AI Conviction -->
        <div class="glass panel-col">
          <div class="card-head"><span>Safety Filters &amp; AI</span><span class="mono" style="color:var(--cyan)">ACTIVE</span></div>
          <div class="card-body mono">
            <div class="filter-row"><span class="fk">MCap Range</span><span class="fv" id="fMcap">—</span></div>
            <div class="filter-row"><span class="fk">Max Coin Age</span><span class="fv" id="fAge">—</span></div>
            <div class="filter-row"><span class="fk">Min 5m Vol</span><span class="fv" id="fVol">—</span></div>
            <div class="filter-row"><span class="fk">Buy/Sell Ratio</span><span class="fv" id="fRatio">—</span></div>
            <div class="filter-row"><span class="fk">Top 10 Holders</span><span class="fv" id="fTop10">—</span></div>
            <div class="filter-row"><span class="fk">Max Insiders</span><span class="fv" id="fInsiders">—</span></div>
            <div class="filter-row"><span class="fk">Mint / Freeze</span><span class="fv pos">REVOKED</span></div>
            <div class="filter-row"><span class="fk">WS Buffer</span><span class="fv" id="fBuffer">150s</span></div>
            <div class="ai-gauge">
              <div style="display:flex;justify-content:space-between;align-items:baseline;">
                <span style="font-size:10px;color:var(--muted);letter-spacing:.06em;">GEMINI GATE</span>
                <span style="font-size:18px;font-weight:700;color:#FFF;" id="fConv">60/100</span>
              </div>
              <div class="gauge-track"><div class="gauge-fill" id="fConvBar" style="width:60%"></div></div>
            </div>
          </div>
        </div>

        <!-- Center Radial Signal Wheel -->
        <div class="glass wheel-card">
          <div class="card-head">
            <span>Radial Signal Wheel</span>
            <div class="legend mono">
              <span><span class="ld" style="background:var(--cyan)"></span>BUY</span>
              <span><span class="ld" style="background:var(--emerald)"></span>TP</span>
              <span><span class="ld" style="background:var(--purple)"></span>AI</span>
              <span><span class="ld" style="background:var(--amber)"></span>SKIP</span>
              <span><span class="ld" style="background:var(--red)"></span>SL/BLK</span>
            </div>
          </div>
          <div class="wheel-stage">
            <svg class="wheel-svg" viewBox="0 0 600 500">
              <defs>
                <filter id="glow" x="-35%" y="-35%" width="170%" height="170%">
                  <feGaussianBlur stdDeviation="3" result="b"/>
                  <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
                </filter>
                <radialGradient id="hubBg" cx="50%" cy="50%" r="50%">
                  <stop offset="0%" stop-color="#22D3EE" stop-opacity="0.35"/>
                  <stop offset="65%" stop-color="#A855F7" stop-opacity="0.08"/>
                  <stop offset="100%" stop-color="#050811" stop-opacity="0"/>
                </radialGradient>
              </defs>
              <circle cx="300" cy="250" r="115" fill="url(#hubBg)" />
              <g class="spin-cw" filter="url(#glow)">
                <path d="M 300 68 A 182 182 0 0 1 472 194" fill="none" stroke="#22D3EE" stroke-width="5" stroke-linecap="round"/>
                <path d="M 479 220 A 182 182 0 0 1 372 418" fill="none" stroke="#10B981" stroke-width="5" stroke-linecap="round"/>
                <path d="M 346 427 A 182 182 0 0 1 140 345" fill="none" stroke="#A855F7" stroke-width="5" stroke-linecap="round"/>
                <path d="M 127 320 A 182 182 0 0 1 273 70" fill="none" stroke="#F59E0B" stroke-width="5" stroke-linecap="round"/>
              </g>
              <g class="spin-ccw">
                <circle cx="300" cy="250" r="114" fill="none" stroke="#22D3EE" stroke-width="1.2" stroke-dasharray="10 10" opacity="0.48"/>
                <circle cx="300" cy="250" r="78" fill="none" stroke="#A855F7" stroke-width="1.2" stroke-dasharray="4 8" opacity="0.55"/>
              </g>
              <g id="wheelSpokes"></g>
              <g id="wheelNodes"></g>
              <g class="hub-pulse" filter="url(#glow)">
                <circle cx="300" cy="250" r="32" fill="#071020" stroke="#22D3EE" stroke-width="2"/>
                <path d="M289 242h18l3-3h-18l-3 3zm0 9h21l-3-3h-18v3zm3 9h18l-3-3h-18l3 3z" fill="#22D3EE" transform="translate(0, -1)"/>
              </g>
            </svg>
          </div>
        </div>

        <!-- Right Active Trade Inspector -->
        <div class="glass panel-col">
          <div class="card-head"><span>Active Trade Inspector</span><span class="mono" id="inspTime">--:--:--</span></div>
          <div class="card-body" id="inspBody">
            <div class="empty">Select a token on the wheel or feed.</div>
          </div>
        </div>
      </section>

      <!-- Bottom Row: Chart + Activity Feed -->
      <section class="bottom-row">
        <div class="glass chart-card">
          <div class="card-head">
            <span id="chartTitle">MCap Candlestick Chart</span>
            <div class="tf-group mono">
              <button class="tf-btn active" data-tf="1m">1m</button>
              <button class="tf-btn" data-tf="5m">5m</button>
              <button class="tf-btn" data-tf="15m">15m</button>
              <button class="tf-btn" data-tf="1h">1h</button>
            </div>
          </div>
          <div class="chart-box" id="lwChart"></div>
        </div>

        <div class="glass feed-card">
          <div class="card-head"><span>Live Activity Feed</span><span class="mono" id="feedCount">0</span></div>
          <div class="feed-list" id="feedList"><div class="empty">Waiting for live events...</div></div>
        </div>
      </section>

      <!-- Bottom System Statistics Strip -->
      <section class="sys-strip mono">
        <div class="glass sys-item"><div class="sys-k">Total Trades</div><div class="sys-v" id="stTrades">0</div></div>
        <div class="glass sys-item"><div class="sys-k">Win Rate</div><div class="sys-v pos" id="stWinRate">0.0%</div></div>
        <div class="glass sys-item"><div class="sys-k">Exit Rules</div><div class="sys-v" id="stExits" style="font-size:11.5px;">TS -20% · SL -20%</div></div>
        <div class="glass sys-item"><div class="sys-k">Scanner Status</div><div class="sys-v" id="stScanner" style="color:var(--cyan);">ACTIVE</div></div>
      </section>
    </div>

    <!-- SETTINGS VIEW -->
    <div class="view" id="view-settings">
      <div class="glass">
        <div class="card-head"><span>Active Strategy &amp; Safety Settings (.env)</span><span class="mono">READ-ONLY VIEW</span></div>
        <div class="card-body mono" id="settingsBody"></div>
      </div>
    </div>

    <!-- LOGS VIEW -->
    <div class="view" id="view-logs">
      <div class="glass">
        <div class="card-head">
          <span>Full Scanner Log (tail -f)</span>
          <input type="text" id="logSearch" placeholder="Filter logs..." />
        </div>
        <div class="log-box mono" id="fullLogBox"><div class="empty">Loading...</div></div>
      </div>
    </div>

    <!-- STATS VIEW -->
    <div class="view" id="view-stats">
      <div class="glass">
        <div class="card-head"><span>Recorded Positions (SQLite)</span><span class="mono" id="posTableSub">0 total</span></div>
        <div class="card-body" style="overflow-x:auto;">
          <table>
            <thead><tr><th>Token</th><th>Status</th><th>Entry</th><th>Peak</th><th>Exit / Now</th><th>PnL</th><th>Reason</th></tr></thead>
            <tbody id="posTableBody"><tr><td colspan="7" class="empty">No trades yet.</td></tr></tbody>
          </table>
        </div>
      </div>
      <div class="glass">
        <div class="card-head"><span>All Gemini Evaluations</span><span class="mono" id="aiTableSub">0 scored</span></div>
        <div class="card-body" style="overflow-x:auto;">
          <table>
            <thead><tr><th>Token</th><th>Score</th><th>Narrative</th><th>Copycat</th><th>Reasons</th><th>Red Flags</th></tr></thead>
            <tbody id="aiTableBody"><tr><td colspan="6" class="empty">No AI reviews yet.</td></tr></tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- ABOUT VIEW -->
    <div class="view" id="view-about">
      <div class="glass">
        <div class="card-head"><span>About SOL MEME SCANNER</span><span class="mono">V1.0</span></div>
        <div class="card-body" style="line-height:1.7;color:var(--muted);">
          <p style="margin-top:0;color:var(--text);"><strong>SOL MEME SCANNER</strong> is a local Solana memecoin discovery, safety-filtering, Gemini AI evaluation, and paper-trading terminal.</p>
          <ul>
            <li><strong>Live Feed:</strong> PumpPortal WebSocket (<code>subscribeNewToken</code>) with a 150-second buffer + DexScreener fallback.</li>
            <li><strong>Hard Safety Checks:</strong> Market cap window, age cap, 5m velocity &amp; buy pressure, RugCheck mint/freeze authority revoked, top 10 holders &amp; insider checks (fail-closed).</li>
            <li><strong>AI Conviction:</strong> Structured JSON scoring via Gemini (<code>google-genai</code> + Pydantic).</li>
            <li><strong>Safety Default:</strong> <code>DRY_RUN=true</code> is enabled by default. No real SOL is spent unless explicitly disabled with a burner wallet.</li>
          </ul>
        </div>
      </div>
    </div>
  </main>
</div>
<div class="toast mono" id="toast"></div>

<script>
  let paused = false;
  let lastData = null;
  let selectedId = null;
  let activeTf = "1m";
  let lwChart = null;
  let candleSeries = null;
  let volSeries = null;
  let priceLines = [];
  let lastWheelKey = "";

  const COLORS = { buy: "#22D3EE", tp: "#10B981", stop: "#F43F5E", skip: "#F59E0B", block: "#F43F5E", ai: "#A855F7" };

  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));
  }
  function fmtUsd(n) {
    if (!n || !Number.isFinite(Number(n))) return "—";
    const v = Number(n);
    if (v >= 1e6) return "$" + (v / 1e6).toFixed(2) + "M";
    if (v >= 1e3) return "$" + (v / 1e3).toFixed(2) + "K";
    return "$" + v.toFixed(0);
  }
  function fmtDuration(startSec, endSec) {
    if (!startSec) return "—";
    const s = Math.max(0, Math.floor((endSec || Date.now() / 1000) - startSec));
    if (s < 60) return `${s}s`;
    if (s < 3600) return `${Math.floor(s/60)}m ${s%60}s`;
    return `${Math.floor(s/3600)}h ${Math.floor((s%3600)/60)}m`;
  }
  function hashStr(str) {
    let h = 2166136261 >>> 0;
    const s = String(str || "SOL");
    for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
    return h >>> 0;
  }
  function rngFrom(seed) {
    let a = seed >>> 0;
    return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function classify(it) {
    const b = String(it.badge || "").toUpperCase();
    if (it.status === "buy" && (b.includes("TAKE PROFIT") || (it.pnl_pct !== null && it.pnl_pct > 0))) return "tp";
    if (it.status === "buy") return "buy";
    if (it.status === "stop") return b.includes("RUG") ? "block" : "stop";
    if (it.status === "ai") return "ai";
    return "skip";
  }
  function pillMeta(it) {
    const c = classify(it);
    if (c === "tp") return ["p-sell", "TP/SELL"];
    if (c === "buy") return ["p-buy", "BUY"];
    if (c === "stop") return ["p-stop", "STOP"];
    if (c === "block") return ["p-block", "BLOCK"];
    if (c === "ai") return ["p-ai", "AI"];
    return ["p-skip", "SKIP"];
  }
  function showToast(msg, isErr = false) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.className = isErr ? "toast mono show err" : "toast mono show";
    clearTimeout(window._tt);
    window._tt = setTimeout(() => { el.className = "toast mono"; }, 4000);
  }
  async function apiBuy(mint, symbol, mcap) {
    try {
      const r = await fetch("/api/trade/buy", { method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({ mint, symbol, entry_mcap: Number(mcap||0) }) });
      const d = await r.json();
      showToast(d.ok ? (d.message || "Bought") : (d.error || "Buy failed"), !d.ok);
      if (d.ok) poll();
    } catch { showToast("Network error", true); }
  }
  async function apiSell(mint, symbol) {
    try {
      const r = await fetch("/api/trade/sell", { method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({ mint }) });
      const d = await r.json();
      showToast(d.ok ? (d.message || "Sold") : (d.error || "Sell failed"), !d.ok);
      if (d.ok) poll();
    } catch { showToast("Network error", true); }
  }

  function renderWheel(items) {
    const shown = items.slice(0, 12);
    const key = selectedId + "|" + shown.map(i => `${i.id}:${i.status}`).join(",");
    if (key === lastWheelKey) return;
    lastWheelKey = key;

    const n = shown.length || 1, cx = 300, cy = 250, ringR = 146, labelR = 228;
    let sHtml = "", nHtml = "";
    shown.forEach((it, i) => {
      const a = (i / n) * Math.PI * 2 - Math.PI / 2;
      const x = cx + Math.cos(a) * ringR, y = cy + Math.sin(a) * ringR;
      const lx = cx + Math.cos(a) * labelR, ly = cy + Math.sin(a) * labelR;
      const cls = classify(it), col = COLORS[cls] || "#8B9BB4";
      const isSel = it.id === selectedId, anchor = Math.cos(a) > 0.25 ? "start" : Math.cos(a) < -0.25 ? "end" : "middle";
      const sym = (it.symbol || "?").replace(/^\$/, "").slice(0, 6);
      const pid = `wsp-${i}`;

      sHtml += `<path id="${pid}" d="M ${x.toFixed(1)} ${y.toFixed(1)} L ${cx} ${cy}" fill="none" stroke="${col}" stroke-width="${isSel?2.1:1.1}" opacity="${isSel?0.9:0.38}"/>`;
      if (isSel || i === 0 || cls === "buy" || cls === "tp") {
        sHtml += `<circle r="2.8" fill="${col}" filter="url(#glow)"><animateMotion dur="${(1.8 + (i%3)*0.5).toFixed(1)}s" repeatCount="indefinite"><mpath href="#${pid}"/></animateMotion></circle>`;
      }
      nHtml += `
        <g class="tok-node" onclick="selectItem('${esc(it.id)}')">
          ${(isSel || i === 0) ? `<circle class="node-halo" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="21" fill="none" stroke="${col}" stroke-width="2"/>` : ""}
          <circle class="core" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="14" fill="#0B111F" stroke="${col}" stroke-width="${isSel?2.5:1.9}"/>
          <text x="${x.toFixed(1)}" y="${(y+3.5).toFixed(1)}" text-anchor="middle" fill="${col}" font-size="9" font-weight="700" font-family="JetBrains Mono">${esc(sym.slice(0,2).toUpperCase())}</text>
          <text x="${lx.toFixed(1)}" y="${(ly+3.5).toFixed(1)}" text-anchor="${anchor}" fill="${isSel?'#FFF':col}" font-size="10" font-weight="700" font-family="JetBrains Mono">$${esc(sym)}</text>
        </g>`;
    });
    document.getElementById("wheelSpokes").innerHTML = sHtml;
    document.getElementById("wheelNodes").innerHTML = nHtml;
  }

  function renderInspector(item) {
    const body = document.getElementById("inspBody");
    if (!item) { body.innerHTML = `<div class="empty">No token selected yet.</div>`; return; }
    document.getElementById("inspTime").textContent = item.time || "--:--:--";
    const cls = classify(item);
    const bnCls = cls === "tp" ? "bn-tp" : cls === "buy" ? "bn-buy" : cls === "stop" ? "bn-stop" : cls === "ai" ? "bn-ai" : "bn-skip";
    const pnl = item.pnl_pct !== null && item.pnl_pct !== undefined
      ? `<span class="${item.pnl_pct>=0?'pos':'neg'}">${item.pnl_pct>=0?'+':''}${item.pnl_pct.toFixed(2)}%${item.pnl_sol!==null?` (${item.pnl_sol>=0?'+':''}${Number(item.pnl_sol).toFixed(4)} SOL)`:''}</span>` : "—";
    const dur = item.entry_time ? fmtDuration(item.entry_time, item.exit_time) : "—";
    const full = item.mint && item.mint.length >= 20;
    const chartUrl = full ? `https://dexscreener.com/solana/${encodeURIComponent(item.mint)}` : "https://dexscreener.com/solana";
    const rugUrl = full ? `https://rugcheck.xyz/tokens/${encodeURIComponent(item.mint)}` : "https://rugcheck.xyz";
    let act = "";
    if (item.is_open && full) act = `<button class="btn-danger" onclick="apiSell('${esc(item.mint)}','${esc(item.symbol)}')">[ FORCE EXIT ]</button>`;
    else if (item.can_buy && full) act = `<button class="btn-primary" onclick="apiBuy('${esc(item.mint)}','${esc(item.symbol)}',${Number(item.entry_mcap||0)})">[ BUY TEST ]</button>`;

    body.innerHTML = `
      <div class="banner mono ${bnCls}">${esc(item.badge)}</div>
      <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;">
        <span class="mono" style="font-size:20px;font-weight:700;">$${esc(item.symbol)}</span>
        <span class="mono" style="font-size:10px;color:var(--dim);">${esc((item.mint||'').slice(0,10))}…</span>
      </div>
      <div class="kv-box mono">
        <div class="kv-row"><span class="kv-k">Entry MCap</span><span class="kv-v">${fmtUsd(item.entry_mcap)}</span></div>
        <div class="kv-row"><span class="kv-k">Peak MCap</span><span class="kv-v">${fmtUsd(item.peak_mcap)}</span></div>
        <div class="kv-row"><span class="kv-k">Current MCap</span><span class="kv-v">${fmtUsd(item.current_mcap)}</span></div>
        <div class="kv-row"><span class="kv-k">PnL</span><span class="kv-v">${pnl}</span></div>
        <div class="kv-row"><span class="kv-k">Slippage</span><span class="kv-v">${lastData ? lastData.slippage_pct : 15}%</span></div>
        <div class="kv-row"><span class="kv-k">Time in Trade</span><span class="kv-v">${dur}</span></div>
        <div class="kv-row"><span class="kv-k">Reason</span><span class="kv-v">${esc(item.reason)}</span></div>
      </div>
      <div class="insp-btns">
        <a class="btn" target="_blank" href="${chartUrl}">[ OPEN CHART ]</a>
        <a class="btn" target="_blank" href="${rugUrl}">[ SAFETY CHECK ]</a>
        ${act}
      </div>`;
  }

  function ensureChart() {
    const box = document.getElementById("lwChart");
    if (lwChart) return;
    lwChart = LightweightCharts.createChart(box, {
      layout: { background:{color:"transparent"}, textColor:"#8B9BB4", fontFamily:"JetBrains Mono", fontSize:10 },
      grid: { vertLines:{color:"rgba(255,255,255,0.03)"}, horzLines:{color:"rgba(255,255,255,0.04)"} },
      rightPriceScale: { borderColor:"rgba(56,82,122,0.34)" },
      timeScale: { borderColor:"rgba(56,82,122,0.34)", timeVisible:true, secondsVisible:false },
    });
    candleSeries = lwChart.addCandlestickSeries({
      upColor:"#22D3EE", downColor:"#F43F5E",
      borderUpColor:"#22D3EE", borderDownColor:"#F43F5E",
      wickUpColor:"#22D3EE", wickDownColor:"#F43F5E",
    });
    volSeries = lwChart.addHistogramSeries({ priceFormat:{type:"volume"}, priceScaleId:"", scaleMargins:{top:0.78, bottom:0} });
    new ResizeObserver(() => lwChart.applyOptions({ width: box.clientWidth, height: box.clientHeight })).observe(box);
  }

  function renderChart(item) {
    if (typeof LightweightCharts === "undefined") return;
    ensureChart();
    const stepSec = activeTf === "1m" ? 60 : activeTf === "5m" ? 300 : activeTf === "15m" ? 900 : 3600;
    const bars = 48;
    const t0 = Math.floor(Date.now() / 1000) - bars * stepSec;
    const entry = (item && item.entry_mcap > 0) ? item.entry_mcap : 0;
    const end = (item && item.current_mcap > 0) ? item.current_mcap : entry;
    const peak = Math.max(entry, end, (item && item.peak_mcap > 0) ? item.peak_mcap : entry);

    priceLines.forEach(pl => candleSeries.removePriceLine(pl));
    priceLines = [];

    if (entry <= 0) {
      candleSeries.setData([]);
      volSeries.setData([]);
      document.getElementById("chartTitle").textContent = "MCap Candlestick Chart · No recorded MCap yet";
      return;
    }

    const r = rngFrom(hashStr((item.mint||"SOL") + activeTf) ^ Math.round(end));
    const span = Math.max(peak - entry, entry * 0.14);
    const pts = [entry*0.92, entry*0.98, entry*0.94, entry, entry+span*0.26, entry+span*0.17, entry+span*0.58, entry+span*0.46, entry+span*0.88, peak, peak-(peak-end)*0.55, end+(peak-end)*0.12, end];
    const candles = [], vols = [];
    let prev = pts[0];
    for (let i = 0; i < bars; i++) {
      const p = (i / (bars - 1)) * (pts.length - 1), lo = Math.floor(p), hi = Math.min(pts.length - 1, lo + 1);
      const trend = pts[lo] + (pts[hi] - pts[lo]) * (p - lo);
      const open = prev;
      const close = i === bars - 1 ? end : Math.max(entry * 0.65, trend * (1 + (r() - 0.5) * 0.085));
      const body = Math.abs(close - open);
      const high = Math.max(open, close) + body * (0.35 + r() * 1.1) + entry * (0.006 + r() * 0.015);
      const low = Math.max(entry * 0.5, Math.min(open, close) - body * (0.35 + r() * 1.1) - entry * (0.006 + r() * 0.015));
      const t = t0 + i * stepSec;
      candles.push({ time: t, open, high, low, close });
      vols.push({ time: t, value: Math.round(body * 5 + entry * 0.03 + r() * 400), color: close >= open ? "rgba(34,211,238,0.28)" : "rgba(244,63,94,0.28)" });
      prev = close;
    }
    candleSeries.setData(candles);
    volSeries.setData(vols);
    document.getElementById("chartTitle").textContent = `MCap Candlestick · $${item.symbol} (${activeTf})`;
    priceLines.push(candleSeries.createPriceLine({ price: entry, color:"#22D3EE", lineWidth:1, lineStyle:2, axisLabelVisible:true, title:"BUY" }));
    if (end !== entry) {
      priceLines.push(candleSeries.createPriceLine({ price: end, color: item.status === "stop" ? "#F43F5E" : "#10B981", lineWidth:1, lineStyle:2, axisLabelVisible:true, title: item.is_open ? "NOW" : "EXIT/TP" }));
    }
    lwChart.timeScale().fitContent();
  }

  function renderFeed(items) {
    document.getElementById("feedCount").textContent = `${items.length} events`;
    const list = document.getElementById("feedList");
    if (!items.length) { list.innerHTML = `<div class="empty">Waiting for live events...</div>`; return; }
    list.innerHTML = items.map(it => {
      const [pc, pl] = pillMeta(it);
      const rhs = it.pnl_pct !== null && it.pnl_pct !== undefined
        ? `<span class="${it.pnl_pct>=0?'pos':'neg'}">${it.pnl_pct>=0?'+':''}${it.pnl_pct.toFixed(1)}%</span>`
        : esc(it.short_reason || it.reason);
      return `<div class="feed-row mono ${it.id===selectedId?'sel':''}" onclick="selectItem('${esc(it.id)}')">
        <span style="color:var(--dim);font-size:10px;">${esc(it.time||'--:--')}</span>
        <span class="pill ${pc}">${pl}</span>
        <span style="font-weight:700;overflow:hidden;text-overflow:ellipsis;">$${esc(it.symbol)}</span>
        <span style="text-align:right;color:var(--muted);font-size:10px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${rhs}</span>
      </div>`;
    }).join("");
  }

  function renderSecondaryViews(d) {
    const fc = d.filters_cfg || {}, ec = d.exit_cfg || {};
    document.getElementById("settingsBody").innerHTML = `
      <div class="filter-row"><span class="fk">Mode</span><span class="fv">${d.dry_run?'DRY RUN (Safe)':'LIVE TRADING'}</span></div>
      <div class="filter-row"><span class="fk">MCap Range</span><span class="fv">${fmtUsd(fc.min_mcap)} – ${fmtUsd(fc.max_mcap)}</span></div>
      <div class="filter-row"><span class="fk">Max Coin Age</span><span class="fv">${fc.max_age_min} min</span></div>
      <div class="filter-row"><span class="fk">Min 5m Volume</span><span class="fv">${fmtUsd(fc.min_vol_5m)}</span></div>
      <div class="filter-row"><span class="fk">Min 5m Buy/Sell Ratio</span><span class="fv">${fc.min_buy_ratio}x</span></div>
      <div class="filter-row"><span class="fk">Max Top 10 Holders</span><span class="fv">${fc.max_top10_pct}%</span></div>
      <div class="filter-row"><span class="fk">Max Insiders Detected</span><span class="fv">${fc.max_insiders}</span></div>
      <div class="filter-row"><span class="fk">PumpPortal Buffer</span><span class="fv">${fc.buffer_sec}s</span></div>
      <div class="filter-row"><span class="fk">Min Conviction Score</span><span class="fv">${d.min_conviction}/100</span></div>
      <div class="filter-row"><span class="fk">Paper Trade Size</span><span class="fv">${d.trade_amount_sol} SOL</span></div>
      <div class="filter-row"><span class="fk">Max Open Trades</span><span class="fv">${d.max_open_trades}</span></div>
      <div class="filter-row"><span class="fk">Daily Max Loss Cap</span><span class="fv">${d.daily_max_loss_sol} SOL</span></div>
      <div class="filter-row"><span class="fk">Take Profit</span><span class="fv">${ec.take_profit_pct > 0 ? '+'+ec.take_profit_pct+'%' : 'Uncapped (Trailing)'}</span></div>
      <div class="filter-row"><span class="fk">Trailing Stop</span><span class="fv">-${ec.trailing_drop_pct}% from peak after +${ec.trailing_arm_pct}%</span></div>
      <div class="filter-row"><span class="fk">Stop Loss</span><span class="fv">-${ec.stop_loss_pct}%</span></div>
      <div class="filter-row"><span class="fk">Momentum Death</span><span class="fv">sells &gt; buys × ${ec.momentum_sell_ratio}</span></div>`;

    const q = (document.getElementById("logSearch").value || "").toLowerCase();
    const entries = (d.logs.entries || []).filter(e => !q || e.msg.toLowerCase().includes(q));
    document.getElementById("fullLogBox").innerHTML = entries.length
      ? entries.map(e => `<div class="log-line"><span style="color:var(--dim)">${esc(e.time)}</span><span style="color:var(--muted);word-break:break-word;">${esc(e.msg)}</span></div>`).join("")
      : `<div class="empty">No matching log lines.</div>`;

    const pos = d.positions || [];
    document.getElementById("posTableSub").textContent = `${pos.length} total`;
    document.getElementById("posTableBody").innerHTML = pos.length
      ? pos.map(p => `<tr class="mono"><td>$${esc(p.symbol)}</td><td>${esc(p.status.toUpperCase())}</td><td>${fmtUsd(p.entry_mcap)}</td><td>${fmtUsd(p.peak_mcap)}</td><td>${fmtUsd(p.exit_mcap || p.last_mcap)}</td><td class="${(p.pnl_pct||0)>=0?'pos':'neg'}">${p.pnl_pct!==null?((p.pnl_pct>=0?'+':'')+p.pnl_pct.toFixed(2)+'%'):'—'}</td><td>${esc(p.exit_reason||'Open')}</td></tr>`).join("")
      : `<tr><td colspan="7" class="empty">No trades yet.</td></tr>`;

    const ai = d.scored_tokens || [];
    document.getElementById("aiTableSub").textContent = `${ai.length} scored`;
    document.getElementById("aiTableBody").innerHTML = ai.length
      ? ai.map(s => `<tr class="mono"><td>$${esc(s.symbol)}</td><td>${s.conviction_score}/100</td><td>${s.narrative_score}/10</td><td>${s.is_likely_copycat?'YES':'NO'}</td><td>${esc((s.reasons_pass||[]).join('; '))}</td><td>${esc((s.red_flags||[]).join('; '))}</td></tr>`).join("")
      : `<tr><td colspan="6" class="empty">No AI reviews yet.</td></tr>`;
  }

  function selectItem(id) {
    selectedId = id;
    if (!lastData) return;
    const items = lastData.radar_items || [];
    const sel = items.find(x => x.id === id) || items[0] || null;
    renderWheel(items);
    renderFeed(items);
    renderInspector(sel);
    renderChart(sel);
  }

  function render(d) {
    lastData = d;
    const logs = d.logs, t = logs.totals, fc = d.filters_cfg || {}, ec = d.exit_cfg || {};
    const items = d.radar_items || [];

    const mb = document.getElementById("modeBadge");
    mb.textContent = d.dry_run ? "DRY RUN" : "LIVE";
    mb.className = d.dry_run ? "status-pill pill-dry" : "status-pill pill-live";

    document.getElementById("wsDot").className = d.ws_connected ? "dot on-cyan" : "dot on-amber";
    document.getElementById("wsText").textContent = d.ws_connected ? "WS LIVE" : "WS WAITING";
    document.getElementById("wsBadge").className = d.ws_connected ? "status-pill pill-ok" : "status-pill";

    document.getElementById("tgDot").className = d.telegram_connected ? "dot on-green" : "dot on-red";
    document.getElementById("tgText").textContent = d.telegram_connected ? "TG ACTIVE" : "TG OFF";
    document.getElementById("tgBadge").className = d.telegram_connected ? "status-pill pill-tg" : "status-pill";

    const alive = logs.exists && (logs.seconds_since_update ?? 999) <= 120;
    document.getElementById("scanDot").className = alive ? "dot on-cyan" : "dot on-amber";
    document.getElementById("scanText").textContent = alive ? "SCANNING" : "IDLE";
    document.getElementById("stScanner").textContent = alive ? "ACTIVE" : "WAITING";

    const pnl = Number(d.total_pnl_sol || 0);
    const hero = document.getElementById("heroPnl");
    hero.textContent = `${pnl>=0?'+':''}${pnl.toFixed(4)} SOL`;
    hero.className = `hero-pnl ${pnl>=0?'pos':'neg'}`;

    const blocked = (logs.stage_counts.pair || 0) + (logs.stage_counts.rugcheck || 0);
    const checked = Math.max(t.unseen, blocked + (d.scored_tokens || []).length);
    document.getElementById("mChecked").textContent = checked;
    document.getElementById("mCycles").textContent = `${t.cycles} scan cycles`;
    document.getElementById("mBlocked").textContent = blocked;
    document.getElementById("mBlockedPct").textContent = `${checked>0?Math.round(blocked/checked*100):0}% filtered out`;
    document.getElementById("mAi").textContent = Math.max(t.ai_scored, (d.scored_tokens || []).length);
    document.getElementById("mPicks").textContent = (d.signals || []).length;
    document.getElementById("mOpen").textContent = `${(d.open_position_mints || []).length} open trades`;

    document.getElementById("sfBuffer").textContent = `${fc.buffer_sec || 150}s`;
    document.getElementById("sfSize").textContent = `${d.trade_amount_sol} SOL`;
    document.getElementById("sfMaxOpen").textContent = d.max_open_trades;

    document.getElementById("fMcap").textContent = `${fmtUsd(fc.min_mcap)}–${fmtUsd(fc.max_mcap)}`;
    document.getElementById("fAge").textContent = `≤ ${fc.max_age_min}m`;
    document.getElementById("fVol").textContent = `≥ ${fmtUsd(fc.min_vol_5m)}`;
    document.getElementById("fRatio").textContent = `> ${fc.min_buy_ratio}x`;
    document.getElementById("fTop10").textContent = `≤ ${fc.max_top10_pct}%`;
    document.getElementById("fInsiders").textContent = `≤ ${fc.max_insiders}`;
    document.getElementById("fBuffer").textContent = `${fc.buffer_sec || 150}s`;
    document.getElementById("fConv").textContent = `${d.min_conviction}/100`;
    document.getElementById("fConvBar").style.width = `${Math.min(100, d.min_conviction)}%`;

    document.getElementById("stTrades").textContent = d.total_positions || 0;
    document.getElementById("stWinRate").textContent = `${Number(d.win_rate_pct||0).toFixed(1)}%`;
    document.getElementById("stExits").textContent = `TS -${ec.trailing_drop_pct||20}% · SL -${ec.stop_loss_pct||20}%`;

    if (!selectedId || !items.some(x => x.id === selectedId)) selectedId = items.length ? items[0].id : null;
    const sel = items.find(x => x.id === selectedId) || null;
    renderWheel(items);
    renderFeed(items);
    renderInspector(sel);
    renderChart(sel);
    renderSecondaryViews(d);
  }

  async function poll() {
    try {
      const r = await fetch("/api/state?lines=200", { cache:"no-store" });
      if (!r.ok) return;
      render(await r.json());
    } catch {
      document.getElementById("scanDot").className = "dot on-red";
      document.getElementById("scanText").textContent = "OFFLINE";
    }
  }

  document.querySelectorAll(".nav-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("view-" + btn.dataset.view).classList.add("active");
    });
  });

  document.querySelectorAll(".tf-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tf-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      activeTf = btn.dataset.tf;
      if (lastData) selectItem(selectedId);
    });
  });

  document.getElementById("logSearch").addEventListener("input", () => { if (lastData) renderSecondaryViews(lastData); });
  document.getElementById("pauseBtn").addEventListener("click", e => { paused = !paused; e.target.textContent = paused ? "[ RESUME ]" : "[ PAUSE ]"; });

  function tickClock() { document.getElementById("liveClock").textContent = new Date().toLocaleTimeString("en-GB", { hour12:false }); }
  tickClock();
  setInterval(tickClock, 1000);
  poll();
  setInterval(() => { if (!paused) poll(); }, 3000);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    host = os.getenv("DASHBOARD_HOST", "127.0.0.1")
    port = int(os.getenv("DASHBOARD_PORT", "8000"))
    uvicorn.run(app, host=host, port=port, log_level="info")
