"""Beginner-friendly monochrome web dashboard for the Solana Memecoin Scanner."""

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
        "/home/koffeee/.gemini/antigravity/brain/b4abf590-2007-4cad-b578-75eeb2c070f1/.system_generated/tasks/task-121.log",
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

app = FastAPI(title="Solana Memecoin Scanner")


def _normalize_skip_reason(reason: str) -> str:
    low = reason.lower()
    if "already pumped" in low:
        return "Already pumped (over $60K)"
    if "market cap" in low:
        return "Too small (under $8K)"
    if "token age" in low:
        return "Too old (over 30 min)"
    if "vertical candle" in low or "5m price change" in low:
        return "Spiked too fast (+150% in 5m)"
    if "5m volume" in low:
        return "Too quiet (under $3K in 5m)"
    if "weak 5m buy pressure" in low:
        return "Not enough buyers (5m)"
    if "liquidity missing" in low:
        return "No real money in pool"
    if "graphinsidersdetected" in low:
        return "Too many insiders"
    if "insider/bundler network" in low:
        return "Coordinated insider wallets"
    if "insider/bundler risk" in low:
        return "Insider / bundler warning"
    if "top 10 holders" in low:
        return "Top 10 wallets own too much"
    if "mint authority" in low:
        return "Creator can print more coins"
    if "freeze authority" in low:
        return "Creator can freeze wallets"
    if "creator history of rugged" in low:
        return "Creator rugged before"
    if "critical/danger risks" in low:
        return "Major safety warning"
    if "flagged as rugged" in low:
        return "Confirmed scam / rug"
    if "missing or errored" in low:
        return "Safety check unavailable"
    return reason[:48]


def _parse_logs(log_path: Path, max_lines: int = 200) -> dict[str, Any]:
    if not log_path.exists():
        return {
            "exists": False,
            "path": str(log_path),
            "last_update_ts": None,
            "seconds_since_update": None,
            "entries": [],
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
            if skip_match:
                stage = skip_match.group("stage")
                reason = skip_match.group("reason")
                stage_counts[stage] += 1
                skip_reasons[_normalize_skip_reason(reason)] += 1
                category = f"skip_{stage}"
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
            WHERE conviction_score >= 70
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
        summary = reasons[0] if reasons else "Passed all safety checks and scored 70+ by AI."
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


@app.get("/api/status")
def api_status(lines: int = Query(default=200, ge=20, le=500)) -> JSONResponse:
    log_data = _parse_logs(DEFAULT_LOG_PATH, max_lines=lines)
    stats = get_stats(db_path=DEFAULT_DB_PATH)
    scored_tokens = _fetch_scored_tokens(DEFAULT_DB_PATH)
    scored_map = {t["mint"]: t for t in scored_tokens}
    signals = _fetch_signals(DEFAULT_DB_PATH, scored_map=scored_map)
    open_mints = _fetch_open_position_mints(DEFAULT_DB_PATH)
    positions = _fetch_positions(DEFAULT_DB_PATH)
    min_conviction = int(os.getenv("MIN_CONVICTION_SCORE", "70") or "70")
    return JSONResponse(
        {
            "server_time": time.strftime("%H:%M:%S"),
            "dry_run": is_dry_run(),
            "min_conviction": min_conviction,
            "open_position_mints": sorted(open_mints),
            "positions": positions,
            "logs": log_data,
            "stats": stats,
            "signals": signals,
            "scored_tokens": scored_tokens,
        }
    )


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(DASHBOARD_HTML)


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Solana Coin Scanner</title>
<style>
  :root {
    --bg: #09090b;
    --surface: #0f0f12;
    --border: #27272a;
    --border-strong: #3f3f46;
    --text: #fafafa;
    --text-2: #a1a1aa;
    --text-3: #71717a;
    --green: #22c55e;
    --red: #ef4444;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    font-size: 14px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 28px 24px 56px; }

  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding-bottom: 18px; border-bottom: 1px solid var(--border); margin-bottom: 24px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  h1 { margin: 0; font-size: 18px; font-weight: 600; letter-spacing: -0.02em; }
  .status-pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px;
    border: 1px solid var(--border); border-radius: 999px; font-size: 12px; color: var(--text-2);
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--text); }
  .dot.stale { background: var(--text-3); }
  .dot.off { background: transparent; border: 1px solid var(--text-3); }
  .mode-pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px;
    border-radius: 999px; font-size: 11px; font-weight: 700; letter-spacing: 0.05em;
    text-transform: uppercase; border: 1px solid var(--border); color: var(--text-2);
  }
  .mode-pill.dry { background: var(--bg); color: var(--text); border-color: var(--border-strong); }
  .mode-pill.live { background: #ef4444; color: #fafafa; border-color: #ef4444; }
  .header-right { display: flex; align-items: center; gap: 10px; }

  button, .btn {
    display: inline-flex; align-items: center; justify-content: center;
    background: var(--bg); color: var(--text-2); border: 1px solid var(--border);
    padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 13px;
    font-weight: 500; text-decoration: none; transition: border-color 0.15s, color 0.15s, background 0.15s;
  }
  button:hover, .btn:hover { border-color: var(--border-strong); color: var(--text); }
  .btn-primary { background: var(--text); color: var(--bg); border-color: var(--text); }
  .btn-primary:hover { background: #e4e4e7; border-color: #e4e4e7; color: var(--bg); }

  /* 3 Big Top Cards */
  .top-cards {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 28px;
  }
  @media (max-width: 720px) { .top-cards { grid-template-columns: 1fr; } }
  .big-card {
    border: 1px solid var(--border); border-radius: 12px; padding: 22px 24px; background: var(--bg);
  }
  .big-label { color: var(--text-2); font-size: 13px; font-weight: 500; }
  .big-num {
    font-size: 40px; font-weight: 700; letter-spacing: -0.03em; margin-top: 6px;
    line-height: 1.1; font-variant-numeric: tabular-nums;
  }
  .big-sub { color: var(--text-3); font-size: 12px; margin-top: 6px; }

  /* Main Section: Good Picks to Watch */
  .section-title-row {
    display: flex; align-items: baseline; justify-content: space-between;
    gap: 12px; margin-bottom: 14px;
  }
  .section-title-row h2 { margin: 0; font-size: 16px; font-weight: 600; letter-spacing: -0.01em; }
  .muted { color: var(--text-3); font-size: 12px; }

  .picks-list { display: flex; flex-direction: column; gap: 12px; margin-bottom: 32px; }
  .pick-card {
    display: grid; grid-template-columns: 1.4fr auto 1.5fr auto; align-items: center; gap: 20px;
    border: 1px solid var(--border); border-radius: 12px; padding: 18px 22px; background: var(--bg);
  }
  @media (max-width: 900px) {
    .pick-card { grid-template-columns: 1fr; gap: 14px; }
  }
  .pick-head { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .pick-symbol { font-size: 18px; font-weight: 700; letter-spacing: -0.02em; }
  .pick-name { color: var(--text-3); font-size: 13px; }
  .pick-summary { color: var(--text-2); font-size: 13px; margin-top: 6px; }
  .badge {
    display: inline-block; padding: 3px 9px; border-radius: 6px; font-size: 11px;
    font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase;
  }
  .badge-buy { background: var(--text); color: var(--bg); }
  .badge-btn {
    display: inline-block; padding: 3px 9px; border-radius: 6px; font-size: 11px;
    font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase;
    background: var(--text); color: var(--bg); border: 1px solid var(--text);
    cursor: pointer;
  }
  .badge-btn:hover { background: #e4e4e7; border-color: #e4e4e7; color: var(--bg); }
  .badge-btn:disabled { opacity: 0.55; cursor: default; }
  .badge-open { border: 1px solid var(--green); color: var(--green); }
  .badge-skip { border: 1px solid var(--border); color: var(--text-3); }
  .toast {
    position: fixed; bottom: 20px; right: 20px; max-width: 360px; z-index: 999;
    padding: 12px 16px; border-radius: 10px; border: 1px solid var(--border-strong);
    background: #18181b; color: var(--text); font-size: 13px; display: none;
  }
  .toast.show { display: block; }
  .toast.err { border-color: var(--red); color: #fca5a5; }

  .pick-score { text-align: center; min-width: 92px; }
  .score-big { font-size: 32px; font-weight: 700; line-height: 1; font-variant-numeric: tabular-nums; }
  .score-den { font-size: 12px; color: var(--text-3); margin-top: 4px; }

  .pick-mcaps {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px;
    border-left: 1px solid var(--border); border-right: 1px solid var(--border); padding: 0 18px;
  }
  @media (max-width: 900px) {
    .pick-mcaps { border-left: none; border-right: none; padding: 10px 0; border-top: 1px solid var(--border); border-bottom: 1px solid var(--border); }
  }
  .mcap-label { color: var(--text-3); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
  .mcap-val { font-size: 14px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .pct-pos { color: var(--green); font-size: 12px; font-weight: 600; }
  .pct-neg { color: var(--red); font-size: 12px; font-weight: 600; }
  .pct-wait { color: var(--text-3); font-size: 12px; }

  .pick-actions { display: flex; flex-direction: column; gap: 8px; min-width: 132px; }
  @media (max-width: 900px) { .pick-actions { flex-direction: row; } }

  .empty-picks {
    border: 1px dashed var(--border); border-radius: 12px; padding: 36px 24px;
    text-align: center; color: var(--text-2); margin-bottom: 32px;
  }
  .empty-picks h3 { margin: 0 0 6px; font-size: 15px; font-weight: 600; color: var(--text); }
  .empty-picks p { margin: 0 0 16px; color: var(--text-3); font-size: 13px; }

  /* Collapsible Details & Logs Tab */
  .details-toggle-bar {
    border-top: 1px solid var(--border); padding-top: 18px;
  }
  .details-toggle {
    display: flex; align-items: center; justify-content: space-between; width: 100%;
    background: var(--bg); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 16px; color: var(--text); font-size: 14px; font-weight: 600;
  }
  .details-toggle:hover { border-color: var(--border-strong); }
  .details-body { display: none; margin-top: 16px; }
  .details-body.open { display: block; }

  .subtabs { display: flex; gap: 4px; border-bottom: 1px solid var(--border); margin-bottom: 16px; }
  .subtab {
    background: transparent; border: none; border-bottom: 2px solid transparent;
    border-radius: 0; padding: 8px 14px; color: var(--text-3); font-size: 13px; font-weight: 500;
  }
  .subtab:hover { color: var(--text); border-color: transparent; }
  .subtab.active { color: var(--text); border-bottom-color: var(--text); }
  .subpanel { display: none; }
  .subpanel.active { display: block; }

  .card {
    border: 1px solid var(--border); border-radius: 10px; padding: 18px; background: var(--bg);
  }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--text-3); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; font-weight: 500; white-space: nowrap; }
  tr:last-child td { border-bottom: none; }
  tbody tr:hover { background: var(--surface); }
  .bullet-list { margin: 0; padding-left: 16px; color: var(--text-2); font-size: 12px; }
  .bullet-list.flags { color: var(--text-3); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }

  .bar-row {
    display: grid; grid-template-columns: 220px 1fr 48px; align-items: center; gap: 12px;
    margin-bottom: 12px; font-size: 13px;
  }
  .bar-row:last-child { margin-bottom: 0; }
  .bar-track { height: 5px; background: #18181b; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; background: #d4d4d8; border-radius: 999px; }
  .bar-count { text-align: right; color: var(--text-2); font-variant-numeric: tabular-nums; }

  .funnel-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; margin-bottom: 18px;
  }
  .mini-stat { border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }
  .mini-stat .label { color: var(--text-3); font-size: 11px; }
  .mini-stat .val { font-size: 20px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }

  .log-controls { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
  input[type="text"] {
    background: var(--bg); border: 1px solid var(--border); color: var(--text);
    border-radius: 8px; padding: 6px 12px; font-size: 12px; width: 220px;
  }
  input[type="text"]:focus { outline: none; border-color: var(--border-strong); }
  .log-box {
    max-height: 400px; overflow-y: auto; border: 1px solid var(--border);
    border-radius: 8px; background: var(--bg); font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
  }
  .log-row {
    display: grid; grid-template-columns: 70px 1fr; gap: 12px;
    padding: 7px 12px; border-bottom: 1px solid #18181b;
  }
  .log-row:last-child { border-bottom: none; }
  .log-time { color: var(--text-3); }
  .log-msg { color: #d4d4d8; word-break: break-word; }
  a.plain { color: var(--text-2); text-decoration: none; border-bottom: 1px solid var(--border-strong); }
  a.plain:hover { color: var(--text); border-bottom-color: var(--text); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>Solana Coin Scanner</h1>
      <span class="status-pill"><span class="dot" id="statusDot"></span><span id="statusText">Checking...</span></span>
      <span class="mode-pill dry" id="modeBadge">MODE: DRY RUN</span>
    </div>
    <div class="header-right">
      <span class="muted mono" id="lastRefresh">--:--:--</span>
      <button id="toggleBtn">Pause</button>
    </div>
  </header>

  <!-- 3 BIG SIMPLE CARDS -->
  <section class="top-cards">
    <div class="big-card">
      <div class="big-label">Coins Checked</div>
      <div class="big-num" id="cChecked">0</div>
      <div class="big-sub" id="cCheckedSub">Scanning Solana live</div>
    </div>
    <div class="big-card">
      <div class="big-label">Blocked Scams &amp; Dead Coins</div>
      <div class="big-num" id="cBlocked">0</div>
      <div class="big-sub">Filtered out automatically</div>
    </div>
    <div class="big-card">
      <div class="big-label">Good Picks to Watch</div>
      <div class="big-num" id="cPicks">0</div>
      <div class="big-sub" id="cPicksSub">Coins scoring 70 or higher</div>
    </div>
  </section>

  <!-- MY TRADES (OPEN & CLOSED POSITIONS) -->
  <section id="tradesSection" style="margin-bottom: 32px; display: none;">
    <div class="section-title-row">
      <h2>My Trades</h2>
      <span class="muted" id="tradesMeta">0 open · 0 closed</span>
    </div>
    <div id="tradesContainer" class="picks-list" style="margin-bottom: 0;"></div>
  </section>

  <!-- MAIN SECTION: GOOD PICKS HORIZONTAL CARDS -->
  <section>
    <div class="section-title-row">
      <h2>Good Picks to Watch</h2>
      <span class="muted" id="picksMeta">Watchlist (Paper testing only — no real money)</span>
    </div>
    <div id="picksContainer">
      <div class="empty-picks">
        <h3>Waiting for a good pick</h3>
        <p>The bot is checking new Solana coins every minute. Only coins scoring 70+ show up here.</p>
        <button id="peekDetailsBtn">See Recent AI Reviews</button>
      </div>
    </div>
  </section>

  <!-- COLLAPSED TAB: DETAILS & LOGS -->
  <section class="details-toggle-bar">
    <button class="details-toggle" id="detailsToggle" aria-expanded="false">
      <span>Details &amp; Logs</span>
      <span class="muted" id="detailsSummary">Show recent AI reviews, skip reasons &amp; live log ▾</span>
    </button>

    <div class="details-body" id="detailsBody">
      <div class="subtabs">
        <button class="subtab active" data-sub="reviews">Recent AI Reviews (<span id="subReviewCount">0</span>)</button>
        <button class="subtab" data-sub="skips">Skip Reasons</button>
        <button class="subtab" data-sub="log">Activity Log</button>
      </div>

      <!-- Recent AI Reviews -->
      <div class="subpanel active" id="sub-reviews">
        <div class="funnel-grid">
          <div class="mini-stat"><div class="label">Coins Found</div><div class="val" id="fFound">0</div></div>
          <div class="mini-stat"><div class="label">Alive &amp; Big Enough</div><div class="val" id="fAlive">0</div></div>
          <div class="mini-stat"><div class="label">Safe to Check</div><div class="val" id="fSafe">0</div></div>
          <div class="mini-stat"><div class="label">AI Reviewed</div><div class="val" id="fReviewed">0</div></div>
          <div class="mini-stat"><div class="label">Good Picks (Watchlist)</div><div class="val" id="fGood">0</div></div>
        </div>
        <div class="card">
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Coin</th>
                  <th>Score</th>
                  <th>Fake Copy?</th>
                  <th>Why it's good</th>
                  <th>Why to skip</th>
                  <th>Result</th>
                  <th>Links</th>
                </tr>
              </thead>
              <tbody id="reviewsBody">
                <tr><td colspan="7" class="muted" style="text-align:center;padding:24px;">No coins reviewed by AI yet.</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <!-- Skip Reasons -->
      <div class="subpanel" id="sub-skips">
        <div class="card">
          <div id="skipBars"><div class="muted">No blocked coins yet.</div></div>
        </div>
      </div>

      <!-- Activity Log -->
      <div class="subpanel" id="sub-log">
        <div class="card">
          <div class="log-controls">
            <input type="text" id="logSearch" placeholder="Search coin or reason..." />
          </div>
          <div class="log-box" id="logBox"><div class="muted" style="padding:18px;text-align:center;">Loading...</div></div>
        </div>
      </div>
    </div>
  </section>
</div>
<div class="toast" id="toast"></div>

<script>
  let autoRefresh = true;
  let detailsOpen = false;
  let lastData = null;

  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, c => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[c]));
  }

  function fmtUsd(n) {
    if (n === null || n === undefined || !Number.isFinite(Number(n))) return "—";
    const num = Number(n);
    if (num >= 1_000_000) return "$" + (num / 1_000_000).toFixed(2) + "M";
    if (num >= 1_000) return "$" + (num / 1_000).toFixed(1) + "K";
    return "$" + num.toFixed(0);
  }

  function fmtPct(pct) {
    if (pct === null || pct === undefined) return `<div class="pct-wait">Waiting</div>`;
    const cls = pct >= 0 ? "pct-pos" : "pct-neg";
    return `<div class="${cls}">${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%</div>`;
  }

  function fmtBullets(items, cls = "") {
    if (!items || !items.length) return `<span class="muted">—</span>`;
    return `<ul class="bullet-list ${cls}">${items.map(x => `<li>${esc(x)}</li>`).join("")}</ul>`;
  }

  function openDetails(tabName) {
    detailsOpen = true;
    document.getElementById("detailsBody").classList.add("open");
    document.getElementById("detailsToggle").setAttribute("aria-expanded", "true");
    document.getElementById("detailsSummary").textContent = "Hide ▴";
    if (tabName) {
      document.querySelectorAll(".subtab").forEach(b => b.classList.toggle("active", b.dataset.sub === tabName));
      document.querySelectorAll(".subpanel").forEach(p => p.classList.toggle("active", p.id === "sub-" + tabName));
    }
  }

  function showToast(msg, isErr = false) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.className = isErr ? "toast show err" : "toast show";
    clearTimeout(window._toastTimer);
    window._toastTimer = setTimeout(() => { el.className = "toast"; }, 4500);
  }

  async function triggerBuy(btn, mint, symbol, entryMcap) {
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Buying...";
    try {
      const res = await fetch("/api/trade/buy", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mint, symbol, entry_mcap: Number(entryMcap || 0) }),
      });
      const data = await res.json();
      if (data.ok) {
        btn.textContent = "OPEN";
        showToast(data.message || `Bought $${symbol}`);
        poll();
      } else {
        btn.disabled = false;
        btn.textContent = orig;
        showToast(data.error || "Buy failed", true);
      }
    } catch (err) {
      btn.disabled = false;
      btn.textContent = orig;
      showToast("Network error calling /api/trade/buy", true);
    }
  }

  async function triggerSell(btn, mint, symbol) {
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Selling...";
    try {
      const res = await fetch("/api/trade/sell", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mint }),
      });
      const data = await res.json();
      if (data.ok) {
        showToast(data.message || `Sold $${symbol}`);
        poll();
      } else {
        btn.disabled = false;
        btn.textContent = orig;
        showToast(data.error || "Sell failed", true);
      }
    } catch {
      btn.disabled = false;
      btn.textContent = orig;
      showToast("Network error calling /api/trade/sell", true);
    }
  }

  function fmtTimeAgo(tsSec) {
    if (!tsSec) return "";
    const diff = Math.max(0, Math.floor(Date.now() / 1000 - tsSec));
    if (diff < 60) return `${diff}s ago`;
    if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
    return `${Math.floor(diff / 3600)}h ago`;
  }

  function renderTrades(positions) {
    const sec = document.getElementById("tradesSection");
    const box = document.getElementById("tradesContainer");
    if (!positions || !positions.length) {
      sec.style.display = "none";
      return;
    }
    sec.style.display = "block";
    const openCount = positions.filter(p => p.status === "open").length;
    const closedCount = positions.length - openCount;
    const totalSol = positions.reduce((acc, p) => acc + (p.pnl_sol || 0), 0);
    const solSign = totalSol >= 0 ? "+" : "";
    document.getElementById("tradesMeta").textContent =
      `${openCount} open · ${closedCount} closed · PnL ${solSign}${totalSol.toFixed(4)} SOL`;

    box.innerHTML = positions.map(p => {
      const isOpen = p.status === "open";
      const modeBadge = `<span class="badge ${p.dry_run ? "badge-skip" : "badge-buy"}">${p.dry_run ? "DRY RUN" : "LIVE"}</span>`;
      const stateBadge = isOpen
        ? `<span class="badge badge-open">OPEN</span>`
        : `<span class="badge badge-skip">CLOSED</span>`;
      const pnlHtml = p.pnl_pct !== null
        ? `<div class="${p.pnl_pct >= 0 ? "pct-pos" : "pct-neg"}">${p.pnl_pct >= 0 ? "+" : ""}${p.pnl_pct.toFixed(2)}% (${p.pnl_sol >= 0 ? "+" : ""}${Number(p.pnl_sol).toFixed(4)} SOL)</div>`
        : `<div class="pct-wait">Watching every 30s</div>`;
      const reasonLine = isOpen
        ? `Bought ${Number(p.amount_sol).toFixed(4)} SOL · ${fmtTimeAgo(p.entry_time)}`
        : `${esc(p.exit_reason || "Closed")} · ${fmtTimeAgo(p.exit_time)}`;
      const actionBtn = isOpen
        ? `<button class="btn" onclick="triggerSell(this, '${esc(p.mint)}', '${esc(p.symbol)}')">Sell Now</button>`
        : `<a class="btn" target="_blank" href="https://dexscreener.com/solana/${encodeURIComponent(p.mint)}">Open Chart</a>`;
      return `
        <div class="pick-card">
          <div>
            <div class="pick-head">
              <span class="pick-symbol">$${esc(p.symbol)}</span>
              ${stateBadge}
              ${modeBadge}
            </div>
            <div class="pick-summary">${reasonLine}</div>
          </div>

          <div class="pick-score">
            <div class="mcap-label">Result</div>
            ${pnlHtml}
          </div>

          <div class="pick-mcaps">
            <div>
              <div class="mcap-label">Bought At</div>
              <div class="mcap-val">${fmtUsd(p.entry_mcap)}</div>
            </div>
            <div>
              <div class="mcap-label">Highest</div>
              <div class="mcap-val">${fmtUsd(p.peak_mcap)}</div>
            </div>
            <div>
              <div class="mcap-label">${isOpen ? "Now" : "Sold At"}</div>
              <div class="mcap-val">${isOpen ? (p.last_mcap ? fmtUsd(p.last_mcap) : fmtUsd(p.entry_mcap)) : fmtUsd(p.exit_mcap)}</div>
            </div>
          </div>

          <div class="pick-actions">
            ${actionBtn}
          </div>
        </div>`;
    }).join("");
  }

  function renderPicks(signals) {
    const container = document.getElementById("picksContainer");
    const openSet = new Set((lastData && lastData.open_position_mints) || []);
    const minConv = (lastData && lastData.min_conviction) || 70;
    if (!signals.length) {
      container.innerHTML = `
        <div class="empty-picks">
          <h3>No good picks yet</h3>
          <p>The bot is checking new Solana coins every minute. Only coins scoring ${minConv}+ appear here.</p>
          <button onclick="openDetails('reviews')">See Recent AI Reviews</button>
        </div>`;
      return;
    }

    container.innerHTML = `<div class="picks-list">` + signals.map(s => {
      const isBuyTest = s.conviction_score >= minConv && !s.is_likely_copycat;
      let badge;
      if (openSet.has(s.mint)) {
        badge = `<span class="badge badge-open">OPEN</span>`;
      } else if (isBuyTest) {
        badge = `<button class="badge-btn" onclick="triggerBuy(this, '${esc(s.mint)}', '${esc(s.symbol)}', ${Number(s.alert_mcap || 0)})">BUY TEST</button>`;
      } else {
        badge = `<span class="badge badge-skip">SKIP</span>`;
      }
      const m30Val = s.mcap_30m !== null ? fmtUsd(s.mcap_30m) : "—";
      const m2hVal = s.mcap_2h !== null ? fmtUsd(s.mcap_2h) : "—";
      return `
        <div class="pick-card">
          <div>
            <div class="pick-head">
              <span class="pick-symbol">$${esc(s.symbol)}</span>
              ${s.name ? `<span class="pick-name">${esc(s.name)}</span>` : ""}
              ${badge}
            </div>
            <div class="pick-summary">${esc(s.summary)}</div>
          </div>

          <div class="pick-score">
            <div class="score-big">${s.conviction_score}</div>
            <div class="score-den">out of 100</div>
          </div>

          <div class="pick-mcaps">
            <div>
              <div class="mcap-label">Now</div>
              <div class="mcap-val">${fmtUsd(s.alert_mcap)}</div>
              <div class="pct-wait">Start</div>
            </div>
            <div>
              <div class="mcap-label">30 min later</div>
              <div class="mcap-val">${m30Val}</div>
              ${fmtPct(s.ret_30m_pct)}
            </div>
            <div>
              <div class="mcap-label">2 hours later</div>
              <div class="mcap-val">${m2hVal}</div>
              ${fmtPct(s.ret_2h_pct)}
            </div>
          </div>

          <div class="pick-actions">
            <a class="btn btn-primary" target="_blank" href="https://dexscreener.com/solana/${encodeURIComponent(s.mint)}">Open Chart</a>
            <a class="btn" target="_blank" href="https://rugcheck.xyz/tokens/${encodeURIComponent(s.mint)}">Safety Check</a>
          </div>
        </div>`;
    }).join("") + `</div>`;
  }

  function renderLogs() {
    if (!lastData) return;
    const q = document.getElementById("logSearch").value.trim().toLowerCase();
    const entries = (lastData.logs.entries || []).filter(e => !q || e.msg.toLowerCase().includes(q));
    const box = document.getElementById("logBox");
    if (!entries.length) {
      box.innerHTML = `<div class="muted" style="padding:18px;text-align:center;">No matching lines.</div>`;
      return;
    }
    box.innerHTML = entries.map(e => `
      <div class="log-row">
        <span class="log-time">${esc(e.time || "--:--:--")}</span>
        <span class="log-msg">${esc(e.msg)}</span>
      </div>`).join("");
  }

  function render(data) {
    lastData = data;
    const logs = data.logs;
    const t = logs.totals;
    const scored = data.scored_tokens || [];
    const signals = data.signals || [];
    const totalBlocked = (logs.stage_counts.pair || 0) + (logs.stage_counts.rugcheck || 0);
    const totalChecked = Math.max(t.unseen, totalBlocked + scored.length);
    const aiReviewed = Math.max(t.ai_scored, scored.length);

    document.getElementById("lastRefresh").textContent = data.server_time;

    const modeBadge = document.getElementById("modeBadge");
    if (data.dry_run === false) {
      modeBadge.className = "mode-pill live";
      modeBadge.textContent = "MODE: LIVE";
    } else {
      modeBadge.className = "mode-pill dry";
      modeBadge.textContent = "MODE: DRY RUN";
    }

    const dot = document.getElementById("statusDot");
    const st = document.getElementById("statusText");
    if (!logs.exists) {
      dot.className = "dot off";
      st.textContent = "Offline";
    } else if ((logs.seconds_since_update ?? 999) > 120) {
      dot.className = "dot stale";
      st.textContent = "Waiting";
    } else {
      dot.className = "dot";
      st.textContent = "Running live";
    }

    // 3 Top Cards
    document.getElementById("cChecked").textContent = totalChecked;
    document.getElementById("cCheckedSub").textContent = t.last_scan_time
      ? `Last check at ${t.last_scan_time}`
      : "Scanning Solana live";
    document.getElementById("cBlocked").textContent = totalBlocked;
    document.getElementById("cPicks").textContent = signals.length;

    // My Trades (open & closed auto/manual trades)
    renderTrades(data.positions || []);

    // Main Good Picks cards
    renderPicks(signals);

    // Details & Logs content
    document.getElementById("subReviewCount").textContent = scored.length;
    document.getElementById("fFound").textContent = totalChecked;
    document.getElementById("fAlive").textContent = t.pair_pass;
    document.getElementById("fSafe").textContent = t.rug_pass;
    document.getElementById("fReviewed").textContent = aiReviewed;
    document.getElementById("fGood").textContent = signals.length;

    const reviewsBody = document.getElementById("reviewsBody");
    const openSet = new Set(data.open_position_mints || []);
    reviewsBody.innerHTML = scored.length
      ? scored.map(s => {
          let actionCell;
          if (openSet.has(s.mint)) {
            actionCell = `<span class="badge badge-open">OPEN</span>`;
          } else if (s.alerted) {
            actionCell = `<button class="badge-btn" onclick="triggerBuy(this, '${esc(s.mint)}', '${esc(s.symbol)}', ${Number(s.market_cap || 0)})">BUY TEST</button>`;
          } else {
            actionCell = `<span class="badge badge-skip">SKIP</span>`;
          }
          return `
          <tr>
            <td><strong>$${esc(s.symbol)}</strong>${s.name ? `<br><span class="muted">${esc(s.name)}</span>` : ""}</td>
            <td class="mono"><strong>${s.conviction_score}</strong>/100</td>
            <td>${s.is_likely_copycat ? "Yes" : "No"}</td>
            <td>${fmtBullets(s.reasons_pass)}</td>
            <td>${fmtBullets(s.red_flags, "flags")}</td>
            <td>${actionCell}</td>
            <td style="white-space:nowrap;">
              <a class="plain" target="_blank" href="https://dexscreener.com/solana/${encodeURIComponent(s.mint)}">Chart</a> ·
              <a class="plain" target="_blank" href="https://rugcheck.xyz/tokens/${encodeURIComponent(s.mint)}">Safety</a>
            </td>
          </tr>`;
        }).join("")
      : `<tr><td colspan="7" class="muted" style="text-align:center;padding:24px;">No coins reviewed by AI yet.</td></tr>`;

    const reasons = logs.skip_reasons || [];
    const maxR = Math.max(1, ...reasons.map(r => r.count));
    document.getElementById("skipBars").innerHTML = reasons.length
      ? reasons.map(r => `
          <div class="bar-row">
            <div>${esc(r.reason)}</div>
            <div class="bar-track"><div class="bar-fill" style="width:${(r.count / maxR) * 100}%"></div></div>
            <div class="bar-count">${r.count}</div>
          </div>`).join("")
      : `<div class="muted">No blocked coins yet.</div>`;

    renderLogs();
  }

  async function poll() {
    try {
      const res = await fetch("/api/status?lines=200", { cache: "no-store" });
      if (!res.ok) return;
      render(await res.json());
    } catch {
      document.getElementById("statusDot").className = "dot off";
      document.getElementById("statusText").textContent = "Offline";
    }
  }

  document.getElementById("detailsToggle").addEventListener("click", () => {
    detailsOpen = !detailsOpen;
    document.getElementById("detailsBody").classList.toggle("open", detailsOpen);
    document.getElementById("detailsToggle").setAttribute("aria-expanded", String(detailsOpen));
    document.getElementById("detailsSummary").textContent = detailsOpen
      ? "Hide ▴"
      : "Show recent AI reviews, skip reasons & live log ▾";
  });

  document.querySelectorAll(".subtab").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".subtab").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".subpanel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("sub-" + btn.dataset.sub).classList.add("active");
    });
  });

  document.getElementById("toggleBtn").addEventListener("click", (e) => {
    autoRefresh = !autoRefresh;
    e.target.textContent = autoRefresh ? "Pause" : "Resume";
  });

  document.getElementById("logSearch").addEventListener("input", renderLogs);

  poll();
  setInterval(() => { if (autoRefresh) poll(); }, 3000);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    host = os.getenv("DASHBOARD_HOST", "127.0.0.1")
    port = int(os.getenv("DASHBOARD_PORT", "8000"))
    uvicorn.run(app, host=host, port=port, log_level="info")
