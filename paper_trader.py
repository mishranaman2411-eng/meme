"""Read-only SQLite paper-trade tracker (`db.sqlite`, `signals` table)."""

from __future__ import annotations

import logging
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable

from filters import extract_mcap, fetch_token_pairs_sync, select_best_pair

log = logging.getLogger("memecoin-scanner.paper")

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "db.sqlite"

THIRTY_MIN_SECONDS = 30 * 60
TWO_HOURS_SECONDS = 2 * 60 * 60


def _connect(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(Path(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the `signals` and `scored_tokens` tables if they do not already exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS signals (
                mint TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                alert_time INTEGER NOT NULL,
                alert_mcap REAL NOT NULL,
                conviction_score INTEGER NOT NULL,
                mcap_30m REAL,
                mcap_2h REAL,
                status TEXT NOT NULL DEFAULT 'open'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scored_tokens (
                mint TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                name TEXT,
                scored_time INTEGER NOT NULL,
                market_cap REAL,
                liquidity REAL,
                conviction_score INTEGER NOT NULL,
                narrative_score INTEGER NOT NULL,
                is_likely_copycat INTEGER NOT NULL,
                reasons_pass TEXT NOT NULL DEFAULT '[]',
                red_flags TEXT NOT NULL DEFAULT '[]',
                alerted INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS positions (
                mint TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                entry_time INTEGER NOT NULL,
                entry_mcap REAL NOT NULL,
                peak_mcap REAL NOT NULL,
                last_mcap REAL,
                amount_sol REAL NOT NULL,
                dry_run INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'open',
                exit_time INTEGER,
                exit_mcap REAL,
                exit_reason TEXT,
                pnl_pct REAL,
                pnl_sol REAL,
                buy_sig TEXT,
                sell_sig TEXT
            )
            """
        )
        cols = {
            row[1] for row in conn.execute("PRAGMA table_info(positions)").fetchall()
        }
        if "last_mcap" not in cols:
            conn.execute("ALTER TABLE positions ADD COLUMN last_mcap REAL")


def save_scored_token(
    *,
    mint: str,
    symbol: str,
    name: str | None,
    market_cap: float,
    liquidity: float,
    conviction_score: int,
    narrative_score: int,
    is_likely_copycat: bool,
    reasons_pass: list[str],
    red_flags: list[str],
    alerted: bool,
    scored_time: int | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Store every Gemini-evaluated token (including < 70 scores) for dashboard visibility."""
    import json

    init_db(db_path)
    ts = int(time.time()) if scored_time is None else int(scored_time)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO scored_tokens (
                mint, symbol, name, scored_time, market_cap, liquidity,
                conviction_score, narrative_score, is_likely_copycat,
                reasons_pass, red_flags, alerted
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mint,
                symbol,
                name or "",
                ts,
                float(market_cap),
                float(liquidity),
                int(conviction_score),
                int(narrative_score),
                1 if is_likely_copycat else 0,
                json.dumps(list(reasons_pass)[:3]),
                json.dumps(list(red_flags)[:3]),
                1 if alerted else 0,
            ),
        )


def has_signal(mint: str, db_path: Path | str = DEFAULT_DB_PATH) -> bool:
    """Return True if this mint is already recorded in `signals`."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT 1 FROM signals WHERE mint = ? LIMIT 1", (mint,)).fetchone()
    return row is not None


def save_signal(
    *,
    mint: str,
    symbol: str,
    alert_mcap: float,
    conviction_score: int,
    alert_time: int | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> bool:
    """Insert a new paper-trade signal. Returns False if mint already exists."""
    init_db(db_path)
    ts = int(time.time()) if alert_time is None else int(alert_time)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO signals (
                mint, symbol, alert_time, alert_mcap, conviction_score, mcap_30m, mcap_2h, status
            ) VALUES (?, ?, ?, ?, ?, NULL, NULL, 'open')
            """,
            (mint, symbol, ts, float(alert_mcap), int(conviction_score)),
        )
    return cur.rowcount > 0


def _pct_return(entry_mcap: float, current_mcap: float) -> float:
    if entry_mcap <= 0:
        return 0.0
    return round(((current_mcap - entry_mcap) / entry_mcap) * 100.0, 2)


def _default_fetch_mcap(mint: str) -> float | None:
    pairs = fetch_token_pairs_sync(mint)
    best = select_best_pair(pairs)
    if not best:
        return None
    mcap = extract_mcap(best)
    return mcap if mcap > 0 else None


def check_outcomes(
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    fetch_mcap_fn: Callable[[str], float | None] | None = None,
    now_ts: int | None = None,
) -> dict[str, Any]:
    """Re-query DexScreener for open alerts >= 30m / >= 2h old and update `signals`."""
    init_db(db_path)
    now = int(time.time()) if now_ts is None else int(now_ts)
    fetcher = fetch_mcap_fn or _default_fetch_mcap

    updated_30m = 0
    updated_2h = 0

    with _connect(db_path) as conn:
        open_rows = conn.execute(
            """
            SELECT mint, symbol, alert_time, alert_mcap, mcap_30m, mcap_2h, status
            FROM signals
            WHERE status = 'open'
              AND (
                  (mcap_30m IS NULL AND alert_time <= ?)
                  OR (mcap_2h IS NULL AND alert_time <= ?)
              )
            ORDER BY alert_time ASC
            """,
            (now - THIRTY_MIN_SECONDS, now - TWO_HOURS_SECONDS),
        ).fetchall()

        for row in open_rows:
            mint = str(row["mint"])
            alert_time = int(row["alert_time"])
            alert_mcap = float(row["alert_mcap"])
            mcap_30m = row["mcap_30m"]
            mcap_2h = row["mcap_2h"]

            try:
                current_mcap = fetcher(mint)
            except Exception as exc:
                log.warning("Failed fetching outcome mcap for %s: %s", mint, exc)
                continue

            if current_mcap is None or current_mcap <= 0:
                continue

            if mcap_30m is None and alert_time <= now - THIRTY_MIN_SECONDS:
                mcap_30m = float(current_mcap)
                conn.execute(
                    "UPDATE signals SET mcap_30m = ? WHERE mint = ?",
                    (mcap_30m, mint),
                )
                updated_30m += 1
                log.info(
                    f"Outcome +30m | ${row['symbol']} | mcap ${alert_mcap:,.0f} -> ${mcap_30m:,.0f} ({_pct_return(alert_mcap, mcap_30m):+.2f}%)"
                )

            if mcap_2h is None and alert_time <= now - TWO_HOURS_SECONDS:
                mcap_2h = float(current_mcap)
                conn.execute(
                    "UPDATE signals SET mcap_2h = ?, status = 'closed' WHERE mint = ?",
                    (mcap_2h, mint),
                )
                updated_2h += 1
                log.info(
                    f"Outcome +2h  | ${row['symbol']} | mcap ${alert_mcap:,.0f} -> ${mcap_2h:,.0f} ({_pct_return(alert_mcap, mcap_2h):+.2f}%)"
                )

    stats = get_stats(db_path=db_path)
    return {
        "updated_30m": updated_30m,
        "updated_2h": updated_2h,
        "stats": stats,
    }


def get_stats(
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    win_threshold_pct: float = 0.0,
) -> dict[str, Any]:
    """Compute total paper trades, win rate at 30m/2h, and average % return."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT alert_mcap, mcap_30m, mcap_2h, status FROM signals"
        ).fetchall()

    returns_30m: list[float] = []
    returns_2h: list[float] = []
    open_count = 0

    for row in rows:
        entry = float(row["alert_mcap"])
        if str(row["status"]) == "open":
            open_count += 1
        if row["mcap_30m"] is not None:
            returns_30m.append(_pct_return(entry, float(row["mcap_30m"])))
        if row["mcap_2h"] is not None:
            returns_2h.append(_pct_return(entry, float(row["mcap_2h"])))

    def _summarize(values: list[float]) -> dict[str, Any]:
        if not values:
            return {"count": 0, "win_rate_pct": 0.0, "avg_return_pct": 0.0}
        wins = sum(1 for v in values if v > win_threshold_pct)
        return {
            "count": len(values),
            "win_rate_pct": round((wins / len(values)) * 100.0, 1),
            "avg_return_pct": round(sum(values) / len(values), 2),
        }

    return {
        "total_trades": len(rows),
        "open_trades": open_count,
        "closed_trades": len(rows) - open_count,
        "win_threshold_pct": win_threshold_pct,
        "mcap_30m": _summarize(returns_30m),
        "mcap_2h": _summarize(returns_2h),
    }


def open_position(
    *,
    mint: str,
    symbol: str,
    entry_mcap: float,
    amount_sol: float,
    dry_run: bool,
    buy_sig: str = "",
    entry_time: int | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> bool:
    """Record a newly opened active trade position for the 30s watcher."""
    init_db(db_path)
    ts = int(time.time()) if entry_time is None else int(entry_time)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO positions (
                mint, symbol, entry_time, entry_mcap, peak_mcap, amount_sol,
                dry_run, status, buy_sig
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?)
            """,
            (
                mint,
                symbol,
                ts,
                float(entry_mcap),
                float(entry_mcap),
                float(amount_sol),
                1 if dry_run else 0,
                buy_sig,
            ),
        )
    return cur.rowcount > 0


def get_open_positions_count(db_path: Path | str = DEFAULT_DB_PATH) -> int:
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) FROM positions WHERE status = 'open'").fetchone()
    return int(row[0]) if row else 0


def get_daily_realized_loss_sol(
    db_path: Path | str = DEFAULT_DB_PATH,
    now_ts: int | None = None,
) -> float:
    """Return total positive SOL lost from positions closed in the last 24h."""
    init_db(db_path)
    cutoff = (int(time.time()) if now_ts is None else int(now_ts)) - 86_400
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT COALESCE(SUM(CASE WHEN pnl_sol < 0 THEN -pnl_sol ELSE 0 END), 0.0)
            FROM positions
            WHERE status = 'closed' AND exit_time >= ?
            """,
            (cutoff,),
        ).fetchone()
    return round(float(row[0] or 0.0), 6)


def _default_fetch_pair(mint: str) -> dict[str, Any] | None:
    pairs = fetch_token_pairs_sync(mint)
    return select_best_pair(pairs)


def evaluate_exit_rule(
    *,
    entry_mcap: float,
    peak_mcap: float,
    current_mcap: float,
    buys_5m: int = 0,
    sells_5m: int = 0,
    take_profit_pct: float = 45.0,
    trailing_arm_pct: float = 15.0,
    trailing_drop_pct: float = 20.0,
    stop_loss_pct: float = 20.0,
    momentum_sell_ratio: float = 1.8,
) -> str | None:
    """Return an exit reason string if any sell trigger fires, else None."""
    if entry_mcap <= 0 or current_mcap <= 0:
        return None

    pnl_pct = _pct_return(entry_mcap, current_mcap)
    peak_pnl_pct = _pct_return(entry_mcap, max(peak_mcap, current_mcap))

    if take_profit_pct > 0 and pnl_pct >= take_profit_pct:
        return f"Take Profit ({pnl_pct:+.1f}% >= +{take_profit_pct:.0f}%)"

    if peak_pnl_pct >= trailing_arm_pct:
        drawdown_pct = ((max(peak_mcap, current_mcap) - current_mcap) / max(peak_mcap, current_mcap)) * 100.0
        if drawdown_pct >= trailing_drop_pct:
            return f"Trailing Stop (-{drawdown_pct:.1f}% from peak {peak_pnl_pct:+.1f}%)"

    if pnl_pct <= -stop_loss_pct:
        return f"Stop Loss ({pnl_pct:+.1f}% <= -{stop_loss_pct:.0f}%)"

    if sells_5m > 0 and sells_5m > buys_5m * momentum_sell_ratio:
        return f"Momentum Death ({sells_5m}S vs {buys_5m}B > {momentum_sell_ratio:.1f}x)"

    return None


def check_active_positions(
    *,
    sell_fn: Callable[[str, str], dict[str, Any]],
    fetch_pair_fn: Callable[[str], dict[str, Any] | None] | None = None,
    take_profit_pct: float = 45.0,
    trailing_arm_pct: float = 15.0,
    trailing_drop_pct: float = 20.0,
    stop_loss_pct: float = 20.0,
    momentum_sell_ratio: float = 1.8,
    now_ts: int | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """30s active-position watcher: update `peak_mcap` and trigger sells on exit rules."""
    init_db(db_path)
    now = int(time.time()) if now_ts is None else int(now_ts)
    fetcher = fetch_pair_fn or _default_fetch_pair
    exits: list[dict[str, Any]] = []

    with _connect(db_path) as conn:
        open_rows = conn.execute(
            "SELECT * FROM positions WHERE status = 'open' ORDER BY entry_time ASC"
        ).fetchall()

        for row in open_rows:
            mint = str(row["mint"])
            symbol = str(row["symbol"])
            entry_mcap = float(row["entry_mcap"])
            peak_mcap = float(row["peak_mcap"])
            amount_sol = float(row["amount_sol"])

            try:
                pair = fetcher(mint)
            except Exception as exc:
                log.warning("Position watcher failed fetching %s: %s", mint[:8], exc)
                continue
            if not pair:
                continue

            current_mcap = extract_mcap(pair)
            if current_mcap <= 0:
                continue

            new_peak = max(peak_mcap, current_mcap)
            live_pnl_pct = _pct_return(entry_mcap, current_mcap)
            live_pnl_sol = round(amount_sol * (live_pnl_pct / 100.0), 6)
            conn.execute(
                """
                UPDATE positions
                SET peak_mcap = ?, last_mcap = ?, pnl_pct = ?, pnl_sol = ?
                WHERE mint = ?
                """,
                (new_peak, current_mcap, live_pnl_pct, live_pnl_sol, mint),
            )

            txns_5m = ((pair.get("txns") or {}).get("m5")) or {}
            buys_5m = int(txns_5m.get("buys") or 0)
            sells_5m = int(txns_5m.get("sells") or 0)

            exit_reason = evaluate_exit_rule(
                entry_mcap=entry_mcap,
                peak_mcap=new_peak,
                current_mcap=current_mcap,
                buys_5m=buys_5m,
                sells_5m=sells_5m,
                take_profit_pct=take_profit_pct,
                trailing_arm_pct=trailing_arm_pct,
                trailing_drop_pct=trailing_drop_pct,
                stop_loss_pct=stop_loss_pct,
                momentum_sell_ratio=momentum_sell_ratio,
            )
            if not exit_reason:
                continue

            sell_res = sell_fn(mint, "100%")
            if not sell_res.get("ok"):
                log.error(f"Auto-SELL failed for ${symbol} ({mint[:8]}): {sell_res.get('error')}")
                continue

            pnl_pct = _pct_return(entry_mcap, current_mcap)
            pnl_sol = round(amount_sol * (pnl_pct / 100.0), 6)
            conn.execute(
                """
                UPDATE positions
                SET status = 'closed', exit_time = ?, exit_mcap = ?, exit_reason = ?,
                    pnl_pct = ?, pnl_sol = ?, sell_sig = ?
                WHERE mint = ?
                """,
                (
                    now,
                    current_mcap,
                    exit_reason,
                    pnl_pct,
                    pnl_sol,
                    str(sell_res.get("signature") or ""),
                    mint,
                ),
            )
            mode = "DRY RUN" if sell_res.get("dry_run", True) else "LIVE"
            log.info(
                f"[{mode}] SELL ${symbol} | {exit_reason} | mcap ${entry_mcap:,.0f} -> ${current_mcap:,.0f} ({pnl_pct:+.2f}%, {pnl_sol:+.4f} SOL)"
            )
            exits.append(
                {
                    "mint": mint,
                    "symbol": symbol,
                    "dry_run": bool(sell_res.get("dry_run", True)),
                    "entry_mcap": entry_mcap,
                    "exit_mcap": current_mcap,
                    "peak_mcap": new_peak,
                    "pnl_pct": pnl_pct,
                    "pnl_sol": pnl_sol,
                    "exit_reason": exit_reason,
                    "signature": str(sell_res.get("signature") or ""),
                }
            )

    return exits
