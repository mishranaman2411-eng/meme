"""Read-only DexScreener & RugCheck fetchers and strict hard filters.

No wallet keys, signing, or trading logic. Any missing or failed RugCheck
response is treated as UNSAFE (skip), never as safe.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import logging
import time
from typing import Any

import aiohttp
import requests

log = logging.getLogger("memecoin-scanner.filters")

DEXSCREENER_PROFILES_URL = "https://api.dexscreener.com/token-profiles/latest/v1"
DEXSCREENER_BOOSTS_URL = "https://api.dexscreener.com/token-boosts/latest/v1"
DEXSCREENER_TOKEN_PAIRS_URL = "https://api.dexscreener.com/token-pairs/v1/solana/{mint}"
RUGCHECK_REPORT_URL = "https://api.rugcheck.xyz/v1/tokens/{mint}/report"

HTTP_TIMEOUT_SECONDS = 15

# Keywords used to exclude LP / bonding curve / locker / burn accounts when summing top 10 holders.
_EXCLUDED_ACCOUNT_TYPES = {"AMM", "LOCKER", "BONDING_CURVE", "CREATOR_LOCK"}
_EXCLUDED_NAME_KEYWORDS = (
    "raydium",
    "pump.fun",
    "pumpfun",
    "pump",
    "bonding curve",
    "liquidity",
    "pool",
    "amm",
    "orca",
    "meteora",
    "vault",
    "locker",
    "burn",
    "dead",
    "cp-swap",
    "clmm",
)
_INSIDER_RISK_KEYWORDS = ("insider", "bundler", "bundle", "cluster", "cabal", "sniper")


@dataclass(frozen=True)
class FilterConfig:
    """Hard math & safety thresholds for EARLY Solana detection."""

    min_market_cap_usd: float = 8_000.0
    max_market_cap_usd: float = 60_000.0
    min_liquidity_usd: float = 500.0
    max_price_change_5m_pct: float = 150.0
    max_age_minutes: float = 30.0
    min_volume_5m_usd: float = 3_000.0
    min_buy_sell_ratio_5m: float = 1.5
    max_top10_holders_pct: float = 30.0
    max_rugcheck_score: int = 1_500
    max_insiders_detected: int = 30
    max_insider_network_accounts: int = 10
    dexscreener_rpm: int = 60


@dataclass(frozen=True)
class FilterResult:
    """Outcome of a hard-filter check."""

    passed: bool
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)


class AsyncRateLimiter:
    """Simple sliding-window rate limiter to respect DexScreener's 60 req/min limit."""

    def __init__(self, max_calls: int = 60, period_seconds: float = 60.0) -> None:
        self.max_calls = max_calls
        self.period_seconds = period_seconds
        self._timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._timestamps and (now - self._timestamps[0]) >= self.period_seconds:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.max_calls:
                    self._timestamps.append(now)
                    return
                wait_for = self.period_seconds - (now - self._timestamps[0]) + 0.05
                await asyncio.sleep(max(wait_for, 0.05))


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def extract_mcap(pair: dict[str, Any]) -> float:
    """Return marketCap if present and > 0, else fall back to fdv."""
    mcap = _to_float(pair.get("marketCap"), 0.0)
    if mcap > 0:
        return mcap
    return _to_float(pair.get("fdv"), 0.0)


def select_best_pair(pairs: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """Pick the highest-liquidity Solana pair from DexScreener's token-pairs array."""
    if not pairs:
        return None
    solana_pairs = [
        p for p in pairs
        if isinstance(p, dict) and str(p.get("chainId") or "").lower() == "solana"
    ]
    if not solana_pairs:
        return None
    return max(
        solana_pairs,
        key=lambda p: _to_float((p.get("liquidity") or {}).get("usd"), 0.0),
    )


async def fetch_latest_solana_profiles(
    session: aiohttp.ClientSession,
    rate_limiter: AsyncRateLimiter | None = None,
) -> list[dict[str, Any]]:
    """GET latest DexScreener token profiles & boosts, filtered to chainId == 'solana'."""
    merged: dict[str, dict[str, Any]] = {}

    for url in (DEXSCREENER_PROFILES_URL, DEXSCREENER_BOOSTS_URL):
        if rate_limiter:
            await rate_limiter.acquire()
        try:
            async with session.get(
                url,
                timeout=aiohttp.ClientTimeout(total=HTTP_TIMEOUT_SECONDS),
            ) as resp:
                if resp.status != 200:
                    log.warning("DexScreener feed HTTP %s (%s)", resp.status, url)
                    continue
                data = await resp.json()
        except Exception as exc:
            log.warning("DexScreener feed request failed (%s): %s", url, exc)
            continue

        if not isinstance(data, list):
            continue

        for item in data:
            if not isinstance(item, dict):
                continue
            if str(item.get("chainId") or "").lower() != "solana":
                continue
            mint = str(item.get("tokenAddress") or "").strip()
            if not mint:
                continue
            existing = merged.get(mint)
            if existing is None:
                merged[mint] = item
            else:
                # Preserve richer profile fields (description/links) if present.
                if not existing.get("description") and item.get("description"):
                    existing["description"] = item["description"]
                if not existing.get("links") and item.get("links"):
                    existing["links"] = item["links"]

    return list(merged.values())


async def fetch_token_pairs(
    session: aiohttp.ClientSession,
    mint: str,
    rate_limiter: AsyncRateLimiter | None = None,
) -> list[dict[str, Any]]:
    """GET /token-pairs/v1/solana/{mint} from DexScreener."""
    if rate_limiter:
        await rate_limiter.acquire()
    url = DEXSCREENER_TOKEN_PAIRS_URL.format(mint=mint)
    try:
        async with session.get(
            url,
            timeout=aiohttp.ClientTimeout(total=HTTP_TIMEOUT_SECONDS),
        ) as resp:
            if resp.status != 200:
                log.warning("DexScreener pairs HTTP %s for %s", resp.status, mint)
                return []
            data = await resp.json()
    except Exception as exc:
        log.warning("DexScreener pairs request failed for %s: %s", mint, exc)
        return []

    return data if isinstance(data, list) else []


def fetch_token_pairs_sync(mint: str) -> list[dict[str, Any]]:
    """Synchronous helper used by paper_trader.check_outcomes()."""
    url = DEXSCREENER_TOKEN_PAIRS_URL.format(mint=mint)
    try:
        resp = requests.get(url, timeout=HTTP_TIMEOUT_SECONDS)
        if resp.status_code != 200:
            log.warning("DexScreener pairs HTTP %s for %s", resp.status_code, mint)
            return []
        data = resp.json()
        return data if isinstance(data, list) else []
    except Exception as exc:
        log.warning("DexScreener pairs sync request failed for %s: %s", mint, exc)
        return []


async def fetch_rugcheck_report(
    session: aiohttp.ClientSession,
    mint: str,
) -> dict[str, Any] | None:
    """GET /v1/tokens/{mint}/report from RugCheck. Returns None on any error."""
    url = RUGCHECK_REPORT_URL.format(mint=mint)
    try:
        async with session.get(
            url,
            timeout=aiohttp.ClientTimeout(total=HTTP_TIMEOUT_SECONDS),
        ) as resp:
            if resp.status != 200:
                log.warning("RugCheck HTTP %s for %s (skipping)", resp.status, mint)
                return None
            data = await resp.json()
    except Exception as exc:
        log.warning("RugCheck request failed for %s (skipping): %s", mint, exc)
        return None

    return data if isinstance(data, dict) else None


def _build_lp_exclusions(report: dict[str, Any], pair: dict[str, Any] | None = None) -> set[str]:
    """Collect addresses belonging to LP pools, bonding curves, vaults, or known lockers."""
    excluded: set[str] = set()

    if pair and pair.get("pairAddress"):
        excluded.add(str(pair["pairAddress"]))

    known_accounts = report.get("knownAccounts") or {}
    if isinstance(known_accounts, dict):
        for addr, meta in known_accounts.items():
            if not isinstance(meta, dict):
                continue
            acct_type = str(meta.get("type") or "").upper()
            acct_name = str(meta.get("name") or "").lower()
            if acct_type in _EXCLUDED_ACCOUNT_TYPES or any(
                kw in acct_name for kw in _EXCLUDED_NAME_KEYWORDS
            ):
                excluded.add(str(addr))

    markets = report.get("markets") or []
    if isinstance(markets, list):
        for market in markets:
            if not isinstance(market, dict):
                continue
            for key in ("pubkey", "liquidityA", "liquidityB"):
                val = market.get(key)
                if val:
                    excluded.add(str(val))
            lp = market.get("lp") or {}
            if isinstance(lp, dict):
                for key in ("lpMint", "baseMint", "quoteMint"):
                    val = lp.get(key)
                    if val:
                        excluded.add(str(val))

    return excluded


def compute_top10_holders_pct(
    report: dict[str, Any],
    pair: dict[str, Any] | None = None,
) -> float | None:
    """Sum top 10 non-LP / non-bonding-curve holder percentages from RugCheck `topHolders`."""
    holders = report.get("topHolders")
    if not isinstance(holders, list) or not holders:
        return None

    excluded = _build_lp_exclusions(report, pair)
    pcts: list[float] = []
    for holder in holders:
        if not isinstance(holder, dict):
            continue
        addr = str(holder.get("address") or "")
        owner = str(holder.get("owner") or "")
        if addr in excluded or owner in excluded:
            continue
        pct = _to_float(holder.get("pct"), -1.0)
        if pct >= 0:
            pcts.append(pct)

    pcts.sort(reverse=True)
    return round(sum(pcts[:10]), 2)


def evaluate_pair(
    pair: dict[str, Any] | None,
    config: FilterConfig = FilterConfig(),
    now_ms: float | None = None,
) -> FilterResult:
    """Enforce early entry window ($8K-$60K), age <= 30m, 5m velocity & buy pressure."""
    if not pair:
        return FilterResult(False, "No Solana pair data returned by DexScreener", {})

    now_ms = time.time() * 1000.0 if now_ms is None else now_ms

    mcap = extract_mcap(pair)
    liq_obj = pair.get("liquidity")
    liquidity = _to_float(liq_obj.get("usd"), 0.0) if isinstance(liq_obj, dict) else 0.0

    volume = pair.get("volume") if isinstance(pair.get("volume"), dict) else {}
    vol_5m = _to_float(volume.get("m5"), 0.0)

    txns = pair.get("txns") if isinstance(pair.get("txns"), dict) else {}
    txns_5m = txns.get("m5") if isinstance(txns.get("m5"), dict) else {}
    buys_5m = _to_int(txns_5m.get("buys"), 0)
    sells_5m = _to_int(txns_5m.get("sells"), 0)

    price_change = pair.get("priceChange") if isinstance(pair.get("priceChange"), dict) else {}
    price_change_5m = _to_float(price_change.get("m5"), 0.0)

    created_at_ms = _to_float(pair.get("pairCreatedAt"), 0.0)
    age_minutes = (now_ms - created_at_ms) / 60_000.0 if created_at_ms > 0 else None

    metrics = {
        "mcap_usd": round(mcap, 2),
        "liquidity_usd": round(liquidity, 2),
        "vol_5m_usd": round(vol_5m, 2),
        "buys_5m": buys_5m,
        "sells_5m": sells_5m,
        "buy_sell_ratio_5m": round((buys_5m / sells_5m), 2) if sells_5m > 0 else float(buys_5m),
        "price_change_5m_pct": round(price_change_5m, 2),
        "age_minutes": round(age_minutes, 1) if age_minutes is not None else None,
    }

    if mcap < config.min_market_cap_usd:
        return FilterResult(
            False,
            f"Market cap ${mcap:,.0f} < ${config.min_market_cap_usd:,.0f}",
            metrics,
        )

    if mcap > config.max_market_cap_usd:
        return FilterResult(
            False,
            f"Market cap ${mcap:,.0f} > ${config.max_market_cap_usd:,.0f} (already pumped)",
            metrics,
        )

    if liquidity < config.min_liquidity_usd:
        return FilterResult(
            False,
            f"Liquidity missing or near zero (${liquidity:,.0f} < ${config.min_liquidity_usd:,.0f})",
            metrics,
        )

    if age_minutes is not None and age_minutes > config.max_age_minutes:
        return FilterResult(
            False,
            f"Token age {age_minutes:.1f}m > {config.max_age_minutes:.0f}m",
            metrics,
        )

    if price_change_5m > config.max_price_change_5m_pct:
        return FilterResult(
            False,
            f"5m price change +{price_change_5m:.1f}% > +{config.max_price_change_5m_pct:.0f}% (vertical candle)",
            metrics,
        )

    if vol_5m < config.min_volume_5m_usd:
        return FilterResult(
            False,
            f"5m volume ${vol_5m:,.0f} < ${config.min_volume_5m_usd:,.0f}",
            metrics,
        )

    if buys_5m <= sells_5m * config.min_buy_sell_ratio_5m:
        return FilterResult(
            False,
            f"Weak 5m buy pressure ({buys_5m}B vs {sells_5m}S; need > {config.min_buy_sell_ratio_5m:.1f}x)",
            metrics,
        )

    return FilterResult(True, "Passed early DexScreener filters", metrics)


def evaluate_rugcheck(
    report: dict[str, Any] | None,
    pair: dict[str, Any] | None = None,
    config: FilterConfig = FilterConfig(),
) -> FilterResult:
    """Strict RugCheck filter. Missing/invalid reports are always rejected."""
    if not report or not isinstance(report, dict):
        return FilterResult(False, "RugCheck report missing or errored (fail-closed)", {})

    token_meta = report.get("token") if isinstance(report.get("token"), dict) else {}

    # RugCheck puts authorities at top level and/or nested under `token`.
    mint_auth = report.get("mintAuthority") or token_meta.get("mintAuthority")
    freeze_auth = report.get("freezeAuthority") or token_meta.get("freezeAuthority")
    rugged = bool(report.get("rugged", False))
    score = _to_int(report.get("score"), 0)

    risks = report.get("risks") if isinstance(report.get("risks"), list) else []
    critical_risks = [
        str(r.get("name") or r.get("description") or "unknown")
        for r in risks
        if isinstance(r, dict) and str(r.get("level") or "").lower() in {"danger", "critical"}
    ]
    insider_risks = [
        str(r.get("name") or r.get("description") or "unknown")
        for r in risks
        if isinstance(r, dict)
        and any(
            kw in f"{r.get('name', '')} {r.get('description', '')}".lower()
            for kw in _INSIDER_RISK_KEYWORDS
        )
    ]

    graph_insiders = _to_int(report.get("graphInsidersDetected"), 0)
    insider_networks = report.get("insiderNetworks") if isinstance(report.get("insiderNetworks"), list) else []
    network_accounts = sum(
        _to_int(net.get("activeAccounts") or net.get("size"), 0)
        for net in insider_networks
        if isinstance(net, dict)
    )

    top10_pct = compute_top10_holders_pct(report, pair)

    metrics: dict[str, Any] = {
        "rugged": rugged,
        "rugcheck_score": score,
        "mint_authority_active": bool(mint_auth),
        "freeze_authority_active": bool(freeze_auth),
        "top10_holders_pct": top10_pct,
        "graph_insiders_detected": graph_insiders,
        "insider_network_accounts": network_accounts,
        "critical_risks": critical_risks[:5],
        "insider_risks": insider_risks[:5],
    }

    if rugged:
        return FilterResult(False, "Token is flagged as RUGGED on RugCheck", metrics)

    if mint_auth:
        return FilterResult(False, f"Mint authority still active ({mint_auth})", metrics)

    if freeze_auth:
        return FilterResult(False, f"Freeze authority still active ({freeze_auth})", metrics)

    if critical_risks:
        return FilterResult(
            False,
            f"RugCheck critical/danger risks: {', '.join(critical_risks[:3])}",
            metrics,
        )

    if insider_risks:
        return FilterResult(
            False,
            f"RugCheck insider/bundler risk: {', '.join(insider_risks[:3])}",
            metrics,
        )

    if graph_insiders > config.max_insiders_detected:
        return FilterResult(
            False,
            f"High insider concentration: graphInsidersDetected={graph_insiders} > {config.max_insiders_detected}",
            metrics,
        )

    if network_accounts > config.max_insider_network_accounts:
        return FilterResult(
            False,
            f"High insider/bundler network size: {network_accounts} > {config.max_insider_network_accounts}",
            metrics,
        )

    if top10_pct is None:
        return FilterResult(False, "Top 10 holder data missing from RugCheck (fail-closed)", metrics)

    if top10_pct > config.max_top10_holders_pct:
        return FilterResult(
            False,
            f"Top 10 holders {top10_pct:.2f}% > {config.max_top10_holders_pct:.2f}% (excluding LP/curve)",
            metrics,
        )

    if score > config.max_rugcheck_score:
        return FilterResult(
            False,
            f"RugCheck risk score {score} > {config.max_rugcheck_score}",
            metrics,
        )

    return FilterResult(True, "Passed RugCheck hard filters", metrics)


def build_rugcheck_summary(report: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Build a compact RugCheck summary dict for the Gemini scorer prompt."""
    risks = report.get("risks") if isinstance(report.get("risks"), list) else []
    return {
        "score": report.get("score"),
        "score_normalised": report.get("score_normalised"),
        "rugged": bool(report.get("rugged", False)),
        "top10_holders_pct": metrics.get("top10_holders_pct"),
        "mint_authority_active": metrics.get("mint_authority_active"),
        "freeze_authority_active": metrics.get("freeze_authority_active"),
        "graph_insiders_detected": metrics.get("graph_insiders_detected"),
        "insider_network_accounts": metrics.get("insider_network_accounts"),
        "risks": [
            {
                "name": r.get("name"),
                "level": r.get("level"),
                "value": r.get("value"),
            }
            for r in risks[:8]
            if isinstance(r, dict)
        ],
    }
