"""Gemini structured JSON scorer for surviving Solana memecoin candidates."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

load_dotenv()

log = logging.getLogger("memecoin-scanner.ai")

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
MIN_CONVICTION_SCORE = 70


class TokenEvaluation(BaseModel):
    """Strict Pydantic schema returned by Gemini."""

    conviction_score: int = Field(
        ge=0,
        le=100,
        description="Overall conviction score from 0 to 100. Alert only if >= 70.",
    )
    narrative_score: int = Field(
        ge=1,
        le=10,
        description="Narrative originality and meme strength from 1 to 10.",
    )
    is_likely_copycat: bool = Field(
        description="True if the token looks like a clone, beta, or recycled ticker."
    )
    reasons_pass: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 short bullet reasons why the token stands out.",
    )
    red_flags: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 short bullet red flags or risks.",
    )


def _extract_socials(
    pair: dict[str, Any],
    profile: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    """Collect X/Twitter, Telegram, and website URLs from DexScreener profile & pair data."""
    x_links: list[str] = []
    tg_links: list[str] = []
    websites: list[str] = []

    def _add(url: str | None, link_type: str = "") -> None:
        if not url:
            return
        u = str(url).strip()
        lt = link_type.lower()
        low = u.lower()
        if lt in {"twitter", "x"} or "twitter.com" in low or "x.com/" in low:
            if u not in x_links:
                x_links.append(u)
        elif lt == "telegram" or "t.me/" in low:
            if u not in tg_links:
                tg_links.append(u)
        elif u not in websites:
            websites.append(u)

    if profile:
        for link in profile.get("links") or []:
            if isinstance(link, dict):
                _add(link.get("url"), str(link.get("type") or link.get("label") or ""))

    info = pair.get("info") or {}
    if isinstance(info, dict):
        for w in info.get("websites") or []:
            if isinstance(w, dict):
                _add(w.get("url"), "website")
        for s in info.get("socials") or []:
            if isinstance(s, dict):
                _add(s.get("url"), str(s.get("type") or ""))

    return {"x": x_links, "telegram": tg_links, "website": websites}


def build_token_payload(
    *,
    name: str,
    ticker: str,
    description: str | None,
    socials: dict[str, list[str]],
    market_cap: float,
    volume_5m: float,
    volume_1h: float,
    buys_5m: int,
    sells_5m: int,
    buys_1h: int,
    sells_1h: int,
    price_change_5m_pct: float,
    age_minutes: float | None,
    rugcheck_summary: dict[str, Any],
    smart_wallet_hits: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble the exact fields passed to Gemini."""
    return {
        "name": name,
        "ticker": ticker,
        "description": description or "",
        "socials": socials,
        "market_cap_usd": round(market_cap, 2),
        "age_minutes": age_minutes,
        "price_change_5m_pct": round(price_change_5m_pct, 2),
        "volume_5m_usd": round(volume_5m, 2),
        "volume_1h_usd": round(volume_1h, 2),
        "txns_5m": {"buys": buys_5m, "sells": sells_5m},
        "txns_1h": {"buys": buys_1h, "sells": sells_1h},
        "smart_wallet_hits": smart_wallet_hits or [],
        "rugcheck_summary": rugcheck_summary,
    }


def score_token(
    *,
    pair: dict[str, Any],
    rugcheck_summary: dict[str, Any],
    profile: dict[str, Any] | None = None,
    pair_metrics: dict[str, Any] | None = None,
    smart_wallet_hits: list[str] | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> TokenEvaluation | None:
    """Score a surviving Solana token with Gemini and return strict `TokenEvaluation` JSON."""
    resolved_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
    if not resolved_key or resolved_key == "your_gemini_api_key_here":
        log.error("GEMINI_API_KEY is missing or still set to the placeholder value.")
        return None

    base = pair.get("baseToken") or {}
    volume = pair.get("volume") or {}
    txns = pair.get("txns") or {}
    txns_5m = txns.get("m5") or {}
    txns_1h = txns.get("h1") or {}
    price_change = pair.get("priceChange") or {}
    pm = pair_metrics or {}

    mcap = float(pair.get("marketCap") or pair.get("fdv") or 0.0)
    payload = build_token_payload(
        name=str(base.get("name") or ""),
        ticker=str(base.get("symbol") or ""),
        description=(profile or {}).get("description"),
        socials=_extract_socials(pair, profile),
        market_cap=mcap,
        volume_5m=float(volume.get("m5") or 0.0),
        volume_1h=float(volume.get("h1") or 0.0),
        buys_5m=int(txns_5m.get("buys") or 0),
        sells_5m=int(txns_5m.get("sells") or 0),
        buys_1h=int(txns_1h.get("buys") or 0),
        sells_1h=int(txns_1h.get("sells") or 0),
        price_change_5m_pct=float(pm.get("price_change_5m_pct", price_change.get("m5") or 0.0)),
        age_minutes=pm.get("age_minutes"),
        rugcheck_summary=rugcheck_summary,
        smart_wallet_hits=smart_wallet_hits,
    )

    prompt = (
        "You are a disciplined, skeptical EARLY-ENTRY Solana memecoin analyst.\n"
        "Your goal is catching promising coins BEFORE they boom — NOT chasing already-pumped charts.\n"
        "Evaluate the token strictly using the provided data:\n"
        "1. Early organic momentum (REWARD): low market cap ($8K-$60K), rising 5m buy pressure "
        "(buys_5m noticeably higher than sells_5m), healthy active 5m volume, young age (<= 30m), "
        "and any smart_wallet_hits.\n"
        "2. Already-pumped / vertical chart (PENALIZE): steep 5m spikes approaching +150%, "
        "overheated price action, or signs of chasing a local top.\n"
        "3. Narrative strength & originality: fresh meme hook, clear identity, real socials (X/TG/site). "
        "Flag copycats, clones, or recycled '2.0'/'AI'/'BABY' tickers.\n"
        "4. RugCheck cleanliness: penalize residual warnings, high top-10 concentration, or insider flags.\n\n"
        "Return strict JSON matching the schema. Only score conviction_score >= 70 for "
        "genuinely early, organic, non-copycat setups. Keep reasons_pass and red_flags to "
        "at most 3 short plain-English strings each.\n\n"
        f"Token data:\n```json\n{json.dumps(payload, indent=2, ensure_ascii=False)}\n```"
    )

    resolved_model = model or os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL

    try:
        client = genai.Client(api_key=resolved_key)
        response = client.models.generate_content(
            model=resolved_model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": TokenEvaluation,
            },
        )
        if response.parsed is not None:
            if isinstance(response.parsed, TokenEvaluation):
                return response.parsed
            return TokenEvaluation.model_validate(response.parsed)
        if not response.text:
            log.warning("Gemini returned an empty response.")
            return None
        return TokenEvaluation.model_validate_json(response.text)
    except Exception as exc:
        log.error("Gemini scoring failed for %s: %s", payload["ticker"] or "UNKNOWN", exc)
        return None


def should_alert(
    evaluation: TokenEvaluation | None,
    min_conviction: int = MIN_CONVICTION_SCORE,
) -> bool:
    """Only trigger an alert when conviction_score >= threshold (default 70)."""
    return evaluation is not None and evaluation.conviction_score >= min_conviction
