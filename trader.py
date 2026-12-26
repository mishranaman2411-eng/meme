"""Pump.fun automated trading module via PumpPortal Local Transaction API.

SAFETY:
- `DRY_RUN=true` by default so NO real SOL is ever spent unless explicitly disabled.
- `SOLANA_PRIVATE_KEY` is NEVER logged, printed, or returned in any dict/error message.
- Safety caps (`MAX_OPEN_TRADES`, `DAILY_MAX_LOSS_SOL`) are checked before every buy.
"""

from __future__ import annotations

import base64
import logging
import os
from typing import Any

from dotenv import load_dotenv
import requests

load_dotenv()

log = logging.getLogger("memecoin-scanner.trader")

PUMPPORTAL_TRADE_LOCAL_URL = "https://pumpportal.fun/api/trade-local"
DEFAULT_RPC_URL = "https://api.mainnet-beta.solana.com"
HTTP_TIMEOUT_SECONDS = 20


def is_dry_run() -> bool:
    """Return True unless DRY_RUN is explicitly set to false/0/no."""
    raw = os.getenv("DRY_RUN", "true").strip().lower()
    return raw not in {"false", "0", "no", "off"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def get_trading_config() -> dict[str, Any]:
    """Return non-secret trading configuration."""
    return {
        "dry_run": is_dry_run(),
        "rpc_url": os.getenv("SOLANA_RPC_URL", DEFAULT_RPC_URL).strip() or DEFAULT_RPC_URL,
        "trade_amount_sol": _env_float("TRADE_AMOUNT_SOL", 0.01),
        "max_open_trades": _env_int("MAX_OPEN_TRADES", 2),
        "daily_max_loss_sol": _env_float("DAILY_MAX_LOSS_SOL", 0.05),
        "slippage_pct": _env_float("SLIPPAGE_PCT", 15.0),
        "priority_fee_sol": _env_float("PRIORITY_FEE_SOL", 0.0005),
        "has_private_key": bool(os.getenv("SOLANA_PRIVATE_KEY", "").strip()),
    }


def _load_keypair() -> Any:
    """Lazily load `solders` Keypair from SOLANA_PRIVATE_KEY (never logged)."""
    private_key = os.getenv("SOLANA_PRIVATE_KEY", "").strip()
    if not private_key:
        raise ValueError("SOLANA_PRIVATE_KEY is empty. Set a burner wallet key before disabling DRY_RUN.")
    try:
        from solders.keypair import Keypair
    except ImportError as exc:
        raise RuntimeError(
            "Package `solders` is required for live signing. Install it with: pip install solders"
        ) from exc
    try:
        return Keypair.from_base58_string(private_key)
    except Exception as exc:
        raise ValueError("Invalid SOLANA_PRIVATE_KEY format (expected base58 string).") from exc


def _sign_and_send_local_tx(tx_bytes: bytes, keypair: Any, rpc_url: str) -> str:
    """Sign a PumpPortal versioned transaction locally and broadcast via Solana JSON-RPC."""
    from solders.transaction import VersionedTransaction

    unsigned_tx = VersionedTransaction.from_bytes(tx_bytes)
    signed_tx = VersionedTransaction(unsigned_tx.message, [keypair])
    encoded_tx = base64.b64encode(bytes(signed_tx)).decode("ascii")

    rpc_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "sendTransaction",
        "params": [
            encoded_tx,
            {
                "encoding": "base64",
                "skipPreflight": False,
                "preflightCommitment": "confirmed",
                "maxRetries": 3,
            },
        ],
    }
    resp = requests.post(rpc_url, json=rpc_payload, timeout=HTTP_TIMEOUT_SECONDS)
    resp.raise_for_status()
    data = resp.json()
    if data.get("error"):
        raise RuntimeError(f"RPC sendTransaction error: {data['error']}")
    signature = data.get("result")
    if not signature:
        raise RuntimeError("RPC sendTransaction returned no signature.")
    return str(signature)


def _execute_local_trade(
    *,
    action: str,
    mint: str,
    amount: float | str,
    denominated_in_sol: str,
) -> dict[str, Any]:
    cfg = get_trading_config()
    keypair = _load_keypair()

    payload = {
        "publicKey": str(keypair.pubkey()),
        "action": action,
        "mint": mint,
        "denominatedInSol": denominated_in_sol,
        "amount": amount,
        "slippage": cfg["slippage_pct"],
        "priorityFee": cfg["priority_fee_sol"],
        "pool": "auto",
    }

    resp = requests.post(
        PUMPPORTAL_TRADE_LOCAL_URL,
        json=payload,
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"PumpPortal trade-local HTTP {resp.status_code}: {resp.text[:250]}")

    signature = _sign_and_send_local_tx(resp.content, keypair, cfg["rpc_url"])
    return {
        "ok": True,
        "dry_run": False,
        "action": action,
        "mint": mint,
        "amount": amount,
        "signature": signature,
    }


def buy_token(
    mint: str,
    sol_amount: float | None = None,
    *,
    open_trades_count: int = 0,
    daily_loss_sol: float = 0.0,
) -> dict[str, Any]:
    """Buy a token on Pump.fun / PumpSwap via PumpPortal Local Transaction API."""
    cfg = get_trading_config()
    amount = float(cfg["trade_amount_sol"] if sol_amount is None else sol_amount)

    if open_trades_count >= cfg["max_open_trades"]:
        reason = f"Safety cap: open trades ({open_trades_count}) >= MAX_OPEN_TRADES ({cfg['max_open_trades']})"
        log.warning("BUY blocked for %s: %s", mint[:8], reason)
        return {"ok": False, "dry_run": cfg["dry_run"], "action": "buy", "mint": mint, "error": reason}

    if daily_loss_sol >= cfg["daily_max_loss_sol"]:
        reason = f"Safety cap: daily loss ({daily_loss_sol:.4f} SOL) >= DAILY_MAX_LOSS_SOL ({cfg['daily_max_loss_sol']:.4f} SOL)"
        log.warning("BUY blocked for %s: %s", mint[:8], reason)
        return {"ok": False, "dry_run": cfg["dry_run"], "action": "buy", "mint": mint, "error": reason}

    if cfg["dry_run"]:
        log.info(
            f"[DRY RUN] Would BUY {amount:.4f} SOL of {mint} (slippage={cfg['slippage_pct']}%, fee={cfg['priority_fee_sol']} SOL, pool=auto)"
        )
        return {
            "ok": True,
            "dry_run": True,
            "action": "buy",
            "mint": mint,
            "amount_sol": amount,
            "signature": "DRY_RUN_BUY",
        }

    try:
        result = _execute_local_trade(
            action="buy",
            mint=mint,
            amount=amount,
            denominated_in_sol="true",
        )
        log.info(f"[LIVE] BUY executed | {amount:.4f} SOL of {mint} | sig={result['signature']}")
        return result
    except Exception as exc:
        log.error(f"[LIVE] BUY failed for {mint[:8]}: {exc}")
        return {"ok": False, "dry_run": False, "action": "buy", "mint": mint, "error": str(exc)}


def sell_token(mint: str, percent: str = "100%") -> dict[str, Any]:
    """Sell a token on Pump.fun / PumpSwap via PumpPortal Local Transaction API."""
    cfg = get_trading_config()

    if cfg["dry_run"]:
        log.info(
            f"[DRY RUN] Would SELL {percent} of {mint} (slippage={cfg['slippage_pct']}%, fee={cfg['priority_fee_sol']} SOL, pool=auto)"
        )
        return {
            "ok": True,
            "dry_run": True,
            "action": "sell",
            "mint": mint,
            "percent": percent,
            "signature": "DRY_RUN_SELL",
        }

    try:
        result = _execute_local_trade(
            action="sell",
            mint=mint,
            amount=percent,
            denominated_in_sol="false",
        )
        log.info(f"[LIVE] SELL executed | {percent} of {mint} | sig={result['signature']}")
        return result
    except Exception as exc:
        log.error(f"[LIVE] SELL failed for {mint[:8]}: {exc}")
        return {"ok": False, "dry_run": False, "action": "sell", "mint": mint, "error": str(exc)}
