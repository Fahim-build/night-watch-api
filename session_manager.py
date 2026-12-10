"""In-memory session, ledger, out-of-order sequencing, and feature engine for Night Watch."""

from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any

from rule_compiler import (
    EVENT_FIELD_KEYWORDS,
    CompiledRuleset,
    RuleCompilationError,
    compile_ruleset,
    eval_condition,
)

DHAKA_TZ = timezone(timedelta(hours=6))

MONEY_IN_TYPES: frozenset[str] = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})
MONEY_OUT_TYPES: frozenset[str] = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})
MONEY_TYPES: frozenset[str] = MONEY_IN_TYPES | MONEY_OUT_TYPES

ALL_EVENT_TYPES: frozenset[str] = (
    MONEY_TYPES
    | frozenset(
        {
            "SESSION_START",
            "SESSION_END",
            "RULES_UPDATE",
            "LOGIN",
            "DEVICE_CHANGE",
            "SIM_SWAP",
            "PASSWORD_RESET",
            "BENEFICIARY_ADD",
            "ANALYST_VERDICT",
        }
    )
)

VALID_SEGMENTS: frozenset[str] = frozenset(
    {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}
)
VALID_AGE_BANDS: frozenset[str] = frozenset({"18-25", "26-35", "36-45", "46-59", "60+"})
VALID_RAILS: frozenset[str] = frozenset({"NPSB", "BEFTN", "RTGS", "INTERNAL"})
VALID_ENTRY_MODES: frozenset[str] = frozenset({"ONLINE", "POS"})
VALID_VERDICTS: frozenset[str] = frozenset({"FRAUD", "LEGIT"})
VALID_DECISIONS: frozenset[str] = frozenset({"APPROVE", "HOLD", "DECLINE"})
VALID_REASONS: frozenset[str] = frozenset(
    {
        "ACCOUNT_TAKEOVER",
        "MULE_ACTIVITY",
        "SOCIAL_ENGINEERING_SCAM",
        "CARD_TESTING",
        "DORMANT_REACTIVATION",
        "NONE",
    }
)


class RequestValidationError(Exception):
    """Raised when an incoming event fails HTTP 400/409 validation."""

    def __init__(self, status_code: int, error_code: str) -> None:
        super().__init__(error_code)
        self.status_code = status_code
        self.error_code = error_code


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _parse_ts(ts_str: Any) -> datetime | None:
    if not isinstance(ts_str, str) or not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(ts_str)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt


def _parse_date(d_str: Any) -> date | None:
    if not isinstance(d_str, str) or len(d_str) != 10:
        return None
    try:
        return date.fromisoformat(d_str)
    except ValueError:
        return None


def _json_equal(a: Any, b: Any) -> bool:
    """Strict JSON equality distinguishing bool from int."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _typed_key(val: Any) -> tuple[str, Any]:
    """Distinct key preserving JSON type differences."""
    if isinstance(val, bool):
        return ("bool", val)
    if _is_int(val):
        return ("int", val)
    if isinstance(val, str):
        return ("str", val)
    return (type(val).__name__, val)


def _get_nested(obj: dict[str, Any], path: str) -> Any:
    """Resolve dotted event.<path> returning None if absent or null."""
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
        if cur is None:
            return None
    return cur


# ---------------------------------------------------------------------------
# Validation Helpers (Problem Statement §7 & §8.4)
# ---------------------------------------------------------------------------

def _require_fields(obj: dict[str, Any], keys: tuple[str, ...]) -> None:
    for k in keys:
        if k not in obj or obj[k] is None:
            raise RequestValidationError(400, "MISSING_FIELD")


def _validate_customer(cust: Any) -> None:
    if not isinstance(cust, dict):
        raise RequestValidationError(400, "INVALID_FIELD")
    _require_fields(
        cust,
        (
            "id",
            "segment",
            "age_band",
            "account_age_days",
            "last_active_days",
            "avg_monthly_out",
            "home_geo",
        ),
    )
    if not isinstance(cust["id"], str) or not cust["id"]:
        raise RequestValidationError(400, "INVALID_FIELD")
    if cust["segment"] not in VALID_SEGMENTS:
        raise RequestValidationError(400, "INVALID_FIELD")
    if cust["age_band"] not in VALID_AGE_BANDS:
        raise RequestValidationError(400, "INVALID_FIELD")
    if not _is_int(cust["account_age_days"]) or cust["account_age_days"] < 0:
        raise RequestValidationError(400, "INVALID_FIELD")
    if not _is_int(cust["last_active_days"]) or cust["last_active_days"] < 0:
        raise RequestValidationError(400, "INVALID_FIELD")
    if not _is_int(cust["avg_monthly_out"]) or cust["avg_monthly_out"] < 0:
        raise RequestValidationError(400, "INVALID_FIELD")
    if not isinstance(cust["home_geo"], str):
        raise RequestValidationError(400, "INVALID_FIELD")


def _validate_ruleset_obj(rules: Any) -> None:
    if not isinstance(rules, dict):
        raise RequestValidationError(400, "INVALID_FIELD")
    _require_fields(rules, ("version", "default", "rules"))
    if not isinstance(rules["version"], str):
        raise RequestValidationError(400, "INVALID_FIELD")
    default = rules["default"]
    if not isinstance(default, dict):
        raise RequestValidationError(400, "INVALID_FIELD")
    _require_fields(default, ("decision", "reason"))
    if default["decision"] not in VALID_DECISIONS or default["reason"] not in VALID_REASONS:
        raise RequestValidationError(400, "INVALID_FIELD")
    if not isinstance(rules["rules"], list):
        raise RequestValidationError(400, "INVALID_FIELD")
    for r in rules["rules"]:
        if not isinstance(r, dict):
            raise RequestValidationError(400, "INVALID_FIELD")
        _require_fields(r, ("id", "priority", "enabled", "text"))
        if not isinstance(r["id"], str) or not r["id"]:
            raise RequestValidationError(400, "INVALID_FIELD")
        if not _is_int(r["priority"]):
            raise RequestValidationError(400, "INVALID_FIELD")
        if not isinstance(r["enabled"], bool):
            raise RequestValidationError(400, "INVALID_FIELD")
        if not isinstance(r["text"], str):
            raise RequestValidationError(400, "INVALID_FIELD")


def validate_event_envelope_and_fields(event: dict[str, Any]) -> datetime:
    """Validate envelope and type-specific required fields; return parsed ts."""
    _require_fields(event, ("session_id", "seq", "type", "ts", "received_at"))

    if not isinstance(event["session_id"], str) or not event["session_id"]:
        raise RequestValidationError(400, "INVALID_FIELD")
    if not _is_int(event["seq"]) or event["seq"] < 1:
        raise RequestValidationError(400, "INVALID_FIELD")
    if not isinstance(event["type"], str) or event["type"] not in ALL_EVENT_TYPES:
        raise RequestValidationError(400, "UNKNOWN_TYPE")

    ts_dt = _parse_ts(event["ts"])
    recv_dt = _parse_ts(event["received_at"])
    if ts_dt is None or recv_dt is None or recv_dt < ts_dt:
        raise RequestValidationError(400, "INVALID_FIELD")

    etype = event["type"]

    if etype == "SESSION_START":
        if event["seq"] != 1:
            raise RequestValidationError(400, "INVALID_FIELD")
        _require_fields(event, ("config",))
        cfg = event["config"]
        if not isinstance(cfg, dict):
            raise RequestValidationError(400, "INVALID_FIELD")
        _require_fields(
            cfg,
            ("night_start", "night_end", "hold_capacity_per_hour", "gap_timeout_ms", "accounts", "rules"),
        )
        if _parse_ts(cfg["night_start"]) is None or _parse_ts(cfg["night_end"]) is None:
            raise RequestValidationError(400, "INVALID_FIELD")
        if not _is_int(cfg["hold_capacity_per_hour"]) or cfg["hold_capacity_per_hour"] < 0:
            raise RequestValidationError(400, "INVALID_FIELD")
        if not _is_int(cfg["gap_timeout_ms"]) or cfg["gap_timeout_ms"] < 0:
            raise RequestValidationError(400, "INVALID_FIELD")
        if not isinstance(cfg["accounts"], list):
            raise RequestValidationError(400, "INVALID_FIELD")
        for acc in cfg["accounts"]:
            if not isinstance(acc, dict):
                raise RequestValidationError(400, "INVALID_FIELD")
            _require_fields(acc, ("account_id", "customer_id", "balance"))
            if not isinstance(acc["account_id"], str) or not acc["account_id"]:
                raise RequestValidationError(400, "INVALID_FIELD")
            if not isinstance(acc["customer_id"], str) or not acc["customer_id"]:
                raise RequestValidationError(400, "INVALID_FIELD")
            if not _is_int(acc["balance"]) or acc["balance"] < 0:
                raise RequestValidationError(400, "INVALID_FIELD")
        _validate_ruleset_obj(cfg["rules"])
        return ts_dt

    if etype == "SESSION_END":
        return ts_dt

    if etype == "RULES_UPDATE":
        _require_fields(event, ("rules",))
        _validate_ruleset_obj(event["rules"])
        return ts_dt

    if etype == "ANALYST_VERDICT":
        _require_fields(event, ("ref_seq", "verdict"))
        if not _is_int(event["ref_seq"]) or event["ref_seq"] < 1:
            raise RequestValidationError(400, "INVALID_FIELD")
        if event["verdict"] not in VALID_VERDICTS:
            raise RequestValidationError(400, "INVALID_FIELD")
        return ts_dt

    # All remaining event types require customer
    _require_fields(event, ("customer",))
    _validate_customer(event["customer"])

    if etype == "SIM_SWAP":
        return ts_dt

    if etype == "LOGIN":
        _require_fields(event, ("device_id", "geo", "success"))
        if not isinstance(event["device_id"], str) or not isinstance(event["geo"], str):
            raise RequestValidationError(400, "INVALID_FIELD")
        if not isinstance(event["success"], bool):
            raise RequestValidationError(400, "INVALID_FIELD")
        return ts_dt

    if etype == "DEVICE_CHANGE":
        _require_fields(event, ("old_device_id", "new_device_id"))
        if not isinstance(event["old_device_id"], str) or not isinstance(event["new_device_id"], str):
            raise RequestValidationError(400, "INVALID_FIELD")
        return ts_dt

    if etype == "PASSWORD_RESET":
        _require_fields(event, ("device_id", "method"))
        if not isinstance(event["device_id"], str) or not isinstance(event["method"], str):
            raise RequestValidationError(400, "INVALID_FIELD")
        return ts_dt

    if etype == "BENEFICIARY_ADD":
        _require_fields(event, ("beneficiary",))
        ben = event["beneficiary"]
        if not isinstance(ben, dict):
            raise RequestValidationError(400, "INVALID_FIELD")
        _require_fields(ben, ("account_id", "bank", "name"))
        if (
            not isinstance(ben["account_id"], str)
            or not isinstance(ben["bank"], str)
            or not isinstance(ben["name"], str)
        ):
            raise RequestValidationError(400, "INVALID_FIELD")
        return ts_dt

    # Money events: account_id and positive integer amount required
    _require_fields(event, ("account_id", "amount"))
    if not isinstance(event["account_id"], str) or not event["account_id"]:
        raise RequestValidationError(400, "INVALID_FIELD")
    if not _is_int(event["amount"]) or event["amount"] <= 0:
        raise RequestValidationError(400, "INVALID_FIELD")

    if etype == "SALARY_CREDIT":
        _require_fields(event, ("source",))
        if not isinstance(event["source"], str):
            raise RequestValidationError(400, "INVALID_FIELD")
    elif etype == "REMITTANCE_IN":
        _require_fields(event, ("source_country",))
        if not isinstance(event["source_country"], str):
            raise RequestValidationError(400, "INVALID_FIELD")
    elif etype == "BILL_PAY":
        _require_fields(event, ("biller_category",))
        if not isinstance(event["biller_category"], str):
            raise RequestValidationError(400, "INVALID_FIELD")
    elif etype == "CARD_TXN":
        _require_fields(event, ("card_id", "merchant", "entry_mode"))
        if not isinstance(event["card_id"], str):
            raise RequestValidationError(400, "INVALID_FIELD")
        merch = event["merchant"]
        if not isinstance(merch, dict):
            raise RequestValidationError(400, "INVALID_FIELD")
        _require_fields(merch, ("id", "category", "country"))
        if (
            not isinstance(merch["id"], str)
            or not isinstance(merch["category"], str)
            or not isinstance(merch["country"], str)
        ):
            raise RequestValidationError(400, "INVALID_FIELD")
        if event["entry_mode"] not in VALID_ENTRY_MODES:
            raise RequestValidationError(400, "INVALID_FIELD")
    elif etype == "MFS_CASHOUT":
        _require_fields(event, ("agent_id", "geo"))
        if not isinstance(event["agent_id"], str) or not isinstance(event["geo"], str):
            raise RequestValidationError(400, "INVALID_FIELD")
        if "memo" in event and event["memo"] is not None and not isinstance(event["memo"], str):
            raise RequestValidationError(400, "INVALID_FIELD")
    elif etype == "TRANSFER":
        _require_fields(event, ("rail", "device_id", "geo", "counterparty"))
        if event["rail"] not in VALID_RAILS:
            raise RequestValidationError(400, "INVALID_FIELD")
        if not isinstance(event["device_id"], str) or not isinstance(event["geo"], str):
            raise RequestValidationError(400, "INVALID_FIELD")
        cp = event["counterparty"]
        if not isinstance(cp, dict):
            raise RequestValidationError(400, "INVALID_FIELD")
        _require_fields(cp, ("account_id", "bank", "name"))
        if "first_seen" not in cp:
            raise RequestValidationError(400, "MISSING_FIELD")
        if (
            not isinstance(cp["account_id"], str)
            or not isinstance(cp["bank"], str)
            or not isinstance(cp["name"], str)
        ):
            raise RequestValidationError(400, "INVALID_FIELD")
        if cp["first_seen"] is not None and _parse_date(cp["first_seen"]) is None:
            raise RequestValidationError(400, "INVALID_FIELD")
        if "memo" in event and event["memo"] is not None and not isinstance(event["memo"], str):
            raise RequestValidationError(400, "INVALID_FIELD")

    return ts_dt


# ---------------------------------------------------------------------------
# Session State & Data Structures
# ---------------------------------------------------------------------------

@dataclass
class AccountState:
    account_id: str
    customer_id: str
    balance: int
    available_balance: int
    frozen: bool = False


@dataclass
class OpenHold:
    seq: int
    account_id: str
    amount: int
    is_internal: bool
    dest_account_id: str | None = None
    resolved: str | None = None  # "FRAUD" or "LEGIT"


@dataclass
class StoredResult:
    payload: dict[str, Any]
    status_code: int
    body: dict[str, Any]


@dataclass
class HistoryEntry:
    seq: int
    ts_sec: int
    dt_dhaka: datetime
    event: dict[str, Any]
    decision: str


@dataclass
class SessionState:
    session_id: str
    gap_timeout_ms: int = 1500
    hold_capacity_per_hour: int = 0
    accounts: dict[str, AccountState] = field(default_factory=dict)
    ruleset: CompiledRuleset = field(
        default_factory=lambda: CompiledRuleset("empty", "APPROVE", "NONE", [], set())
    )
    next_seq: int = 1
    processed: dict[int, StoredResult] = field(default_factory=dict)
    inflight_payloads: dict[int, dict[str, Any]] = field(default_factory=dict)
    inflight_events: dict[int, asyncio.Event] = field(default_factory=dict)
    inflight_ts: dict[int, datetime] = field(default_factory=dict)
    history: list[HistoryEntry] = field(default_factory=list)
    history_by_seq: dict[int, HistoryEntry] = field(default_factory=dict)
    holds_by_seq: dict[int, OpenHold] = field(default_factory=dict)
    holds_used_in_hour: dict[tuple[int, int, int, int], int] = field(default_factory=dict)
    confirmed_fraud_payees: set[str] = field(default_factory=set)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    gap_timer_task: asyncio.Task[None] | None = None
    gap_timer_seq: int | None = None


# ---------------------------------------------------------------------------
# Feature & Built-in Fact Computation
# ---------------------------------------------------------------------------

def _compute_single_feature(
    feat_name: str,
    event: dict[str, Any],
    ts_sec: int,
    history: list[HistoryEntry],
) -> Any:
    """Compute a single Keyword Table feature f.<name> strictly from history up to ts_sec."""
    etype = event["type"]

    # 1. Latest-value features
    if feat_name == "f.last_memo":
        acct = event.get("account_id")
        if acct is None:
            return None
        for entry in reversed(history):
            if entry.event["type"] == "TRANSFER" and entry.event.get("account_id") == acct:
                return entry.event.get("memo")
        return None

    if feat_name == "f.last_out_memo":
        acct = event.get("account_id")
        if acct is None:
            return None
        for entry in reversed(history):
            if entry.event["type"] in ("TRANSFER", "MFS_CASHOUT") and entry.event.get("account_id") == acct:
                return entry.event.get("memo")
        return None

    if feat_name == "f.last_reset_method":
        cust_id = _get_nested(event, "customer.id")
        if cust_id is None:
            return None
        for entry in reversed(history):
            if entry.event["type"] == "PASSWORD_RESET" and _get_nested(entry.event, "customer.id") == cust_id:
                return entry.event.get("method")
        return None

    if feat_name == "f.new_device":
        cust_id = _get_nested(event, "customer.id")
        if cust_id is None:
            return None
        for entry in reversed(history):
            if entry.event["type"] == "DEVICE_CHANGE" and _get_nested(entry.event, "customer.id") == cust_id:
                return entry.event.get("new_device_id")
        return None

    # 2. Minutes-since features
    if feat_name == "f.mins_since_sim_swap":
        cust_id = _get_nested(event, "customer.id")
        if cust_id is None:
            return None
        for entry in reversed(history):
            if entry.event["type"] == "SIM_SWAP" and _get_nested(entry.event, "customer.id") == cust_id:
                return (ts_sec - entry.ts_sec) // 60
        return None

    if feat_name == "f.mins_since_device_change":
        cust_id = _get_nested(event, "customer.id")
        if cust_id is None:
            return None
        for entry in reversed(history):
            if entry.event["type"] == "DEVICE_CHANGE" and _get_nested(entry.event, "customer.id") == cust_id:
                return (ts_sec - entry.ts_sec) // 60
        return None

    if feat_name == "f.mins_since_reset":
        cust_id = _get_nested(event, "customer.id")
        if cust_id is None:
            return None
        for entry in reversed(history):
            if entry.event["type"] == "PASSWORD_RESET" and _get_nested(entry.event, "customer.id") == cust_id:
                return (ts_sec - entry.ts_sec) // 60
        return None

    if feat_name == "f.mins_since_fail":
        cust_id = _get_nested(event, "customer.id")
        if cust_id is None:
            return None
        for entry in reversed(history):
            if (
                entry.event["type"] == "LOGIN"
                and _get_nested(entry.event, "customer.id") == cust_id
                and entry.event.get("success") is False
            ):
                return (ts_sec - entry.ts_sec) // 60
        return None

    if feat_name == "f.mins_since_login":
        cust_id = _get_nested(event, "customer.id")
        if cust_id is None:
            return None
        for entry in reversed(history):
            if (
                entry.event["type"] == "LOGIN"
                and _get_nested(entry.event, "customer.id") == cust_id
                and entry.event.get("success") is True
            ):
                return (ts_sec - entry.ts_sec) // 60
        return None

    if feat_name == "f.mins_since_out":
        acct = event.get("account_id")
        if acct is None:
            return None
        for entry in reversed(history):
            if entry.event["type"] in MONEY_OUT_TYPES and entry.event.get("account_id") == acct:
                return (ts_sec - entry.ts_sec) // 60
        return None

    # 3. Windowed features
    def in_win(entry_ts: int, mins: int) -> bool:
        return ts_sec - mins * 60 <= entry_ts <= ts_sec

    if feat_name == "f.agents_90m":
        acct = event.get("account_id")
        if acct is None:
            return None
        seen: set[tuple[str, Any]] = set()
        for entry in history:
            if (
                in_win(entry.ts_sec, 90)
                and entry.event["type"] == "MFS_CASHOUT"
                and entry.event.get("account_id") == acct
                and entry.event.get("agent_id") is not None
            ):
                seen.add(_typed_key(entry.event["agent_id"]))
        if etype == "MFS_CASHOUT" and event.get("agent_id") is not None:
            seen.add(_typed_key(event["agent_id"]))
        return len(seen)

    if feat_name == "f.bills_20m":
        acct = event.get("account_id")
        if acct is None:
            return None
        return sum(
            1
            for e in history
            if in_win(e.ts_sec, 20)
            and e.event["type"] == "BILL_PAY"
            and e.event.get("account_id") == acct
        )

    if feat_name in ("f.card_cnt_5m", "f.card_count_10m", "f.card_txn_15m", "f.card_30m"):
        win_m = {"f.card_cnt_5m": 5, "f.card_count_10m": 10, "f.card_txn_15m": 15, "f.card_30m": 30}[feat_name]
        card = event.get("card_id")
        if card is None:
            return None
        return sum(
            1
            for e in history
            if in_win(e.ts_sec, win_m)
            and e.event["type"] == "CARD_TXN"
            and e.event.get("card_id") == card
        )

    if feat_name == "f.small_card_10m":
        card = event.get("card_id")
        if card is None:
            return None
        return sum(
            1
            for e in history
            if in_win(e.ts_sec, 10)
            and e.event["type"] == "CARD_TXN"
            and e.event.get("card_id") == card
            and _is_int(e.event.get("amount"))
            and e.event["amount"] <= 100
        )

    if feat_name == "f.card_max_120m":
        card = event.get("card_id")
        if card is None:
            return None
        vals = [
            e.event["amount"]
            for e in history
            if in_win(e.ts_sec, 120)
            and e.event["type"] == "CARD_TXN"
            and e.event.get("card_id") == card
            and _is_int(e.event.get("amount"))
        ]
        if etype == "CARD_TXN" and _is_int(event.get("amount")):
            vals.append(event["amount"])
        return max(vals) if vals else None

    if feat_name == "f.card_max_30m":
        card = event.get("card_id")
        if card is None:
            return None
        vals = [
            e.event["amount"]
            for e in history
            if in_win(e.ts_sec, 30)
            and e.event["type"] == "CARD_TXN"
            and e.event.get("card_id") == card
            and _is_int(e.event.get("amount"))
        ]
        return max(vals) if vals else None

    if feat_name == "f.cash_count_60m":
        cust = _get_nested(event, "customer.id")
        if cust is None:
            return None
        return sum(
            1
            for e in history
            if in_win(e.ts_sec, 60)
            and e.event["type"] == "MFS_CASHOUT"
            and _get_nested(e.event, "customer.id") == cust
        )

    if feat_name == "f.cash_max_45m":
        acct = event.get("account_id")
        if acct is None:
            return None
        vals = [
            e.event["amount"]
            for e in history
            if in_win(e.ts_sec, 45)
            and e.event["type"] == "MFS_CASHOUT"
            and e.event.get("account_id") == acct
            and _is_int(e.event.get("amount"))
        ]
        return max(vals) if vals else None

    if feat_name == "f.cashouts_10m":
        acct = event.get("account_id")
        if acct is None:
            return None
        return sum(
            1
            for e in history
            if in_win(e.ts_sec, 10)
            and e.event["type"] == "MFS_CASHOUT"
            and e.event.get("account_id") == acct
        )

    if feat_name in ("f.senders_15m", "f.cp_senders_30m", "f.senders_to_cp_60m", "f.payers_60m"):
        cp_acct = _get_nested(event, "counterparty.account_id")
        if cp_acct is None:
            return None
        win_m, inc = {
            "f.senders_15m": (15, True),
            "f.cp_senders_30m": (30, True),
            "f.senders_to_cp_60m": (60, True),
            "f.payers_60m": (60, False),
        }[feat_name]
        seen_senders: set[tuple[str, Any]] = set()
        for e in history:
            if (
                in_win(e.ts_sec, win_m)
                and e.event["type"] == "TRANSFER"
                and _get_nested(e.event, "counterparty.account_id") == cp_acct
                and e.event.get("account_id") is not None
            ):
                seen_senders.add(_typed_key(e.event["account_id"]))
        if inc and etype == "TRANSFER" and event.get("account_id") is not None:
            seen_senders.add(_typed_key(event["account_id"]))
        return len(seen_senders)

    if feat_name == "f.cust_amt_60m":
        cust = _get_nested(event, "customer.id")
        if cust is None:
            return None
        return sum(
            e.event["amount"]
            for e in history
            if in_win(e.ts_sec, 60)
            and e.event["type"] in ("TRANSFER", "LOGIN")
            and _get_nested(e.event, "customer.id") == cust
            and _is_int(e.event.get("amount"))
        )

    if feat_name == "f.dev_big_60m":
        dev = event.get("device_id")
        if dev is None:
            return None
        return sum(
            1
            for e in history
            if in_win(e.ts_sec, 60)
            and e.event["type"] in ("TRANSFER", "MFS_CASHOUT")
            and e.event.get("device_id") == dev
            and _is_int(e.event.get("amount"))
            and e.event["amount"] >= 10000
        )

    if feat_name == "f.dev_fail_30m":
        dev = event.get("device_id")
        if dev is None:
            return None
        return sum(
            1
            for e in history
            if in_win(e.ts_sec, 30)
            and e.event["type"] == "LOGIN"
            and e.event.get("device_id") == dev
            and e.event.get("success") is False
        )

    if feat_name == "f.dev_people_60m":
        dev = event.get("device_id")
        if dev is None:
            return None
        seen_custs: set[tuple[str, Any]] = set()
        for e in history:
            if (
                in_win(e.ts_sec, 60)
                and e.event["type"] in ("LOGIN", "TRANSFER")
                and e.event.get("device_id") == dev
            ):
                cid = _get_nested(e.event, "customer.id")
                if cid is not None:
                    seen_custs.add(_typed_key(cid))
        return len(seen_custs)

    if feat_name == "f.devices_60m":
        cust = _get_nested(event, "customer.id")
        if cust is None:
            return None
        seen_devs: set[tuple[str, Any]] = set()
        for e in history:
            if (
                in_win(e.ts_sec, 60)
                and e.event["type"] == "LOGIN"
                and _get_nested(e.event, "customer.id") == cust
                and e.event.get("device_id") is not None
            ):
                seen_devs.add(_typed_key(e.event["device_id"]))
        return len(seen_devs)

    if feat_name in (
        "f.failed_25m",
        "f.failed_logins_20m",
        "f.failed_logins_30m",
        "f.failed_logins_45m",
        "f.failed_logins_60m",
    ):
        cust = _get_nested(event, "customer.id")
        if cust is None:
            return None
        win_m = {
            "f.failed_25m": 25,
            "f.failed_logins_20m": 20,
            "f.failed_logins_30m": 30,
            "f.failed_logins_45m": 45,
            "f.failed_logins_60m": 60,
        }[feat_name]
        return sum(
            1
            for e in history
            if in_win(e.ts_sec, win_m)
            and e.event["type"] == "LOGIN"
            and _get_nested(e.event, "customer.id") == cust
            and e.event.get("success") is False
        )

    if feat_name in (
        "f.out_count_10m",
        "f.out_count_15m",
        "f.out_count_20m",
        "f.out_count_25m",
        "f.out_count_30m",
        "f.out_cnt_60m",
    ):
        acct = event.get("account_id")
        if acct is None:
            return None
        win_m = {
            "f.out_count_10m": 10,
            "f.out_count_15m": 15,
            "f.out_count_20m": 20,
            "f.out_count_25m": 25,
            "f.out_count_30m": 30,
            "f.out_cnt_60m": 60,
        }[feat_name]
        return sum(
            1
            for e in history
            if in_win(e.ts_sec, win_m)
            and e.event["type"] in MONEY_OUT_TYPES
            and e.event.get("account_id") == acct
        )

    if feat_name == "f.out_new_sum_90m":
        acct = event.get("account_id")
        if acct is None:
            return None
        return sum(
            e.event["amount"]
            for e in history
            if in_win(e.ts_sec, 90)
            and e.event["type"] == "TRANSFER"
            and e.event.get("account_id") == acct
            and _get_nested(e.event, "counterparty.first_seen") is None
            and _is_int(e.event.get("amount"))
        )

    if feat_name in (
        "f.out_sum_15m",
        "f.out_sum_30m",
        "f.out_sum_30m_inc",
        "f.out_sum_60m",
        "f.out_sum_90m",
    ):
        acct = event.get("account_id")
        if acct is None:
            return None
        win_m, inc = {
            "f.out_sum_15m": (15, False),
            "f.out_sum_30m": (30, False),
            "f.out_sum_30m_inc": (30, True),
            "f.out_sum_60m": (60, False),
            "f.out_sum_90m": (90, False),
        }[feat_name]
        total = sum(
            e.event["amount"]
            for e in history
            if in_win(e.ts_sec, win_m)
            and e.event["type"] in MONEY_OUT_TYPES
            and e.event.get("account_id") == acct
            and _is_int(e.event.get("amount"))
        )
        if inc and etype in MONEY_OUT_TYPES and _is_int(event.get("amount")):
            total += event["amount"]
        return total

    if feat_name == "f.tr_max_60m":
        acct = event.get("account_id")
        if acct is None:
            return None
        vals = [
            e.event["amount"]
            for e in history
            if in_win(e.ts_sec, 60)
            and e.event["type"] == "TRANSFER"
            and e.event.get("account_id") == acct
            and _is_int(e.event.get("amount"))
        ]
        return max(vals) if vals else None

    return None


def _compute_builtin_fact(
    fact_name: str,
    event: dict[str, Any],
    dt_dhaka: datetime,
    ts_sec: int,
    session: SessionState,
) -> Any:
    etype = event["type"]

    if fact_name == "account.balance":
        if etype not in MONEY_OUT_TYPES:
            return None
        acct = session.accounts.get(event["account_id"])
        return acct.available_balance if acct is not None else None

    if fact_name == "txn.hour":
        if etype not in MONEY_OUT_TYPES:
            return None
        return dt_dhaka.hour

    if fact_name == "txn.geo_is_home":
        if etype not in MONEY_OUT_TYPES:
            return None
        geo = event.get("geo")
        home = _get_nested(event, "customer.home_geo")
        if geo is None or home is None:
            return None
        return geo == home

    if fact_name == "txn.amount_pct_of_monthly_avg":
        if etype not in MONEY_OUT_TYPES:
            return None
        amt = event.get("amount")
        avg_out = _get_nested(event, "customer.avg_monthly_out")
        if not _is_int(amt) or not _is_int(avg_out):
            return None
        return (amt * 100) // max(1, avg_out)

    if fact_name == "counterparty.is_new":
        if etype != "TRANSFER":
            return None
        return _get_nested(event, "counterparty.first_seen") is None

    if fact_name == "counterparty.first_seen_days":
        if etype != "TRANSFER":
            return None
        fs = _get_nested(event, "counterparty.first_seen")
        if fs is None:
            return None
        fs_date = _parse_date(fs)
        if fs_date is None:
            return None
        return (dt_dhaka.date() - fs_date).days

    if fact_name == "counterparty.confirmed_fraud":
        if etype != "TRANSFER":
            return None
        cp_acct = _get_nested(event, "counterparty.account_id")
        if cp_acct is None:
            return None
        return cp_acct in session.confirmed_fraud_payees

    if fact_name == "counterparty.mins_since_beneficiary_add":
        if etype != "TRANSFER":
            return None
        cust_id = _get_nested(event, "customer.id")
        cp_acct = _get_nested(event, "counterparty.account_id")
        if cust_id is None or cp_acct is None:
            return None
        for entry in reversed(session.history):
            if (
                entry.event["type"] == "BENEFICIARY_ADD"
                and _get_nested(entry.event, "customer.id") == cust_id
                and _get_nested(entry.event, "beneficiary.account_id") == cp_acct
            ):
                return (ts_sec - entry.ts_sec) // 60
        return None

    return None


def _build_event_fact_lookup(
    event: dict[str, Any],
    graded_facts: dict[str, Any],
) -> dict[str, Any]:
    """Combine graded facts with known Keyword Table event.* paths for evaluation."""
    lookup = dict(graded_facts)

    def _flatten(prefix: str, obj: dict[str, Any]) -> None:
        for k, v in obj.items():
            full = f"{prefix}.{k}"
            if isinstance(v, dict):
                _flatten(full, v)
            elif not isinstance(v, list) and full in EVENT_FIELD_KEYWORDS:
                lookup[full] = v

    _flatten("event", event)
    return lookup


# ---------------------------------------------------------------------------
# Session Manager
# ---------------------------------------------------------------------------

class SessionManager:
    """Manages isolated per-session state, ordering, deduplication, and decisions."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._global_lock = asyncio.Lock()

    async def handle_event(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if not isinstance(payload, dict):
            raise RequestValidationError(400, "MALFORMED_JSON")

        ts_dt = validate_event_envelope_and_fields(payload)
        session_id = payload["session_id"]
        seq = payload["seq"]
        etype = payload["type"]

        # Retrieve or create session (SESSION_START creates; others require existing)
        async with self._global_lock:
            session = self._sessions.get(session_id)
            if session is None:
                if etype != "SESSION_START":
                    raise RequestValidationError(400, "UNKNOWN_SESSION")
                session = SessionState(session_id=session_id)
                self._sessions[session_id] = session

        # Account existence validation (only for money events on existing sessions)
        # Note: for SESSION_START, accounts are initialized when seq=1 executes.
        if etype in MONEY_TYPES:
            # Accounts never change mid-night once SESSION_START completes,
            # or if SESSION_START failed compilation (422) accounts still exist.
            if payload["account_id"] not in session.accounts:
                raise RequestValidationError(400, "UNKNOWN_ACCOUNT")
            if (
                etype == "TRANSFER"
                and payload["rail"] == "INTERNAL"
                and payload["counterparty"]["account_id"] not in session.accounts
            ):
                raise RequestValidationError(400, "UNKNOWN_ACCOUNT")

        payload_copy = copy.deepcopy(payload)
        wait_event: asyncio.Event | None = None

        async with session.lock:
            # 1. Duplicate / payload mismatch on already-processed seq
            if seq in session.processed:
                stored = session.processed[seq]
                if _json_equal(stored.payload, payload_copy):
                    return stored.status_code, copy.deepcopy(stored.body)
                raise RequestValidationError(409, "PAYLOAD_MISMATCH")

            # 2. Stale seq (gap already skipped)
            if seq < session.next_seq:
                raise RequestValidationError(409, "STALE_SEQ")

            # 3. Duplicate while buffered/inflight
            if seq in session.inflight_payloads:
                if _json_equal(session.inflight_payloads[seq], payload_copy):
                    wait_event = session.inflight_events[seq]
                else:
                    raise RequestValidationError(409, "PAYLOAD_MISMATCH")
            else:
                wait_event = asyncio.Event()
                session.inflight_payloads[seq] = payload_copy
                session.inflight_events[seq] = wait_event
                session.inflight_ts[seq] = ts_dt

                if seq == session.next_seq:
                    self._cancel_gap_timer(session)
                    self._drain_ready_locked(session)
                    self._ensure_gap_timer_locked(session)
                else:
                    self._ensure_gap_timer_locked(session)

        # Wait outside lock if event was buffered out of order (or duplicate of buffered)
        if not wait_event.is_set():
            await wait_event.wait()

        stored = session.processed[seq]
        return stored.status_code, copy.deepcopy(stored.body)

    def _cancel_gap_timer(self, session: SessionState) -> None:
        if session.gap_timer_task is not None and not session.gap_timer_task.done():
            session.gap_timer_task.cancel()
        session.gap_timer_task = None
        session.gap_timer_seq = None

    def _ensure_gap_timer_locked(self, session: SessionState) -> None:
        if not session.inflight_payloads:
            self._cancel_gap_timer(session)
            return
        # There is a gap at session.next_seq if inflight is non-empty and next_seq not in inflight
        if session.next_seq in session.inflight_payloads:
            return
        if session.gap_timer_seq == session.next_seq and session.gap_timer_task is not None and not session.gap_timer_task.done():
            return
        self._cancel_gap_timer(session)
        expected_seq = session.next_seq
        session.gap_timer_seq = expected_seq
        delay_s = session.gap_timeout_ms / 1000.0
        session.gap_timer_task = asyncio.create_task(
            self._on_gap_timeout(session, expected_seq, delay_s)
        )

    async def _on_gap_timeout(
        self, session: SessionState, expected_seq: int, delay_s: float
    ) -> None:
        try:
            await asyncio.sleep(delay_s)
        except asyncio.CancelledError:
            return

        async with session.lock:
            if session.next_seq != expected_seq or not session.inflight_payloads:
                return
            # Give up on missing seqs up to min buffered seq
            session.next_seq = min(session.inflight_payloads.keys())
            session.gap_timer_task = None
            session.gap_timer_seq = None
            self._drain_ready_locked(session)
            self._ensure_gap_timer_locked(session)

    def _drain_ready_locked(self, session: SessionState) -> None:
        while session.next_seq in session.inflight_payloads:
            cur_seq = session.next_seq
            payload = session.inflight_payloads.pop(cur_seq)
            ts_dt = session.inflight_ts.pop(cur_seq)
            ev = session.inflight_events.pop(cur_seq)

            status_code, body = self._execute_event_locked(session, cur_seq, payload, ts_dt)
            session.processed[cur_seq] = StoredResult(
                payload=payload, status_code=status_code, body=body
            )
            session.next_seq += 1
            ev.set()

    def _execute_event_locked(
        self,
        session: SessionState,
        seq: int,
        event: dict[str, Any],
        ts_dt: datetime,
    ) -> tuple[int, dict[str, Any]]:
        etype = event["type"]
        dt_dhaka = ts_dt.astimezone(DHAKA_TZ)
        ts_sec = int(dt_dhaka.timestamp())

        if etype == "SESSION_START":
            cfg = event["config"]
            session.gap_timeout_ms = cfg["gap_timeout_ms"]
            session.hold_capacity_per_hour = cfg["hold_capacity_per_hour"]
            for acc in cfg["accounts"]:
                aid = acc["account_id"]
                session.accounts[aid] = AccountState(
                    account_id=aid,
                    customer_id=acc["customer_id"],
                    balance=acc["balance"],
                    available_balance=acc["balance"],
                    frozen=False,
                )
            rules_obj = cfg["rules"]
            try:
                session.ruleset = compile_ruleset(rules_obj)
            except RuleCompilationError:
                # Rule Language §1.8: night exists with config & accounts, no rules, default applies
                session.ruleset = CompiledRuleset(
                    version=rules_obj["version"],
                    default_decision=rules_obj["default"]["decision"],
                    default_reason=rules_obj["default"]["reason"],
                    rules=[],
                    enabled_facts=set(),
                )
                return 422, {"error": "COMPILATION_FAILED"}

            self._record_history(session, seq, ts_sec, dt_dhaka, event, "ACK")
            return 200, {
                "decision": "ACK",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
            }

        if etype == "RULES_UPDATE":
            rules_obj = event["rules"]
            try:
                session.ruleset = compile_ruleset(rules_obj)
            except RuleCompilationError:
                return 422, {"error": "COMPILATION_FAILED"}

            self._record_history(session, seq, ts_sec, dt_dhaka, event, "ACK")
            return 200, {
                "decision": "ACK",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
            }

        if etype == "SESSION_END":
            self._record_history(session, seq, ts_sec, dt_dhaka, event, "ACK")
            return 200, {
                "decision": "ACK",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
            }

        if etype == "ANALYST_VERDICT":
            ref_seq = event["ref_seq"]
            verdict = event["verdict"]

            hold = session.holds_by_seq.get(ref_seq)
            if hold is not None and hold.resolved is None:
                acct = session.accounts[hold.account_id]
                if verdict == "FRAUD":
                    acct.available_balance += hold.amount
                    hold.resolved = "FRAUD"
                else:
                    acct.balance -= hold.amount
                    if hold.is_internal and hold.dest_account_id is not None:
                        dest = session.accounts[hold.dest_account_id]
                        dest.available_balance += hold.amount
                        dest.balance += hold.amount
                    hold.resolved = "LEGIT"

            # Confirmed fraudster payee applies to ANY processed TRANSFER regardless of decision
            if verdict == "FRAUD":
                ref_hist = session.history_by_seq.get(ref_seq)
                if ref_hist is not None and ref_hist.event["type"] == "TRANSFER":
                    cp_id = _get_nested(ref_hist.event, "counterparty.account_id")
                    if cp_id is not None:
                        session.confirmed_fraud_payees.add(cp_id)

            self._record_history(session, seq, ts_sec, dt_dhaka, event, "ACK")
            return 200, {
                "decision": "ACK",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
            }

        # Non-money informational events: LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET, BENEFICIARY_ADD
        if etype not in MONEY_TYPES:
            self._record_history(session, seq, ts_sec, dt_dhaka, event, "ACK")
            return 200, {
                "decision": "ACK",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
            }

        # -------------------------------------------------------------------
        # Money Event Decision Pipeline (Problem Statement §10.2)
        # -------------------------------------------------------------------
        account_id = event["account_id"]
        amount = event["amount"]
        acct = session.accounts[account_id]

        # Step 1: Money coming in
        if etype in MONEY_IN_TYPES:
            acct.available_balance += amount
            acct.balance += amount
            self._record_history(session, seq, ts_sec, dt_dhaka, event, "APPROVE")
            return 200, {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acct.available_balance,
                "facts": {},
                "explanation": f"APPROVE {etype} of {amount} credited to {account_id}.",
            }

        # Step 2: Frozen account
        if acct.frozen:
            self._record_history(session, seq, ts_sec, dt_dhaka, event, "DECLINE")
            return 200, {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acct.available_balance,
                "facts": {},
                "explanation": f"DECLINE because account {account_id} is frozen (ACCOUNT_FROZEN).",
            }

        # Step 3: Funds check
        if acct.available_balance < amount:
            self._record_history(session, seq, ts_sec, dt_dhaka, event, "DECLINE")
            return 200, {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acct.available_balance,
                "facts": {},
                "explanation": (
                    f"DECLINE because available balance {acct.available_balance} "
                    f"is lower than amount {amount} (INSUFFICIENT_FUNDS)."
                ),
            }

        # Step 4: Rule engine
        ruleset = session.ruleset
        graded_facts: dict[str, Any] = {}
        for fact_kw in ruleset.enabled_facts:
            if fact_kw.startswith("f."):
                graded_facts[fact_kw] = _compute_single_feature(
                    fact_kw, event, ts_sec, session.history
                )
            else:
                graded_facts[fact_kw] = _compute_builtin_fact(
                    fact_kw, event, dt_dhaka, ts_sec, session
                )

        fact_lookup = _build_event_fact_lookup(event, graded_facts)

        matched_rules: list[str] = []
        matched_objs = []
        for rule in ruleset.rules:
            if not rule.enabled:
                continue
            if eval_condition(rule.when, fact_lookup):
                matched_rules.append(rule.id)
                matched_objs.append(rule)
                if rule.stop:
                    break

        if not matched_objs:
            decision = ruleset.default_decision
            reason_codes = [ruleset.default_reason]
        else:
            decisions_matched = {r.decision for r in matched_objs}
            if "DECLINE" in decisions_matched:
                decision = "DECLINE"
            elif "HOLD" in decisions_matched:
                decision = "HOLD"
            else:
                decision = "APPROVE"

            reasons_ordered: list[str] = []
            for r in matched_objs:
                if r.reason != "NONE" and r.reason not in reasons_ordered:
                    reasons_ordered.append(r.reason)
            reason_codes = reasons_ordered if reasons_ordered else ["NONE"]

        # Step 5: Hold capacity
        if decision == "HOLD":
            hour_key = (dt_dhaka.year, dt_dhaka.month, dt_dhaka.day, dt_dhaka.hour)
            used = session.holds_used_in_hour.get(hour_key, 0)
            if used >= session.hold_capacity_per_hour:
                decision = "APPROVE"
                reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            else:
                session.holds_used_in_hour[hour_key] = used + 1

        # Step 6: Freeze
        actions: list[dict[str, str]] = []
        if decision == "DECLINE" and any(
            r.decision == "DECLINE" and r.freeze for r in matched_objs
        ):
            actions = [{"type": "FREEZE", "account_id": account_id}]
            acct.frozen = True

        # Step 7: Apply money effect and store
        if decision == "APPROVE":
            acct.available_balance -= amount
            acct.balance -= amount
            if etype == "TRANSFER" and event.get("rail") == "INTERNAL":
                dest_id = event["counterparty"]["account_id"]
                dest_acct = session.accounts[dest_id]
                dest_acct.available_balance += amount
                dest_acct.balance += amount
        elif decision == "HOLD":
            acct.available_balance -= amount
            is_internal = etype == "TRANSFER" and event.get("rail") == "INTERNAL"
            dest_id = event["counterparty"]["account_id"] if is_internal else None
            session.holds_by_seq[seq] = OpenHold(
                seq=seq,
                account_id=account_id,
                amount=amount,
                is_internal=is_internal,
                dest_account_id=dest_id,
            )

        balance_after = acct.available_balance
        self._record_history(session, seq, ts_sec, dt_dhaka, event, decision)

        facts_str = ", ".join(
            f"{k}={'null' if v is None else str(v).lower() if isinstance(v, bool) else v}"
            for k, v in graded_facts.items()
        )
        rules_str = ", ".join(matched_rules) if matched_rules else "default"
        reasons_str = ", ".join(reason_codes)
        explanation = f"{decision} by {rules_str} ({reasons_str}); facts: {facts_str}."

        return 200, {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": actions,
            "balance_after": balance_after,
            "facts": graded_facts,
            "explanation": explanation,
        }

    def _record_history(
        self,
        session: SessionState,
        seq: int,
        ts_sec: int,
        dt_dhaka: datetime,
        event: dict[str, Any],
        decision: str,
    ) -> None:
        entry = HistoryEntry(
            seq=seq,
            ts_sec=ts_sec,
            dt_dhaka=dt_dhaka,
            event=event,
            decision=decision,
        )
        session.history.append(entry)
        session.history_by_seq[seq] = entry
