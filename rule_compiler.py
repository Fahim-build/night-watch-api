"""Plain-English fraud rule compiler and evaluator for Night Watch."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any


class RuleCompilationError(Exception):
    """Raised when an English rule or ruleset cannot be compiled."""


# ---------------------------------------------------------------------------
# Keyword Table Definitions (Night_Watch_Rule_Language.pdf §2)
# ---------------------------------------------------------------------------

EVENT_TYPES: set[str] = {
    "LOGIN",
    "DEVICE_CHANGE",
    "SIM_SWAP",
    "PASSWORD_RESET",
    "BENEFICIARY_ADD",
    "TRANSFER",
    "MFS_CASHOUT",
    "CARD_TXN",
    "BILL_PAY",
    "SALARY_CREDIT",
    "REMITTANCE_IN",
    "ANALYST_VERDICT",
}

EVENT_TYPE_PHRASES: list[tuple[str, str]] = [
    ("incoming remittance", "REMITTANCE_IN"),
    ("remittance in", "REMITTANCE_IN"),
    ("remittance", "REMITTANCE_IN"),
    ("salary credit", "SALARY_CREDIT"),
    ("beneficiary add", "BENEFICIARY_ADD"),
    ("device change", "DEVICE_CHANGE"),
    ("password reset", "PASSWORD_RESET"),
    ("analyst verdict", "ANALYST_VERDICT"),
    ("mfs cash-out", "MFS_CASHOUT"),
    ("mfs cashout", "MFS_CASHOUT"),
    ("mfs cash out", "MFS_CASHOUT"),
    ("card payment", "CARD_TXN"),
    ("card transaction", "CARD_TXN"),
    ("bill payment", "BILL_PAY"),
    ("sim swap", "SIM_SWAP"),
    ("transfer", "TRANSFER"),
    ("login", "LOGIN"),
]

EVENT_FIELD_KEYWORDS: set[str] = {
    "event.type",
    "event.amount",
    "event.account_id",
    "event.customer.id",
    "event.customer.segment",
    "event.customer.age_band",
    "event.customer.account_age_days",
    "event.customer.last_active_days",
    "event.customer.avg_monthly_out",
    "event.customer.home_geo",
    "event.geo",
    "event.device_id",
    "event.rail",
    "event.memo",
    "event.counterparty.account_id",
    "event.counterparty.bank",
    "event.counterparty.name",
    "event.counterparty.first_seen",
    "event.agent_id",
    "event.card_id",
    "event.merchant.id",
    "event.merchant.category",
    "event.merchant.country",
    "event.entry_mode",
    "event.biller_category",
    "event.source",
    "event.source_country",
    "event.success",
    "event.old_device_id",
    "event.new_device_id",
    "event.method",
    "event.beneficiary.account_id",
    "event.beneficiary.bank",
    "event.beneficiary.name",
    "event.ref_seq",
    "event.verdict",
}

BUILTIN_FACT_KEYWORDS: set[str] = {
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
}

FEATURE_KEYWORDS: set[str] = {
    "f.agents_90m",
    "f.bills_20m",
    "f.card_30m",
    "f.card_cnt_5m",
    "f.card_count_10m",
    "f.card_max_120m",
    "f.card_max_30m",
    "f.card_txn_15m",
    "f.cash_count_60m",
    "f.cash_max_45m",
    "f.cashouts_10m",
    "f.cp_senders_30m",
    "f.cust_amt_60m",
    "f.dev_big_60m",
    "f.dev_fail_30m",
    "f.dev_people_60m",
    "f.devices_60m",
    "f.failed_25m",
    "f.failed_logins_20m",
    "f.failed_logins_30m",
    "f.failed_logins_45m",
    "f.failed_logins_60m",
    "f.last_memo",
    "f.last_out_memo",
    "f.last_reset_method",
    "f.mins_since_device_change",
    "f.mins_since_fail",
    "f.mins_since_login",
    "f.mins_since_out",
    "f.mins_since_reset",
    "f.mins_since_sim_swap",
    "f.new_device",
    "f.out_cnt_60m",
    "f.out_count_10m",
    "f.out_count_15m",
    "f.out_count_20m",
    "f.out_count_25m",
    "f.out_count_30m",
    "f.out_new_sum_90m",
    "f.out_sum_30m_inc",
    "f.out_sum_15m",
    "f.out_sum_30m",
    "f.out_sum_60m",
    "f.out_sum_90m",
    "f.payers_60m",
    "f.senders_15m",
    "f.senders_to_cp_60m",
    "f.small_card_10m",
    "f.tr_max_60m",
}

ALL_KNOWN_KEYWORDS: set[str] = (
    EVENT_FIELD_KEYWORDS | BUILTIN_FACT_KEYWORDS | FEATURE_KEYWORDS
)

GRADED_FACT_KEYWORDS: set[str] = BUILTIN_FACT_KEYWORDS | FEATURE_KEYWORDS

REASON_MAP: list[tuple[str, str]] = [
    ("account takeover", "ACCOUNT_TAKEOVER"),
    ("mule activity", "MULE_ACTIVITY"),
    ("social engineering scam", "SOCIAL_ENGINEERING_SCAM"),
    ("card testing", "CARD_TESTING"),
    ("dormant reactivation", "DORMANT_REACTIVATION"),
    ("no fraud reason", "NONE"),
]

SEGMENT_MAP: list[tuple[str, str]] = [
    ("expat family", "EXPAT_FAMILY"),
    ("expat_family", "EXPAT_FAMILY"),
    ("salaried", "SALARIED"),
    ("student", "STUDENT"),
    ("business", "BUSINESS"),
    ("elderly", "ELDERLY"),
    ("general", "GENERAL"),
]

RAIL_LIST: list[str] = ["NPSB", "BEFTN", "RTGS", "INTERNAL"]
ENTRY_MODE_LIST: list[str] = ["ONLINE", "POS"]
VERDICT_LIST: list[str] = ["FRAUD", "LEGIT"]
AGE_BAND_LIST: list[str] = ["18-25", "26-35", "36-45", "46-59", "60+"]


@dataclass
class CompiledRule:
    id: str
    priority: int
    enabled: bool
    when: dict[str, Any]
    decision: str
    reason: str
    freeze: bool
    stop: bool
    used_facts: set[str] = field(default_factory=set)


@dataclass
class CompiledRuleset:
    version: str
    default_decision: str
    default_reason: str
    rules: list[CompiledRule]
    enabled_facts: set[str]


# ---------------------------------------------------------------------------
# Condition Evaluation (Night_Watch_Rule_Language.pdf §1.3, §1.4)
# ---------------------------------------------------------------------------

def _is_number(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _same_json_type(a: Any, b: Any) -> bool:
    if isinstance(a, bool):
        return isinstance(b, bool)
    if _is_number(a):
        return _is_number(b)
    if isinstance(a, str):
        return isinstance(b, str)
    return False


def _strict_eq(a: Any, b: Any) -> bool:
    return _same_json_type(a, b) and a == b


def _normalize_text(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def eval_condition(cond: dict[str, Any], fact_lookup: dict[str, Any]) -> bool:
    """Evaluate a compiled condition AST against computed facts."""
    if "all" in cond:
        return all(eval_condition(c, fact_lookup) for c in cond["all"])
    if "any" in cond:
        return any(eval_condition(c, fact_lookup) for c in cond["any"])
    if "not" in cond:
        return not eval_condition(cond["not"], fact_lookup)

    fact_name = cond["fact"]
    op = cond["op"]
    target = cond.get("value")

    fact_val = fact_lookup.get(fact_name, None)

    if op == "is_missing":
        return fact_val is None

    # Every operator except is_missing is false when fact is missing/null
    if fact_val is None:
        return False

    if op == "eq":
        return _strict_eq(fact_val, target)
    if op == "neq":
        return _same_json_type(fact_val, target) and fact_val != target
    if op in ("gt", "gte", "lt", "lte"):
        if not (_is_number(fact_val) and _is_number(target)):
            return False
        if op == "gt":
            return fact_val > target
        if op == "gte":
            return fact_val >= target
        if op == "lt":
            return fact_val < target
        return fact_val <= target
    if op == "in":
        if not isinstance(target, list):
            return False
        return any(_strict_eq(fact_val, elem) for elem in target)
    if op == "not_in":
        if not isinstance(target, list):
            return False
        return not any(_strict_eq(fact_val, elem) for elem in target)
    if op == "contains_any":
        if not isinstance(fact_val, str) or not isinstance(target, list):
            return False
        norm_fact = _normalize_text(fact_val)
        return any(
            _normalize_text(elem) in norm_fact
            for elem in target
            if isinstance(elem, str)
        )
    return False


def extract_used_facts(cond: dict[str, Any]) -> set[str]:
    """Return all graded facts (built-in facts and features) referenced by cond."""
    out: set[str] = set()
    if "all" in cond:
        for child in cond["all"]:
            out |= extract_used_facts(child)
    elif "any" in cond:
        for child in cond["any"]:
            out |= extract_used_facts(child)
    elif "not" in cond:
        out |= extract_used_facts(cond["not"])
    else:
        fact = cond.get("fact", "")
        if fact in GRADED_FACT_KEYWORDS:
            out.add(fact)
    return out


# ---------------------------------------------------------------------------
# String Masking Helpers
# ---------------------------------------------------------------------------

def _mask_quotes_and_parens(text: str) -> tuple[str, list[str], list[str]]:
    """Replace double-quoted strings and parentheticals with placeholders."""
    quotes: list[str] = []
    parens: list[str] = []

    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            j = i + 1
            buf: list[str] = []
            while j < n:
                if text[j] == '\\' and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                elif text[j] == '"':
                    break
                else:
                    buf.append(text[j])
                    j += 1
            if j >= n:
                raise RuleCompilationError("Unterminated double-quoted string")
            idx = len(quotes)
            quotes.append("".join(buf))
            out.append(f" __Q{idx}__ ")
            i = j + 1
        elif ch == '(':
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if text[j] == '"':
                    j += 1
                    while j < n and text[j] != '"':
                        if text[j] == '\\' and j + 1 < n:
                            j += 2
                        else:
                            j += 1
                elif text[j] == '(':
                    depth += 1
                elif text[j] == ')':
                    depth -= 1
                j += 1
            idx = len(parens)
            parens.append(text[i + 1 : j - 1])
            out.append(f" __P{idx}__ ")
            i = j
        elif ch in ("\u2018", "\u2019"):
            out.append("'")
            i += 1
        else:
            out.append(ch)
            i += 1
    masked = re.sub(r"\s+", " ", "".join(out)).strip()
    return masked, quotes, parens


def _unmask_all(s: str, quotes: list[str], parens: list[str], keep_quotes: bool = True) -> str:
    def _rep_p(m: re.Match[str]) -> str:
        return f"({parens[int(m.group(1))]})"

    def _rep_q(m: re.Match[str]) -> str:
        val = quotes[int(m.group(1))]
        return f'"{val}"' if keep_quotes else val

    s = re.sub(r"__P(\d+)__", _rep_p, s)
    s = re.sub(r"__Q(\d+)__", _rep_q, s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# Outcome & Condition Splitting
# ---------------------------------------------------------------------------

def _parse_outcome_text(outcome_text: str) -> tuple[str, str, bool, bool | None]:
    """Parse decision, reason, freeze, and optional stop from outcome text."""
    low = outcome_text.lower()

    decision: str | None = None
    if re.search(r"\bdecline\b", low):
        decision = "DECLINE"
    elif re.search(r"\bhold\b", low):
        decision = "HOLD"
    elif re.search(r"\bapprove\b", low):
        decision = "APPROVE"
    if decision is None:
        raise RuleCompilationError(f"Could not find decision in outcome: {outcome_text!r}")

    reason: str | None = None
    for phrase, code in REASON_MAP:
        if phrase in low:
            reason = code
            break
    if reason is None:
        raise RuleCompilationError(f"Could not find reason in outcome: {outcome_text!r}")

    freeze = decision == "DECLINE" and bool(re.search(r"\bfreeze\b", low))

    stop: bool | None = None
    if re.search(
        r"\b(?:don't|do not)\s+check\s+(?:any\s+)?further\s+rules\b|\bstop\s+checking\b",
        low,
    ):
        stop = True
    elif re.search(
        r"\bkeep\s+checking\s+(?:the\s+rest|further\s+rules)\b|\bcontinue\s+checking\b",
        low,
    ):
        stop = False

    return decision, reason, freeze, stop


def _extract_stop_clause(text: str) -> tuple[str, bool | None]:
    """Strip trailing or standalone stop sentence from text and return (rest, stop)."""
    stop_patterns = [
        r"(?:[.,]\s*|\s+)(?:once\s+(?:that|it)\s+matches|when\s+(?:that|it)\s+matches|if\s+(?:that|it)\s+matches|then)?[,]?\s*(?:and\s+)?(?:don't|do\s+not)\s+check\s+(?:any\s+)?further\s+rules\.?\s*$",
        r"(?:[.,]\s*|\s+)(?:once\s+(?:that|it)\s+matches|when\s+(?:that|it)\s+matches|if\s+(?:that|it)\s+matches|then)?[,]?\s*(?:and\s+)?keep\s+checking\s+(?:the\s+rest|further\s+rules)\.?\s*$",
    ]
    for idx, pat in enumerate(stop_patterns):
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            rest = text[: m.start()].strip().rstrip(".,").strip()
            return rest, (idx == 0)
    return text, None


def _split_condition_and_outcome(masked_text: str) -> tuple[str, str, str, bool, bool]:
    """Split a masked rule text into (cond_str, decision, reason, freeze, stop)."""
    s = masked_text.strip()
    s, trailing_stop = _extract_stop_clause(s)

    # Case 1: Outcome-first ("Decline it as ... when ..." or "Hold it ... if ...")
    m_out_first = re.match(
        r"^(approve|hold|decline)\b(.*?)\b(?:when|if)\b\s+(.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m_out_first:
        outcome_part = f"{m_out_first.group(1)} {m_out_first.group(2)}".strip()
        cond_part = m_out_first.group(3).strip().rstrip(".").strip()
        decision, reason, freeze, stop_in_out = _parse_outcome_text(outcome_part)
        stop = trailing_stop if trailing_stop is not None else stop_in_out
        if stop is None:
            raise RuleCompilationError(f"Missing stop flag in rule: {masked_text!r}")
        return cond_part, decision, reason, freeze, stop

    # Case 2: Condition-first ("If <cond>, then <outcome>" or "When <cond>, <outcome>")
    m_cond_first = re.match(
        r"^(?:if|when)\s+(.+?)(?:,\s*then\s+|,\s+|\s+then\s+)((?:approve|hold|decline)\b.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m_cond_first:
        cond_part = m_cond_first.group(1).strip()
        outcome_part = m_cond_first.group(2).strip().rstrip(".").strip()
        decision, reason, freeze, stop_in_out = _parse_outcome_text(outcome_part)
        stop = trailing_stop if trailing_stop is not None else stop_in_out
        if stop is None:
            raise RuleCompilationError(f"Missing stop flag in rule: {masked_text!r}")
        return cond_part, decision, reason, freeze, stop

    # Case 3: Sentence-separated ("<Outcome>. <Cond>." or "<Cond>. <Outcome>.")
    sentences = [p.strip() for p in re.split(r"\.\s+", s.rstrip(".")) if p.strip()]
    if len(sentences) >= 2:
        first_low = sentences[0].lower()
        last_low = sentences[-1].lower()
        if re.match(r"^(?:approve|hold|decline)\b", last_low):
            outcome_part = sentences[-1]
            cond_part = ". ".join(sentences[:-1])
            cond_part = re.sub(r"^(?:if|when)\s+", "", cond_part, flags=re.IGNORECASE).strip()
            decision, reason, freeze, stop_in_out = _parse_outcome_text(outcome_part)
            stop = trailing_stop if trailing_stop is not None else stop_in_out
            if stop is None:
                raise RuleCompilationError(f"Missing stop flag in rule: {masked_text!r}")
            return cond_part, decision, reason, freeze, stop
        if re.match(r"^(?:approve|hold|decline)\b", first_low):
            outcome_part = sentences[0]
            cond_part = ". ".join(sentences[1:])
            cond_part = re.sub(r"^(?:if|when)\s+", "", cond_part, flags=re.IGNORECASE).strip()
            decision, reason, freeze, stop_in_out = _parse_outcome_text(outcome_part)
            stop = trailing_stop if trailing_stop is not None else stop_in_out
            if stop is None:
                raise RuleCompilationError(f"Missing stop flag in rule: {masked_text!r}")
            return cond_part, decision, reason, freeze, stop

    raise RuleCompilationError(f"Could not split condition and outcome: {masked_text!r}")


# ---------------------------------------------------------------------------
# Boolean Structure Parser
# ---------------------------------------------------------------------------

_PROTECTED_PHRASES: list[tuple[str, str]] = [
    (r"\bis\s+missing\s+or\s+null\b", "__OP_IS_MISSING_OR_NULL__"),
    (r"\bmissing\s+or\s+null\b", "__MISSING_OR_NULL__"),
    (r"(?:\bis\s+)?one\s+of\s+an\s+empty\s+list\s+of\s+values,\s*which\s+is\s+never\s+true\b", "__OP_IN_EMPTY__"),
    (r"(?:\bis\s+)?none\s+of\s+an\s+empty\s+list\s+of\s+values,\s*which\s+is\s+always\s+true\b", "__OP_NOT_IN_EMPTY__"),
    (r"\ball\s+of\s+an\s+empty\s+list\s+of\s+conditions\s+are\s+met,\s*which\s+is\s+always\s+true\b", "__EMPTY_ALL_COND__"),
    (r"\bany\s+of\s+an\s+empty\s+list\s+of\s+conditions\s+is\s+met,\s*which\s+is\s+never\s+true\b", "__EMPTY_ANY_COND__"),
    (r"\bcontains\s+any\s+of\s+these,\s*ignoring\s+case\s*:", "__OP_CONTAINS_ANY_IGN__"),
    (r"\bcontains\s+any\s+of\s+these\s*:", "__OP_CONTAINS_ANY_THESE__"),
    (r"\bcontains\s+any\s+of\b", "__OP_CONTAINS_ANY__"),
    (r"\bis\s+none\s+of\s+these\s*:", "__OP_IS_NONE_OF_THESE__"),
    (r"\bis\s+none\s+of\b", "__OP_IS_NONE_OF__"),
    (r"\bis\s+not\s+one\s+of\s+these\s*:", "__OP_IS_NOT_ONE_OF_THESE__"),
    (r"\bis\s+not\s+one\s+of\b", "__OP_IS_NOT_ONE_OF__"),
    (r"\bis\s+one\s+of\s+these\s*:", "__OP_IS_ONE_OF_THESE__"),
    (r"\bis\s+one\s+of\b", "__OP_IS_ONE_OF__"),
    (r"\baged 60 or more\b", "__AGED_60_PLUS__"),
    (r"\bor more\b", "__OR_MORE__"),
    (r"\bor less\b", "__OR_LESS__"),
    (r"\bor equal\b", "__OR_EQUAL__"),
    (r"\btransfers or logins\b", "__EVT_TR_OR_LG__"),
    (r"\btransfers or mfs cash-outs\b", "__EVT_TR_OR_MFS__"),
    (r"\btransfers or mfs cashouts\b", "__EVT_TR_OR_MFS__"),
    (r"\blogins or transfers\b", "__EVT_LG_OR_TR__"),
    (r"\btransfers, mfs cash-outs, card payments or bill payments\b", "__EVT_OUTGOING_4__"),
    (r"\btransfer, mfs cash-out, card payment or bill payment\b", "__EVT_OUTGOING_4_SG__"),
    (r"\bboth ends of the window included\b", "__BOTH_ENDS__"),
    (r"\bon top of both of those\b", "__ON_TOP_BOTH__"),
    (r"\bon top of that\b", "__ON_TOP_THAT__"),
]


def _protect_phrases(s: str) -> str:
    for pat, tok in _PROTECTED_PHRASES:
        s = re.sub(pat, tok, s, flags=re.IGNORECASE)
    return s


def _unprotect_phrases(s: str) -> str:
    rev = {
        "__OP_IS_MISSING_OR_NULL__": "is missing or null",
        "__MISSING_OR_NULL__": "missing or null",
        "__OP_IN_EMPTY__": "is one of these: empty list",
        "__OP_NOT_IN_EMPTY__": "is none of these: empty list",
        "__EMPTY_ALL_COND__": "all of an empty list of conditions are met, which is always true",
        "__EMPTY_ANY_COND__": "any of an empty list of conditions is met, which is never true",
        "__OP_CONTAINS_ANY_IGN__": "contains any of these, ignoring case:",
        "__OP_CONTAINS_ANY_THESE__": "contains any of these:",
        "__OP_CONTAINS_ANY__": "contains any of",
        "__OP_IS_NONE_OF_THESE__": "is none of these:",
        "__OP_IS_NONE_OF__": "is none of",
        "__OP_IS_NOT_ONE_OF_THESE__": "is not one of these:",
        "__OP_IS_NOT_ONE_OF__": "is not one of",
        "__OP_IS_ONE_OF_THESE__": "is one of these:",
        "__OP_IS_ONE_OF__": "is one of",
        "__AGED_60_PLUS__": "aged 60 or more",
        "__OR_MORE__": "or more",
        "__OR_LESS__": "or less",
        "__OR_EQUAL__": "or equal",
        "__EVT_TR_OR_LG__": "transfers or logins",
        "__EVT_TR_OR_MFS__": "transfers or MFS cash-outs",
        "__EVT_LG_OR_TR__": "logins or transfers",
        "__EVT_OUTGOING_4__": "transfers, MFS cash-outs, card payments or bill payments",
        "__EVT_OUTGOING_4_SG__": "transfer, MFS cash-out, card payment or bill payment",
        "__BOTH_ENDS__": "both ends of the window included",
        "__ON_TOP_BOTH__": " ",
        "__ON_TOP_THAT__": " ",
    }
    for tok, txt in rev.items():
        s = s.replace(tok, txt)
    return re.sub(r"\s+", " ", s).strip()


def _tokenize_boolean(s: str) -> list[str]:
    """Tokenize a protected condition string into boolean structural tokens and text chunks."""
    s = _protect_phrases(s)
    s = re.sub(r"\band\s+__ON_TOP_(?:BOTH|THAT)__\b", " and ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b__ON_TOP_(?:BOTH|THAT)__\b", " ", s, flags=re.IGNORECASE)

    pattern = re.compile(
        r"(\bit\s+is\s+not\s+the\s+case\s+that\b"
        r"|\ball\s+of\s+(?:these|the\s+following)(?:\s+are\s+true)?\s*:"
        r"|\bany\s+(?:one\s+)?of\s+(?:these|the\s+following)(?:\s+is\s+true)?\s*:"
        r"|\bat\s+least\s+one\s+of\s+(?:these|the\s+following)\s*:"
        r"|\b(?:two|three|four|five|six|seven|eight|nine|\d+)\s+(?:things|conditions)(?:\s+come\s+together|\s+are\s+true|\s+hold)?\s*:"
        r"|\bboth\b"
        r"|\beither\b"
        r"|,\s*and\b|\band\b"
        r"|,\s*or\b|\bor\b"
        r"|;\s*|\s*,\s*)",
        flags=re.IGNORECASE,
    )
    raw_parts = pattern.split(s)
    tokens: list[str] = []
    for part in raw_parts:
        if part is None:
            continue
        p = part.strip()
        if not p:
            continue
        tokens.append(p)
    return tokens


class _BoolParser:
    def __init__(self, cond_str: str, quotes: list[str], parens: list[str]):
        self.quotes = quotes
        self.parens = parens
        self.tokens = _tokenize_boolean(cond_str)
        self.pos = 0

    def _peek(self) -> str | None:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def _tok_kind(self, tok: str | None) -> str:
        if tok is None:
            return "EOF"
        low = tok.lower().strip()
        if re.fullmatch(r"it\s+is\s+not\s+the\s+case\s+that", low):
            return "NOT"
        if re.fullmatch(
            r"(?:all\s+of\s+(?:these|the\s+following)(?:\s+are\s+true)?\s*:|"
            r"(?:two|three|four|five|six|seven|eight|nine|\d+)\s+(?:things|conditions)(?:\s+come\s+together|\s+are\s+true|\s+hold)?\s*:)",
            low,
        ):
            return "ALL_LIST"
        if re.fullmatch(
            r"(?:any\s+(?:one\s+)?of\s+(?:these|the\s+following)(?:\s+is\s+true)?\s*:|"
            r"at\s+least\s+one\s+of\s+(?:these|the\s+following)\s*:|"
            r"one\s+of\s+(?:these|the\s+following)\s*:)",
            low,
        ):
            return "ANY_LIST"
        if low == "both":
            return "BOTH"
        if low == "either":
            return "EITHER"
        if re.fullmatch(r"(?:,\s*)?and", low):
            return "AND"
        if re.fullmatch(r"(?:,\s*)?or", low):
            return "OR"
        if low in (",", ";"):
            return "SEP"
        return "TEXT"

    def parse(self) -> dict[str, Any]:
        return self._parse_or()

    def _parse_or(self) -> dict[str, Any]:
        items = [self._parse_and()]
        while self._tok_kind(self._peek()) == "OR":
            self.pos += 1
            items.append(self._parse_and())
        if len(items) == 1:
            return items[0]
        return {"any": items}

    def _parse_and(self) -> dict[str, Any]:
        items = [self._parse_not()]
        while self._tok_kind(self._peek()) == "AND":
            self.pos += 1
            items.append(self._parse_not())
        if len(items) == 1:
            return items[0]
        return {"all": items}

    def _parse_not(self) -> dict[str, Any]:
        if self._tok_kind(self._peek()) == "NOT":
            self.pos += 1
            return {"not": self._parse_not()}
        return self._parse_primary()

    def _parse_primary(self) -> dict[str, Any]:
        kind = self._tok_kind(self._peek())
        if kind == "BOTH":
            self.pos += 1
            left = self._parse_not()
            while self._tok_kind(self._peek()) == "SEP":
                self.pos += 1
            if self._tok_kind(self._peek()) != "AND":
                raise RuleCompilationError("Expected 'and' after 'both ...'")
            self.pos += 1
            right = self._parse_not()
            return {"all": [left, right]}

        if kind == "EITHER":
            self.pos += 1
            left = self._parse_not()
            while self._tok_kind(self._peek()) == "SEP":
                self.pos += 1
            if self._tok_kind(self._peek()) != "OR":
                raise RuleCompilationError("Expected 'or' after 'either ...'")
            self.pos += 1
            right = self._parse_not()
            return {"any": [left, right]}

        if kind in ("ALL_LIST", "ANY_LIST"):
            is_all = kind == "ALL_LIST"
            self.pos += 1
            items = self._parse_list_items("AND" if is_all else "OR")
            return {"all": items} if is_all else {"any": items}

        return self._parse_leaf_tokens()

    def _parse_list_items(self, conj_kind: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = [self._parse_not()]
        while True:
            k = self._tok_kind(self._peek())
            if k == "SEP":
                self.pos += 1
                if self._tok_kind(self._peek()) == conj_kind:
                    self.pos += 1
                    items.append(self._parse_not())
                    break
                items.append(self._parse_not())
            elif k == conj_kind:
                self.pos += 1
                items.append(self._parse_not())
                break
            else:
                break
        return items

    def _parse_leaf_tokens(self) -> dict[str, Any]:
        buf: list[str] = []
        in_value_list = False
        while self._peek() is not None:
            tok = self._peek()
            assert tok is not None
            k = self._tok_kind(tok)
            if k == "TEXT":
                buf.append(tok)
                low_buf = " ".join(buf).lower()
                if any(
                    marker in low_buf
                    for marker in (
                        "__op_is_one_of",
                        "__op_is_none_of",
                        "__op_is_not_one_of",
                        "__op_contains_any",
                        "is one of",
                        "is none of",
                        "contains any of",
                        "not one of",
                    )
                ):
                    in_value_list = True
                self.pos += 1
            elif k == "SEP" and in_value_list:
                next_tok = self.tokens[self.pos + 1] if self.pos + 1 < len(self.tokens) else None
                if next_tok is not None and _looks_like_list_element(next_tok):
                    buf.append(tok)
                    self.pos += 1
                else:
                    break
            elif k == "SEP":
                next_tok = self.tokens[self.pos + 1] if self.pos + 1 < len(self.tokens) else None
                if next_tok and next_tok.lower().startswith("ignoring case"):
                    buf.append(tok)
                    self.pos += 1
                else:
                    break
            else:
                break

        if not buf:
            raise RuleCompilationError(f"Expected condition leaf near {self.tokens[self.pos:]!r}")

        raw_leaf = _unprotect_phrases(" ".join(buf))
        raw_leaf = _unmask_all(raw_leaf, self.quotes, self.parens, keep_quotes=True)
        return _compile_leaf(raw_leaf)


def _looks_like_list_element(tok: str) -> bool:
    t = tok.strip()
    if re.fullmatch(
        r"(?:__Q\d+__|true|false|null|-?\d+|the number -?\d+|the string __Q\d+__)",
        t,
        re.IGNORECASE,
    ):
        return True
    low = t.lower()
    if low in (
        "npsb",
        "beftn",
        "rtgs",
        "internal",
        "online",
        "pos",
        "point of sale",
        "fraud",
        "legit",
        "student",
        "salaried",
        "business",
        "elderly",
        "general",
        "expat family",
        "expat_family",
        "18-25",
        "26-35",
        "36-45",
        "46-59",
        "60+",
    ):
        return True
    if any(
        low == et
        or low in (f"a {et}", f"an {et}")
        for et, _ in EVENT_TYPE_PHRASES
    ):
        return True
    if any(seg_phrase in low for seg_phrase, _ in SEGMENT_MAP):
        return True
    return False


# ---------------------------------------------------------------------------
# Leaf Predicate Compiler
# ---------------------------------------------------------------------------

def _parse_typed_value(raw: str) -> Any:
    s = raw.strip().rstrip(".").strip()
    low = s.lower()

    m_num = re.fullmatch(r"(?:the\s+)?number\s+(-?\d+)", low)
    if m_num:
        return int(m_num.group(1))

    m_str = re.fullmatch(r'(?:the\s+)?string\s+"(.*)"', s, flags=re.DOTALL | re.IGNORECASE)
    if m_str:
        return m_str.group(1)

    if s.startswith('"') and s.endswith('"') and len(s) >= 2:
        return s[1:-1]

    if low == "true":
        return True
    if low == "false":
        return False
    if low == "null":
        return None

    m_int = re.fullmatch(r"(-?\d+)(?:\s+(?:taka|minutes?|days?|times?))?", low)
    if m_int:
        return int(m_int.group(1))

    for rail in RAIL_LIST:
        if low == rail.lower():
            return rail
    for mode in ENTRY_MODE_LIST:
        if low == mode.lower() or (mode == "POS" and low in ("point of sale", "pos")):
            return mode
    for verd in VERDICT_LIST:
        if low == verd.lower():
            return verd
    for seg_phrase, seg_code in SEGMENT_MAP:
        if seg_phrase in low:
            return seg_code
    for ab in AGE_BAND_LIST:
        if ab in low:
            return ab
    if re.search(r"aged\s+60\s+or\s+more|60\s+or\s+more|60\+", low):
        return "60+"
    for et_phrase, et_code in EVENT_TYPE_PHRASES:
        if et_phrase == low or re.fullmatch(rf"(?:a|an)?\s*{re.escape(et_phrase)}", low):
            return et_code
    if s in EVENT_TYPES:
        return s
    return s


def _parse_value_list(raw: str) -> list[Any]:
    s = raw.strip().rstrip(".").strip()
    if "empty list" in s.lower():
        return []
    items: list[str] = []
    cur: list[str] = []
    in_q = False
    for ch in s:
        if ch == '"':
            in_q = not in_q
            cur.append(ch)
        elif ch == ',' and not in_q:
            part = "".join(cur).strip()
            if part:
                items.append(part)
            cur = []
        else:
            cur.append(ch)
    last = "".join(cur).strip()
    if last:
        items.append(last)
    return [_parse_typed_value(it) for it in items]


_FEATURE_SPECS: list[tuple[str, str, frozenset[str], str, str, int | None, bool]] = [
    ("f.agents_90m", "distinct_agent", frozenset({"MFS_CASHOUT"}), "account", "none", 90, True),
    ("f.bills_20m", "count", frozenset({"BILL_PAY"}), "account", "none", 20, False),
    ("f.card_cnt_5m", "count", frozenset({"CARD_TXN"}), "card", "none", 5, False),
    ("f.card_count_10m", "count", frozenset({"CARD_TXN"}), "card", "none", 10, False),
    ("f.card_txn_15m", "count", frozenset({"CARD_TXN"}), "card", "none", 15, False),
    ("f.card_30m", "count", frozenset({"CARD_TXN"}), "card", "none", 30, False),
    ("f.card_max_120m", "max_amount", frozenset({"CARD_TXN"}), "card", "none", 120, True),
    ("f.card_max_30m", "max_amount", frozenset({"CARD_TXN"}), "card", "none", 30, False),
    ("f.small_card_10m", "count", frozenset({"CARD_TXN"}), "card", "amount_lte_100", 10, False),
    ("f.cash_count_60m", "count", frozenset({"MFS_CASHOUT"}), "customer", "none", 60, False),
    ("f.cash_max_45m", "max_amount", frozenset({"MFS_CASHOUT"}), "account", "none", 45, False),
    ("f.cashouts_10m", "count", frozenset({"MFS_CASHOUT"}), "account", "none", 10, False),
    ("f.cp_senders_30m", "distinct_account", frozenset({"TRANSFER"}), "payee", "none", 30, True),
    ("f.senders_15m", "distinct_account", frozenset({"TRANSFER"}), "payee", "none", 15, True),
    ("f.senders_to_cp_60m", "distinct_account", frozenset({"TRANSFER"}), "payee", "none", 60, True),
    ("f.payers_60m", "distinct_account", frozenset({"TRANSFER"}), "payee", "none", 60, False),
    ("f.cust_amt_60m", "sum_amount", frozenset({"TRANSFER", "LOGIN"}), "customer", "none", 60, False),
    ("f.dev_big_60m", "count", frozenset({"TRANSFER", "MFS_CASHOUT"}), "device", "amount_gte_10000", 60, False),
    ("f.dev_fail_30m", "count", frozenset({"LOGIN"}), "device", "success_false", 30, False),
    ("f.dev_people_60m", "distinct_customer", frozenset({"LOGIN", "TRANSFER"}), "device", "none", 60, False),
    ("f.devices_60m", "distinct_device", frozenset({"LOGIN"}), "customer", "none", 60, False),
    ("f.failed_25m", "count", frozenset({"LOGIN"}), "customer", "success_false", 25, False),
    ("f.failed_logins_20m", "count", frozenset({"LOGIN"}), "customer", "success_false", 20, False),
    ("f.failed_logins_30m", "count", frozenset({"LOGIN"}), "customer", "success_false", 30, False),
    ("f.failed_logins_45m", "count", frozenset({"LOGIN"}), "customer", "success_false", 45, False),
    ("f.failed_logins_60m", "count", frozenset({"LOGIN"}), "customer", "success_false", 60, False),
    ("f.out_count_10m", "count", frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}), "account", "none", 10, False),
    ("f.out_count_15m", "count", frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}), "account", "none", 15, False),
    ("f.out_count_20m", "count", frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}), "account", "none", 20, False),
    ("f.out_count_25m", "count", frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}), "account", "none", 25, False),
    ("f.out_count_30m", "count", frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}), "account", "none", 30, False),
    ("f.out_cnt_60m", "count", frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}), "account", "none", 60, False),
    ("f.out_new_sum_90m", "sum_amount", frozenset({"TRANSFER"}), "account", "first_seen_null", 90, False),
    ("f.out_sum_30m_inc", "sum_amount", frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}), "account", "none", 30, True),
    ("f.out_sum_15m", "sum_amount", frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}), "account", "none", 15, False),
    ("f.out_sum_30m", "sum_amount", frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}), "account", "none", 30, False),
    ("f.out_sum_60m", "sum_amount", frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}), "account", "none", 60, False),
    ("f.out_sum_90m", "sum_amount", frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}), "account", "none", 90, False),
    ("f.tr_max_60m", "max_amount", frozenset({"TRANSFER"}), "account", "none", 60, False),
]


def _resolve_feature_phrase(low: str) -> str | None:
    """Resolve a natural-English feature phrase to its Keyword Table name."""
    if re.search(r"\b(?:latest|most\s+recent)\b.*\bmemo\b", low):
        if "cash-out" in low or "cashout" in low or "cash out" in low or "outgoing" in low:
            return "f.last_out_memo"
        if "transfer" in low:
            return "f.last_memo"
    if re.search(r"\b(?:latest|most\s+recent)\b.*(?:reset\s+method|method\b.*password\s+reset)", low):
        return "f.last_reset_method"
    if re.search(r"\b(?:latest|most\s+recent)\b.*new\s+device\b", low):
        return "f.new_device"

    if re.search(r"\bminutes\b", low) and not re.search(r"\b\d+\s+minutes?\b", low) and re.search(
        r"\b(?:ago|since|passed|from\s+the\s+latest|to\s+this\s+event)\b", low
    ):
        if "beneficiary" in low:
            return "counterparty.mins_since_beneficiary_add"
        if "sim" in low:
            return "f.mins_since_sim_swap"
        if "device change" in low or "moved the account from an old device" in low:
            return "f.mins_since_device_change"
        if "password" in low or "reset" in low:
            return "f.mins_since_reset"
        if "fail" in low:
            return "f.mins_since_fail"
        if "login" in low or "logged in" in low:
            return "f.mins_since_login"
        if "outgoing" in low or ("transfer" in low and "bill payment" in low):
            return "f.mins_since_out"

    m_win = re.search(r"\b(\d+)\s+minutes?\b", low)
    if not m_win:
        return None
    window_m = int(m_win.group(1))

    metric = "count"
    if re.search(r"\b(?:different|distinct|unique)\b.*\b(?:agent|agents)\b", low):
        metric = "distinct_agent"
    elif re.search(r"\b(?:different|distinct|unique)\b.*\b(?:account|sender|payer|senders|payers)\b", low):
        metric = "distinct_account"
    elif re.search(r"\b(?:different|distinct|unique)\b.*\b(?:customer|customers|people|users)\b", low):
        metric = "distinct_customer"
    elif re.search(r"\b(?:different|distinct|unique)\b.*\b(?:device|devices)\b", low):
        metric = "distinct_device"
    elif re.search(r"\b(?:total|sum|combined)\b", low):
        metric = "sum_amount"
    elif re.search(r"\b(?:largest|max|maximum|highest|biggest)\b", low):
        metric = "max_amount"

    ev_types: set[str] = set()
    if "outgoing payment" in low or ("transfer" in low and "bill payment" in low and "card payment" in low):
        ev_types |= {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
    else:
        if "transfer" in low:
            ev_types.add("TRANSFER")
        if "cash-out" in low or "cashout" in low or "cash out" in low:
            ev_types.add("MFS_CASHOUT")
        if "card" in low:
            ev_types.add("CARD_TXN")
        if "bill" in low:
            ev_types.add("BILL_PAY")
        if "login" in low or "log in" in low or "logged in" in low:
            ev_types.add("LOGIN")

    if not ev_types:
        return "__unknown__"

    flt = "none"
    if "fail" in low or "success equals false" in low or "unsuccessful" in low:
        flt = "success_false"
    elif re.search(r"(?:at\s+least\s+10000|10000(?:\s+taka)?\s+or\s+more)", low):
        flt = "amount_gte_10000"
    elif re.search(r"(?:at\s+most\s+100|no\s+more\s+than\s+100|100(?:\s+taka)?\s+or\s+less|small\s+card)", low):
        flt = "amount_lte_100"
    elif "never paid" in low or "first_seen" in low or "new payee" in low or "first seen" in low:
        flt = "first_seen_null"

    key = ""
    if "same payee" in low or "this payee" in low or "same counterparty" in low or "to this payee" in low:
        key = "payee"
    elif "same card" in low or "this card" in low:
        key = "card"
    elif "same device" in low or "this device" in low:
        key = "device"
    elif "same account" in low or "this account" in low or "the account" in low:
        key = "account"
    elif "same customer" in low or "this customer" in low or "the customer" in low:
        key = "customer"

    inc_current = bool(
        re.search(
            r"\b(?:including\s+(?:this|the\s+current)|this\s+(?:one|event|transfer|cash-out|payment)\s+(?:also\s+counts|included)|current\s+event\s+also\s+counts|counting\s+this)\b",
            low,
        )
    )

    for fname, f_metric, f_evs, f_key, f_flt, f_win, f_inc in _FEATURE_SPECS:
        if (
            f_metric == metric
            and f_evs == frozenset(ev_types)
            and f_flt == flt
            and f_win == window_m
            and f_inc == inc_current
            and (key == "" or f_key == key)
        ):
            return fname

    return "__unknown__"


def _resolve_fact_phrase(phrase: str) -> str:
    """Map a natural-English fact phrase to its exact Keyword Table name."""
    low = phrase.lower().strip()

    if phrase.strip() in ALL_KNOWN_KEYWORDS:
        return phrase.strip()

    feat = _resolve_feature_phrase(low)
    if feat is not None:
        return feat

    if re.search(r"\b(?:available\s+balance|could\s+still\s+spend|account\s+balance|balance\s+just\s+before)\b", low):
        return "account.balance"
    if re.search(r"\b(?:hour\b.*\bdhaka|dhaka\b.*\bhour|txn\.hour)\b", low):
        return "txn.hour"
    if re.search(r"\b(?:geo\s+is\s+(?:exactly\s+)?(?:the\s+)?(?:customer'?s?\s+)?home|from\s+(?:the\s+)?(?:customer'?s?|their)\s+(?:home|usual)\s+(?:city|district|geo)|matches\s+(?:their\s+)?home)\b", low):
        return "txn.geo_is_home"
    if re.search(r"\b(?:percent(?:age)?\s+of\b.*\bmonthly|amount_pct_of_monthly_avg)\b", low):
        return "txn.amount_pct_of_monthly_avg"
    if re.search(r"\b(?:payee\s+is\s+new|never\s+paid\s+before|never\s+paid\b.*\bpayee|counterparty\s+is\s+new)\b", low):
        return "counterparty.is_new"
    if re.search(r"\b(?:days\s+ago\b.*\bfirst\s+paid|days\s+since\b.*\bfirst\s+paid|first\s+seen\s+days)\b", low):
        return "counterparty.first_seen_days"
    if re.search(r"\b(?:confirmed\s+fraudster|confirmed\s+(?:the\s+|this\s+)?payee\s+as\s+a\s+fraudster|confirmed\s+fraud)\b", low):
        return "counterparty.confirmed_fraud"

    if re.search(r"\b(?:event\s+type|type\s+of\s+event)\b", low):
        return "event.type"
    if re.search(r"\b(?:average\s+monthly\s+out|monthly\s+average\s+out)\b", low):
        return "event.customer.avg_monthly_out"
    if re.search(r"\bamount\b", low):
        return "event.amount"
    if re.search(r"\b(?:customer'?s?\s+segment|segment)\b", low):
        return "event.customer.segment"
    if re.search(r"\b(?:age\s+band)\b", low):
        return "event.customer.age_band"
    if re.search(r"\b(?:account\s+age|days\s+since\s+the\s+account\s+was\s+opened)\b", low):
        return "event.customer.account_age_days"
    if re.search(r"\b(?:last\s+active\s+days|days\s+since\s+(?:the\s+)?customer\s+was\s+last\s+active|last\s+active)\b", low):
        return "event.customer.last_active_days"
    if re.search(r"\b(?:home\s+(?:city|district|geo)|usual\s+(?:city|district))\b", low):
        return "event.customer.home_geo"
    if re.search(r"\b(?:customer'?s?\s+id|customer\s+identifier)\b", low):
        return "event.customer.id"
    if re.search(r"\b(?:beneficiary'?s?\s+account|saved\s+payee'?s?\s+account|account\s+saved\s+as\s+a\s+payee|account\s+of\s+the\s+beneficiary)\b", low):
        return "event.beneficiary.account_id"
    if re.search(r"\b(?:beneficiary'?s?\s+bank|saved\s+payee'?s?\s+bank|bank\s+of\s+the\s+beneficiary)\b", low):
        return "event.beneficiary.bank"
    if re.search(r"\b(?:beneficiary'?s?\s+name|saved\s+payee'?s?\s+name|name\s+of\s+the\s+beneficiary)\b", low):
        return "event.beneficiary.name"
    if re.search(r"\b(?:payee'?s?\s+account|counterparty'?s?\s+account|account\s+of\s+the\s+(?:payee|counterparty))\b", low):
        return "event.counterparty.account_id"
    if re.search(r"\b(?:payee'?s?\s+bank|counterparty'?s?\s+bank|bank\s+of\s+the\s+(?:payee|counterparty))\b", low):
        return "event.counterparty.bank"
    if re.search(r"\b(?:payee'?s?\s+name|counterparty'?s?\s+name|name\s+of\s+the\s+(?:payee|counterparty))\b", low):
        return "event.counterparty.name"
    if re.search(r"\b(?:date\b.*\bfirst\s+paid|first\s+seen)\b", low):
        return "event.counterparty.first_seen"
    if re.search(r"\b(?:merchant'?s?\s+category|what\s+the\s+merchant\s+sells|category\s+of\s+the\s+merchant)\b", low):
        return "event.merchant.category"
    if re.search(r"\b(?:merchant'?s?\s+country|country\s+of\s+the\s+merchant)\b", low):
        return "event.merchant.country"
    if re.search(r"\b(?:merchant'?s?\s+id|id\s+of\s+the\s+merchant|the\s+merchant)\b", low):
        return "event.merchant.id"
    if re.search(r"\b(?:entry\s+mode|how\s+the\s+card\s+was\s+used)\b", low):
        return "event.entry_mode"
    if re.search(r"\b(?:biller\s+category|kind\s+of\s+bill)\b", low):
        return "event.biller_category"
    if re.search(r"\b(?:source\s+country|where\s+the\s+remittance\s+came\s+from)\b", low):
        return "event.source_country"
    if re.search(r"\b(?:who\s+paid\s+the\s+salary|salary\s+source|the\s+source)\b", low):
        return "event.source"
    if re.search(r"\b(?:old\s+device|device\s+before\s+the\s+change)\b", low):
        return "event.old_device_id"
    if re.search(r"\b(?:new\s+device|device\s+after\s+the\s+change)\b", low):
        return "event.new_device_id"
    if re.search(r"\b(?:reset\s+method|how\s+the\s+password\s+was\s+reset|method)\b", low):
        return "event.method"
    if re.search(r"\b(?:agent\s+id|mfs\s+agent|agent\s+who\s+paid)\b", low):
        return "event.agent_id"
    if re.search(r"\b(?:card\s+id|the\s+card)\b", low):
        return "event.card_id"
    if re.search(r"\b(?:device\s+id|the\s+device|device\s+used)\b", low):
        return "event.device_id"
    if re.search(r"\b(?:transfer\s+rail|the\s+rail|\brail\b)\b", low):
        return "event.rail"
    if re.search(r"\b(?:the\s+memo|\bmemo\b)\b", low):
        return "event.memo"
    if re.search(r"\b(?:whether\s+the\s+login\s+(?:worked|succeeded|was\s+successful)|login\s+success)\b", low):
        return "event.success"
    if re.search(r"\b(?:ref_seq|seq\s+of\s+the\s+earlier\s+event)\b", low):
        return "event.ref_seq"
    if re.search(r"\bverdict\b", low):
        return "event.verdict"
    if re.search(r"\b(?:where\s+this\s+event\s+was\s+made|\bcity\b|\bdistrict\b|\bgeo\b)\b", low):
        return "event.geo"
    if re.search(r"\b(?:account\s+id|customer'?s?\s+own\s+account|the\s+account)\b", low):
        return "event.account_id"

    return "__unknown__"


def _op_from_boundary(prefix: str, suffix: str) -> str:
    if suffix == "or more" or prefix == "at least":
        return "gte"
    if suffix == "or less" or prefix in ("at most", "no more than"):
        return "lte"
    if prefix in ("more than", "greater than"):
        return "gt"
    if prefix in ("less than", "fewer than"):
        return "lt"
    raise RuleCompilationError(f"Unknown boundary operator: prefix={prefix!r}, suffix={suffix!r}")


_BOUNDARY_RE = re.compile(
    r"(?:"
    r"(at\s+least|at\s+most|no\s+more\s+than|more\s+than|greater\s+than|less\s+than|fewer\s+than)\s+(-?\d+)"
    r"|(-?\d+)(?:\s+(?:taka|minutes?|times?|outgoing\s+payments?|payments?|transfers?|card\s+payments?|mfs\s+cash-outs?|bill\s+payments?|days?|%))?\s+(or\s+more|or\s+less)"
    r")",
    flags=re.IGNORECASE,
)


def _compile_leaf(raw_leaf: str) -> dict[str, Any]:
    """Compile a single leaf predicate phrase into {fact, op, value}."""
    s = raw_leaf.strip().rstrip(".").strip()
    low = s.lower()

    if "empty list of conditions" in low:
        if "all" in low or "always true" in low:
            return {"all": []}
        return {"any": []}

    # 1. is_missing
    m = re.match(r"^(.+?)\s+is\s+(?:missing\s+or\s+null|null\s+or\s+missing|missing)$", s, re.IGNORECASE)
    if m:
        return {"fact": _resolve_fact_phrase(m.group(1)), "op": "is_missing", "value": None}

    # 2. contains_any
    m = re.match(
        r"^(.+?)\s+contains\s+any\s+of(?:\s+these)?(?:\s*,\s*ignoring\s+case)?\s*:?\s*(.+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        vals = _parse_value_list(m.group(2))
        return {"fact": _resolve_fact_phrase(m.group(1)), "op": "contains_any", "value": vals}

    # 3. in / not_in
    m = re.match(
        r"^(.+?)\s+(?:is\s+)?(?:none\s+of(?:\s+these)?|not\s+one\s+of(?:\s+these)?)\s*:?\s*(.+)$",
        s,
        re.IGNORECASE,
    )
    if m:
        vals = _parse_value_list(m.group(2))
        return {"fact": _resolve_fact_phrase(m.group(1)), "op": "not_in", "value": vals}

    m = re.match(r"^(.+?)\s+(?:is\s+)?one\s+of(?:\s+these)?\s*:?\s*(.+)$", s, re.IGNORECASE)
    if m:
        vals = _parse_value_list(m.group(2))
        return {"fact": _resolve_fact_phrase(m.group(1)), "op": "in", "value": vals}

    # 4. Special age_band phrasing ("aged 60 or more") before numeric boundary
    if re.search(r"\baged\s+60\s+or\s+more\b", low) and "age band" not in low:
        return {"fact": "event.customer.age_band", "op": "eq", "value": "60+"}

    # 5. Special mins_since phrasing ("SIM was swapped 60 minutes ago or less", etc.)
    m_ago = re.match(
        r"^(.+?)\s+(?:(at\s+least|at\s+most|no\s+more\s+than|more\s+than|less\s+than|fewer\s+than)\s+)?(-?\d+)\s+minutes?\s+ago(?:\s+(or\s+more|or\s+less))?$",
        s,
        re.IGNORECASE,
    )
    if m_ago:
        subj = m_ago.group(1)
        prefix = (m_ago.group(2) or "").lower()
        num = int(m_ago.group(3))
        suffix = (m_ago.group(4) or "").lower()
        op = _op_from_boundary(prefix, suffix)
        fact = _resolve_fact_phrase(f"{subj} minutes ago")
        return {"fact": fact, "op": op, "value": num}

    # 6. Numeric boundary comparisons (at least X, X or more, more than X, etc.)
    bnd_matches = list(_BOUNDARY_RE.finditer(s))
    if bnd_matches:
        # Prefer a boundary match that is not an inner filter inside "whose amount is ..."
        m_bnd = bnd_matches[-1]
        for cand in bnd_matches:
            prefix_ctx = s[: cand.start()].lower()
            if not re.search(r"\bwhose\s+(?:event\.)?amount\s+is\s*$", prefix_ctx):
                m_bnd = cand
                break
        if m_bnd.group(1) is not None:
            prefix = m_bnd.group(1).lower()
            num = int(m_bnd.group(2))
            suffix = ""
        else:
            prefix = ""
            num = int(m_bnd.group(3))
            suffix = m_bnd.group(4).lower()
        op = _op_from_boundary(prefix, suffix)
        cleaned = (s[: m_bnd.start()] + " " + s[m_bnd.end() :]).strip()
        cleaned = re.sub(
            r"\b(?:is|was|are|were|taka|times?)\b",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        fact = _resolve_fact_phrase(cleaned)
        return {"fact": fact, "op": op, "value": num}

    # 7. neq
    m_neq = re.match(
        r"^(.+?)\s+(?:is\s+not\s+equal\s+to|isn't\s+equal\s+to|is\s+something\s+other\s+than|does\s+not\s+equal|not\s+equal\s+to)\s+(.+)$",
        s,
        re.IGNORECASE,
    )
    if m_neq:
        return {
            "fact": _resolve_fact_phrase(m_neq.group(1)),
            "op": "neq",
            "value": _parse_typed_value(m_neq.group(2)),
        }

    # 8. eq (check explicit "is equal to" / "equals" before bare "is" / "was")
    m_eq = re.match(
        r"^(.+?)\s+(?:is\s+equal\s+to|equals)\s+(.+)$",
        s,
        re.IGNORECASE,
    )
    if m_eq is None:
        m_eq = re.match(
            r'^(.+)\s+(?:is|was)\s+((?:the\s+string\s+)?"(?:\\.|[^"])*"|[^"]+)$',
            s,
            re.IGNORECASE,
        )
    if m_eq:
        lhs = m_eq.group(1).strip()
        rhs = m_eq.group(2).strip()
        lhs_low = lhs.lower()
        rhs_low = rhs.lower()

        if lhs_low in ("it", "this", "the event", "this event"):
            if "never paid before" in rhs_low and "transfer" in rhs_low:
                return {"fact": "counterparty.is_new", "op": "eq", "value": True}
            val = _parse_typed_value(rhs)
            return {"fact": "event.type", "op": "eq", "value": val}

        if lhs_low in ("the customer", "customer"):
            for seg_phrase, seg_code in SEGMENT_MAP:
                if seg_phrase in rhs_low:
                    return {"fact": "event.customer.segment", "op": "eq", "value": seg_code}
            if "aged" in rhs_low or any(ab in rhs_low for ab in AGE_BAND_LIST):
                return {"fact": "event.customer.age_band", "op": "eq", "value": _parse_typed_value(rhs)}

        if "never paid before" in rhs_low or (
            lhs_low in ("the payee", "payee", "the counterparty", "counterparty")
            and rhs_low in ("new", "a new payee")
        ):
            return {"fact": "counterparty.is_new", "op": "eq", "value": True}
        if "confirmed" in rhs_low and "fraud" in rhs_low:
            return {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}

        fact = _resolve_fact_phrase(lhs)
        if fact == "event.geo" and re.fullmatch(
            r"(?:at\s+)?home(?:\s+(?:city|district|geo))?|(?:the\s+)?(?:customer'?s?|their)\s+(?:home|usual)\s+(?:city|district|geo)",
            rhs_low,
        ):
            return {"fact": "txn.geo_is_home", "op": "eq", "value": True}

        return {"fact": fact, "op": "eq", "value": _parse_typed_value(rhs)}

    # 9. Contracted "it's a ..."
    m_its = re.match(r"^(?:it's|its)\s+(?:a|an)\s+(.+)$", s, re.IGNORECASE)
    if m_its:
        rhs = m_its.group(1).strip()
        rhs_low = rhs.lower()
        if "never paid before" in rhs_low and "transfer" in rhs_low:
            return {"fact": "counterparty.is_new", "op": "eq", "value": True}
        return {"fact": "event.type", "op": "eq", "value": _parse_typed_value(rhs)}

    # 10. Natural shorthand predicates
    if "sent by " in low or "over " in low or "via " in low:
        for rail in RAIL_LIST:
            if re.search(rf"\b{rail.lower()}\b", low):
                return {"fact": "event.rail", "op": "eq", "value": rail}
    if "login failed" in low or "failed to log in" in low:
        return {"fact": "event.success", "op": "eq", "value": False}
    if "login succeeded" in low or "login worked" in low:
        return {"fact": "event.success", "op": "eq", "value": True}
    if "never paid before" in low or "payee is new" in low:
        return {"fact": "counterparty.is_new", "op": "eq", "value": True}
    if "confirmed fraud" in low or "confirmed this payee as a fraudster" in low:
        return {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}
    if "from their home" in low or "from the customer's home" in low or "geo is home" in low:
        return {"fact": "txn.geo_is_home", "op": "eq", "value": True}
    if "online" in low and "card" in low:
        return {"fact": "event.entry_mode", "op": "eq", "value": "ONLINE"}
    if "point of sale" in low:
        return {"fact": "event.entry_mode", "op": "eq", "value": "POS"}

    raise RuleCompilationError(f"Could not compile leaf condition: {raw_leaf!r}")


# ---------------------------------------------------------------------------
# Public Compilation API
# ---------------------------------------------------------------------------

def compile_rule_text(rule_obj: dict[str, Any]) -> CompiledRule:
    """Compile a single rule dict {id, priority, enabled, text} into CompiledRule."""
    rule_id = rule_obj["id"]
    priority = rule_obj["priority"]
    enabled = rule_obj["enabled"]

    if "when" in rule_obj and "then" in rule_obj:
        when = rule_obj["when"]
        then = rule_obj["then"]
        return CompiledRule(
            id=rule_id,
            priority=priority,
            enabled=enabled,
            when=when,
            decision=then["decision"],
            reason=then["reason"],
            freeze=bool(then.get("freeze", False)),
            stop=bool(rule_obj["stop"]),
            used_facts=extract_used_facts(when),
        )

    text = rule_obj.get("text", "")
    if not isinstance(text, str) or not text.strip():
        raise RuleCompilationError(f"Rule {rule_id} has empty text")

    masked, quotes, parens = _mask_quotes_and_parens(text)
    cond_str, decision, reason, freeze, stop = _split_condition_and_outcome(masked)
    when = _BoolParser(cond_str, quotes, parens).parse()
    used_facts = extract_used_facts(when)

    return CompiledRule(
        id=rule_id,
        priority=priority,
        enabled=enabled,
        when=when,
        decision=decision,
        reason=reason,
        freeze=freeze,
        stop=stop,
        used_facts=used_facts,
    )


def compile_ruleset(ruleset: dict[str, Any]) -> CompiledRuleset:
    """Compile a full ruleset dict into a CompiledRuleset sorted by (priority, id)."""
    version = ruleset["version"]
    default_obj = ruleset["default"]
    default_decision = default_obj["decision"]
    default_reason = default_obj["reason"]

    compiled_rules: list[CompiledRule] = []
    enabled_facts: set[str] = set()

    for r in ruleset["rules"]:
        cr = compile_rule_text(r)
        compiled_rules.append(cr)
        if cr.enabled:
            enabled_facts |= cr.used_facts

    compiled_rules.sort(key=lambda r: (r.priority, r.id))

    return CompiledRuleset(
        version=version,
        default_decision=default_decision,
        default_reason=default_reason,
        rules=compiled_rules,
        enabled_facts=enabled_facts,
    )
