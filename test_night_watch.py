"""Comprehensive pytest suite for Night Watch API, rule compiler, and session engine."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from main import app, session_manager
from rule_compiler import compile_rule_text, eval_condition

FIXTURE_PATH = Path(__file__).parent / "Night_Watch_Night_0.json"


def _fresh_client() -> httpx.AsyncClient:
    session_manager._sessions.clear()
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


def _base_customer(cid: str = "C-100", avg_out: int = 10000) -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 365,
        "last_active_days": 2,
        "avg_monthly_out": avg_out,
        "home_geo": "Dhaka",
    }


def _session_start(
    sid: str,
    accounts: list[dict[str, Any]],
    rules: list[dict[str, Any]],
    hold_cap: int = 2,
    gap_ms: int = 1500,
    default: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "session_id": sid,
        "seq": 1,
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "type": "SESSION_START",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_cap,
            "gap_timeout_ms": gap_ms,
            "accounts": accounts,
            "rules": {
                "version": "R-1",
                "default": default or {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules,
            },
        },
    }


def _assert_matches_expected(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    for key in ("decision", "reason_codes", "matched_rules", "actions"):
        assert actual[key] == expected[key], f"Mismatch on {key}: {actual} vs {expected}"
    if "balance_after" in expected:
        assert actual.get("balance_after") == expected["balance_after"]
        assert isinstance(actual.get("explanation"), str) and len(actual["explanation"]) > 0
    if "facts" in expected:
        assert actual.get("facts") == expected["facts"]


# ---------------------------------------------------------------------------
# Health & Night 0 Fixture Tests
# ---------------------------------------------------------------------------


def test_health_endpoint() -> None:
    async def _run() -> None:
        async with _fresh_client() as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            assert resp.json() == {"status": "ok"}

    asyncio.run(_run())


def test_night_0_sequential_order() -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    deliveries = sorted(fixture["deliveries"], key=lambda d: d["event"]["seq"])

    async def _run() -> None:
        async with _fresh_client() as client:
            for item in deliveries:
                resp = await client.post("/decide", json=item["event"])
                assert resp.status_code == item["status"]
                _assert_matches_expected(resp.json(), item["body"])

    asyncio.run(_run())


def test_night_0_out_of_order_concurrent_delivery() -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    deliveries = fixture["deliveries"]

    async def _run() -> None:
        async with _fresh_client() as client:
            # seq 1 & 2 sequential
            for idx in (0, 1):
                resp = await client.post("/decide", json=deliveries[idx]["event"])
                assert resp.status_code == deliveries[idx]["status"]
                _assert_matches_expected(resp.json(), deliveries[idx]["body"])

            # Send seq 4 before seq 3 concurrently (as specified in Night_Watch_Night_0.json)
            d3 = next(d for d in deliveries if d["event"]["seq"] == 3)
            d4 = next(d for d in deliveries if d["event"]["seq"] == 4)

            task4 = asyncio.create_task(client.post("/decide", json=d4["event"]))
            await asyncio.sleep(0.03)
            task3 = asyncio.create_task(client.post("/decide", json=d3["event"]))

            r4, r3 = await asyncio.gather(task4, task3)
            assert r3.status_code == d3["status"]
            assert r4.status_code == d4["status"]
            _assert_matches_expected(r3.json(), d3["body"])
            _assert_matches_expected(r4.json(), d4["body"])

            # seq 5, 6, 7
            for seq_num in (5, 6, 7):
                d = next(item for item in deliveries if item["event"]["seq"] == seq_num)
                resp = await client.post("/decide", json=d["event"])
                assert resp.status_code == d["status"]
                _assert_matches_expected(resp.json(), d["body"])

            # Duplicate retries on seq 6 after session end must return exact cached response
            d6 = next(item for item in deliveries if item["event"]["seq"] == 6)
            dup = await client.post("/decide", json=d6["event"])
            assert dup.status_code == 200
            _assert_matches_expected(dup.json(), d6["body"])

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Idempotency, Gap Timeout, Stale Seq, Concurrency, Isolation
# ---------------------------------------------------------------------------


def test_duplicate_and_payload_mismatch_and_gap_timeout() -> None:
    async def _run() -> None:
        async with _fresh_client() as client:
            start = _session_start(
                "S-GAP",
                [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
                [],
                gap_ms=120,
            )
            assert (await client.post("/decide", json=start)).status_code == 200

            # seq 3 arrives with seq 2 missing -> waits 120ms then executes
            ev3 = {
                "session_id": "S-GAP",
                "seq": 3,
                "type": "TRANSFER",
                "ts": "2026-12-10T22:05:00+06:00",
                "received_at": "2026-12-10T22:05:01+06:00",
                "customer": _base_customer("C-1"),
                "account_id": "A-1",
                "amount": 10000,
                "rail": "NPSB",
                "device_id": "D-1",
                "geo": "Dhaka",
                "counterparty": {
                    "account_id": "X-1",
                    "bank": "City",
                    "name": "Bob",
                    "first_seen": None,
                },
            }
            # Send duplicate of buffered seq 3 while it is waiting
            t3a = asyncio.create_task(client.post("/decide", json=ev3))
            await asyncio.sleep(0.02)
            t3b = asyncio.create_task(client.post("/decide", json=ev3))
            r3a, r3b = await asyncio.gather(t3a, t3b)
            assert r3a.status_code == 200
            assert r3b.status_code == 200
            assert r3a.json() == r3b.json()
            assert r3a.json()["balance_after"] == 40000

            # Late seq 2 arrives after gap was skipped -> 409 STALE_SEQ
            ev2 = {
                "session_id": "S-GAP",
                "seq": 2,
                "type": "SIM_SWAP",
                "ts": "2026-12-10T22:02:00+06:00",
                "received_at": "2026-12-10T22:02:05+06:00",
                "customer": _base_customer("C-1"),
            }
            r2 = await client.post("/decide", json=ev2)
            assert r2.status_code == 409
            assert r2.json() == {"error": "STALE_SEQ"}

            # Duplicate seq 3 with modified amount -> 409 PAYLOAD_MISMATCH
            ev3_diff = copy.deepcopy(ev3)
            ev3_diff["amount"] = 9999
            r_mm = await client.post("/decide", json=ev3_diff)
            assert r_mm.status_code == 409
            assert r_mm.json() == {"error": "PAYLOAD_MISMATCH"}

    asyncio.run(_run())


def test_concurrent_rush_never_overdraws_and_sessions_isolated() -> None:
    async def _run() -> None:
        async with _fresh_client() as client:
            start_a = _session_start(
                "S-RUSH-A",
                [{"account_id": "A-1", "customer_id": "C-1", "balance": 25000}],
                [],
            )
            start_b = _session_start(
                "S-RUSH-B",
                [{"account_id": "A-1", "customer_id": "C-1", "balance": 100000}],
                [],
            )
            assert (await client.post("/decide", json=start_a)).status_code == 200
            assert (await client.post("/decide", json=start_b)).status_code == 200

            def _mk_bill(sid: str, seq: int, amt: int) -> dict[str, Any]:
                return {
                    "session_id": sid,
                    "seq": seq,
                    "type": "BILL_PAY",
                    "ts": f"2026-12-10T22:0{seq}:00+06:00",
                    "received_at": f"2026-12-10T22:0{seq}:01+06:00",
                    "customer": _base_customer("C-1"),
                    "account_id": "A-1",
                    "amount": amt,
                    "biller_category": "ELECTRICITY",
                }

            # Fire 4 concurrent 10k bills on S-RUSH-A (balance 25k) in shuffled seq order
            tasks_a = [
                asyncio.create_task(client.post("/decide", json=_mk_bill("S-RUSH-A", s, 10000)))
                for s in (4, 2, 5, 3)
            ]
            # Fire 1 50k bill on S-RUSH-B concurrently
            task_b = asyncio.create_task(
                client.post("/decide", json=_mk_bill("S-RUSH-B", 2, 50000))
            )

            res_a = await asyncio.gather(*tasks_a)
            res_b = await task_b

            # Map seq -> response for S-RUSH-A
            by_seq = {s: r.json() for s, r in zip((4, 2, 5, 3), res_a)}
            assert by_seq[2]["decision"] == "APPROVE"
            assert by_seq[2]["balance_after"] == 15000
            assert by_seq[3]["decision"] == "APPROVE"
            assert by_seq[3]["balance_after"] == 5000
            assert by_seq[4]["decision"] == "DECLINE"
            assert by_seq[4]["reason_codes"] == ["INSUFFICIENT_FUNDS"]
            assert by_seq[4]["balance_after"] == 5000
            assert by_seq[5]["decision"] == "DECLINE"
            assert by_seq[5]["reason_codes"] == ["INSUFFICIENT_FUNDS"]

            # S-RUSH-B is completely isolated
            assert res_b.json()["decision"] == "APPROVE"
            assert res_b.json()["balance_after"] == 50000

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Financial Accounting: HOLD, Analyst Verdicts, Capacity, FREEZE, INTERNAL
# ---------------------------------------------------------------------------


def test_hold_capacity_analyst_verdicts_and_freeze_pipeline() -> None:
    async def _run() -> None:
        async with _fresh_client() as client:
            rules = [
                {
                    "id": "R-FREEZE-BIG",
                    "priority": 10,
                    "enabled": True,
                    "text": (
                        "If the amount is 40000 Taka or more, then decline it as card testing, "
                        "freeze the account, and don't check any further rules."
                    ),
                },
                {
                    "id": "R-HOLD-NEW",
                    "priority": 20,
                    "enabled": True,
                    "text": (
                        "If it's a transfer to a payee they have never paid before, "
                        "hold it for the analysts as mule activity, and keep checking the rest."
                    ),
                },
                {
                    "id": "R-FRAUD-PAYEE",
                    "priority": 5,
                    "enabled": True,
                    "text": (
                        "If the payee is a confirmed fraudster, then decline it as mule activity, "
                        "and don't check any further rules."
                    ),
                },
            ]
            start = _session_start(
                "S-BANK",
                [
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 10000},
                ],
                rules,
                hold_cap=1,
            )
            assert (await client.post("/decide", json=start)).status_code == 200

            # seq 2: INTERNAL transfer A-1 -> A-2 for 15000 (new payee X/A-2) -> HOLD (uses 1/1 capacity)
            t2 = {
                "session_id": "S-BANK",
                "seq": 2,
                "type": "TRANSFER",
                "ts": "2026-12-10T22:10:00+06:00",
                "received_at": "2026-12-10T22:10:01+06:00",
                "customer": _base_customer("C-1"),
                "account_id": "A-1",
                "amount": 15000,
                "rail": "INTERNAL",
                "device_id": "D-1",
                "geo": "Dhaka",
                "counterparty": {
                    "account_id": "A-2",
                    "bank": "Byte City Bank",
                    "name": "Recipient",
                    "first_seen": None,
                },
            }
            r2 = (await client.post("/decide", json=t2)).json()
            assert r2["decision"] == "HOLD"
            assert r2["balance_after"] == 85000
            assert r2["matched_rules"] == ["R-HOLD-NEW"]

            # seq 3: Second hold in same hour -> HOLD_CAPACITY_EXCEEDED -> APPROVE
            t3 = copy.deepcopy(t2)
            t3["seq"] = 3
            t3["ts"] = "2026-12-10T22:15:00+06:00"
            t3["received_at"] = "2026-12-10T22:15:01+06:00"
            t3["rail"] = "NPSB"
            t3["counterparty"]["account_id"] = "X-900"
            t3["amount"] = 5000
            r3 = (await client.post("/decide", json=t3)).json()
            assert r3["decision"] == "APPROVE"
            assert r3["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
            assert r3["matched_rules"] == ["R-HOLD-NEW"]
            assert r3["balance_after"] == 80000

            # seq 4: ANALYST_VERDICT LEGIT on seq 2 -> captures A-1 hold and credits A-2!
            v4 = {
                "session_id": "S-BANK",
                "seq": 4,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:20:00+06:00",
                "received_at": "2026-12-10T22:20:01+06:00",
                "ref_seq": 2,
                "verdict": "LEGIT",
            }
            assert (await client.post("/decide", json=v4)).json()["decision"] == "ACK"

            # Verify A-2 received the 15000 (10000 + 15000 = 25000) via a bill pay of 20000 on A-2
            b5 = {
                "session_id": "S-BANK",
                "seq": 5,
                "type": "BILL_PAY",
                "ts": "2026-12-10T22:25:00+06:00",
                "received_at": "2026-12-10T22:25:01+06:00",
                "customer": _base_customer("C-2"),
                "account_id": "A-2",
                "amount": 20000,
                "biller_category": "GAS",
            }
            r5 = (await client.post("/decide", json=b5)).json()
            assert r5["decision"] == "APPROVE"
            assert r5["balance_after"] == 5000

            # seq 6: ANALYST_VERDICT FRAUD on seq 3 (which was approved) -> marks X-900 confirmed_fraud
            v6 = {
                "session_id": "S-BANK",
                "seq": 6,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:30:00+06:00",
                "received_at": "2026-12-10T22:30:01+06:00",
                "ref_seq": 3,
                "verdict": "FRAUD",
            }
            assert (await client.post("/decide", json=v6)).json()["decision"] == "ACK"

            # seq 7: Transfer to X-900 -> R-FRAUD-PAYEE triggers DECLINE
            t7 = copy.deepcopy(t3)
            t7["seq"] = 7
            t7["ts"] = "2026-12-10T22:35:00+06:00"
            t7["received_at"] = "2026-12-10T22:35:01+06:00"
            t7["amount"] = 1000
            r7 = (await client.post("/decide", json=t7)).json()
            assert r7["decision"] == "DECLINE"
            assert r7["matched_rules"] == ["R-FRAUD-PAYEE"]
            assert r7["facts"]["counterparty.confirmed_fraud"] is True

            # seq 8: 40000 CARD_TXN on A-1 -> R-FREEZE-BIG triggers DECLINE + FREEZE
            c8 = {
                "session_id": "S-BANK",
                "seq": 8,
                "type": "CARD_TXN",
                "ts": "2026-12-10T22:40:00+06:00",
                "received_at": "2026-12-10T22:40:01+06:00",
                "customer": _base_customer("C-1"),
                "account_id": "A-1",
                "amount": 40000,
                "card_id": "CARD-1",
                "merchant": {"id": "M-1", "category": "ELECTRONICS", "country": "BD"},
                "entry_mode": "ONLINE",
            }
            r8 = (await client.post("/decide", json=c8)).json()
            assert r8["decision"] == "DECLINE"
            assert r8["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
            assert r8["balance_after"] == 80000

            # seq 9: Money coming into frozen A-1 is still credited
            s9 = {
                "session_id": "S-BANK",
                "seq": 9,
                "type": "SALARY_CREDIT",
                "ts": "2026-12-10T22:45:00+06:00",
                "received_at": "2026-12-10T22:45:01+06:00",
                "customer": _base_customer("C-1"),
                "account_id": "A-1",
                "amount": 10000,
                "source": "ACME Corp",
            }
            r9 = (await client.post("/decide", json=s9)).json()
            assert r9["decision"] == "APPROVE"
            assert r9["balance_after"] == 90000

            # seq 10: Subsequent debit on frozen A-1 -> ACCOUNT_FROZEN
            b10 = {
                "session_id": "S-BANK",
                "seq": 10,
                "type": "BILL_PAY",
                "ts": "2026-12-10T22:50:00+06:00",
                "received_at": "2026-12-10T22:50:01+06:00",
                "customer": _base_customer("C-1"),
                "account_id": "A-1",
                "amount": 500,
                "biller_category": "ELECTRICITY",
            }
            r10 = (await client.post("/decide", json=b10)).json()
            assert r10["decision"] == "DECLINE"
            assert r10["reason_codes"] == ["ACCOUNT_FROZEN"]
            assert r10["matched_rules"] == []
            assert r10["actions"] == []
            assert r10["balance_after"] == 90000

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Validation Errors (400 / 422)
# ---------------------------------------------------------------------------


def test_validation_errors_do_not_consume_seq() -> None:
    async def _run() -> None:
        async with _fresh_client() as client:
            # Malformed JSON
            r_bad = await client.post("/decide", content=b"{not json")
            assert r_bad.status_code == 400
            assert r_bad.json() == {"error": "MALFORMED_JSON"}

            # Non-object JSON
            r_arr = await client.post("/decide", json=[1, 2, 3])
            assert r_arr.status_code == 400
            assert r_arr.json() == {"error": "MALFORMED_JSON"}

            # Unknown session
            r_us = await client.post(
                "/decide",
                json={
                    "session_id": "NOPE",
                    "seq": 2,
                    "type": "SESSION_END",
                    "ts": "2026-12-10T22:00:00+06:00",
                    "received_at": "2026-12-10T22:00:00+06:00",
                },
            )
            assert r_us.status_code == 400
            assert r_us.json() == {"error": "UNKNOWN_SESSION"}

            # Start valid session
            start = _session_start(
                "S-VAL",
                [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
                [],
            )
            assert (await client.post("/decide", json=start)).status_code == 200

            # Unknown type on seq 2
            r_ut = await client.post(
                "/decide",
                json={
                    "session_id": "S-VAL",
                    "seq": 2,
                    "type": "CRYPTO_SWAP",
                    "ts": "2026-12-10T22:01:00+06:00",
                    "received_at": "2026-12-10T22:01:00+06:00",
                },
            )
            assert r_ut.status_code == 400
            assert r_ut.json() == {"error": "UNKNOWN_TYPE"}

            # Missing field (first_seen key absent) on seq 2
            r_mf = await client.post(
                "/decide",
                json={
                    "session_id": "S-VAL",
                    "seq": 2,
                    "type": "TRANSFER",
                    "ts": "2026-12-10T22:01:00+06:00",
                    "received_at": "2026-12-10T22:01:00+06:00",
                    "customer": _base_customer("C-1"),
                    "account_id": "A-1",
                    "amount": 500,
                    "rail": "NPSB",
                    "device_id": "D-1",
                    "geo": "Dhaka",
                    "counterparty": {"account_id": "X-1", "bank": "Bank", "name": "Bob"},
                },
            )
            assert r_mf.status_code == 400
            assert r_mf.json() == {"error": "MISSING_FIELD"}

            # Invalid field (boolean amount) on seq 2
            r_if = await client.post(
                "/decide",
                json={
                    "session_id": "S-VAL",
                    "seq": 2,
                    "type": "BILL_PAY",
                    "ts": "2026-12-10T22:01:00+06:00",
                    "received_at": "2026-12-10T22:01:00+06:00",
                    "customer": _base_customer("C-1"),
                    "account_id": "A-1",
                    "amount": True,
                    "biller_category": "GAS",
                },
            )
            assert r_if.status_code == 400
            assert r_if.json() == {"error": "INVALID_FIELD"}

            # Unknown account on seq 2
            r_ua = await client.post(
                "/decide",
                json={
                    "session_id": "S-VAL",
                    "seq": 2,
                    "type": "BILL_PAY",
                    "ts": "2026-12-10T22:01:00+06:00",
                    "received_at": "2026-12-10T22:01:00+06:00",
                    "customer": _base_customer("C-1"),
                    "account_id": "A-999",
                    "amount": 100,
                    "biller_category": "GAS",
                },
            )
            assert r_ua.status_code == 400
            assert r_ua.json() == {"error": "UNKNOWN_ACCOUNT"}

            # Now send valid event on seq 2 -> must succeed because 400s did not consume seq 2!
            valid_2 = {
                "session_id": "S-VAL",
                "seq": 2,
                "type": "BILL_PAY",
                "ts": "2026-12-10T22:01:00+06:00",
                "received_at": "2026-12-10T22:01:00+06:00",
                "customer": _base_customer("C-1"),
                "account_id": "A-1",
                "amount": 500,
                "biller_category": "GAS",
            }
            r_ok = await client.post("/decide", json=valid_2)
            assert r_ok.status_code == 200
            assert r_ok.json()["balance_after"] == 9500

            # 422 COMPILATION_FAILED on RULES_UPDATE consumes seq 3
            bad_rules = {
                "session_id": "S-VAL",
                "seq": 3,
                "type": "RULES_UPDATE",
                "ts": "2026-12-10T22:02:00+06:00",
                "received_at": "2026-12-10T22:02:00+06:00",
                "rules": {
                    "version": "R-BAD",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [
                        {
                            "id": "R-X",
                            "priority": 1,
                            "enabled": True,
                            "text": "gibberish without outcome",
                        }
                    ],
                },
            }
            r_422 = await client.post("/decide", json=bad_rules)
            assert r_422.status_code == 422
            assert r_422.json() == {"error": "COMPILATION_FAILED"}
            # Duplicate gets same 422
            r_422_dup = await client.post("/decide", json=bad_rules)
            assert r_422_dup.status_code == 422

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Rule Compiler & Built-in Facts / Features Unit Tests
# ---------------------------------------------------------------------------


def test_rule_compiler_operators_precedence_and_unknown_facts() -> None:
    # 1. NOT, AND, OR, parentheses/grouping, contains_any, in/not_in, typed mismatch, unknown fact
    r1 = compile_rule_text(
        {
            "id": "R-COMPLEX",
            "priority": 10,
            "enabled": True,
            "text": (
                'If both the memo contains any of these, ignoring case: "cash", "urgent" '
                'and it is not the case that either the merchant\'s country is one of these: "BD", "SG" '
                'or the payee\'s account is none of these: "X-1", '
                'then hold it for the analysts as a social engineering scam, and keep checking the rest.'
            ),
        }
    )
    assert r1.decision == "HOLD"
    assert r1.reason == "SOCIAL_ENGINEERING_SCAM"
    assert r1.stop is False
    assert r1.when == {
        "all": [
            {"fact": "event.memo", "op": "contains_any", "value": ["cash", "urgent"]},
            {
                "not": {
                    "any": [
                        {"fact": "event.merchant.country", "op": "in", "value": ["BD", "SG"]},
                        {"fact": "event.counterparty.account_id", "op": "not_in", "value": ["X-1"]},
                    ]
                }
            },
        ]
    }
    assert eval_condition(
        r1.when,
        {
            "event.memo": "Need CASH now",
            "event.merchant.country": "US",
            "event.counterparty.account_id": "X-1",
        },
    )
    # Missing counterparty.account_id makes not_in False -> NOT(False or False) = True
    assert eval_condition(
        r1.when,
        {
            "event.memo": "URGENT",
            "event.merchant.country": "US",
        },
    )
    # Matching country "BD" makes inner any True -> NOT(True) = False
    assert not eval_condition(
        r1.when,
        {
            "event.memo": "URGENT",
            "event.merchant.country": "BD",
            "event.counterparty.account_id": "X-1",
        },
    )
    # Payee not in ["X-1"] makes not_in True -> NOT(False or True) = False
    assert not eval_condition(
        r1.when,
        {
            "event.memo": "URGENT",
            "event.merchant.country": "US",
            "event.counterparty.account_id": "X-2",
        },
    )

    # 2. Strict JSON type check ("the number 1" vs boolean true)
    r_type = compile_rule_text(
        {
            "id": "R-TYPE",
            "priority": 10,
            "enabled": True,
            "text": (
                "If whether the payee is new equals the number 1, "
                "then decline it as mule activity, and don't check any further rules."
            ),
        }
    )
    assert r_type.when == {"fact": "counterparty.is_new", "op": "eq", "value": 1}
    assert eval_condition(r_type.when, {"counterparty.is_new": True}) is False

    # 3. Undefined window / unknown fact reads as missing (never fails compilation!)
    r_unk = compile_rule_text(
        {
            "id": "R-UNK",
            "priority": 10,
            "enabled": True,
            "text": (
                "If the customer has failed to log in 2 or more times in the 5 minutes before this event, "
                "then hold it for the analysts as an account takeover, and keep checking the rest."
            ),
        }
    )
    assert r_unk.used_facts == set()
    assert eval_condition(r_unk.when, {}) is False

    # 4. Inner filter vs outer boundary ("10000 Taka or more ... is 2 or more")
    r_dev_big = compile_rule_text(
        {
            "id": "R-DEV-BIG",
            "priority": 10,
            "enabled": True,
            "text": (
                "If the number of earlier transfers or MFS cash-outs of the same device whose amount is 10000 Taka or more "
                "in the 60 minutes before this event is 2 or more, "
                "then decline it as an account takeover, and don't check any further rules."
            ),
        }
    )
    assert r_dev_big.when == {"fact": "f.dev_big_60m", "op": "gte", "value": 2}


def test_empty_rules_disabled_rules_precedence_and_builtin_features() -> None:
    async def _run() -> None:
        async with _fresh_client() as client:
            # Start with empty rules and default APPROVE
            start = _session_start(
                "S-EDGE",
                [{"account_id": "A-1", "customer_id": "C-1", "balance": 5_000_000_000}],
                [],
                hold_cap=1,
            )
            assert (await client.post("/decide", json=start)).status_code == 200

            # Extra unknown fields ignored; large >32-bit balance & amount work cleanly
            t2 = {
                "session_id": "S-EDGE",
                "seq": 2,
                "type": "TRANSFER",
                "ts": "2026-12-10T22:10:00+06:00",
                "received_at": "2026-12-10T22:10:05+06:00",
                "extra_ignored": {"nested": [1, 2, 3]},
                "customer": _base_customer("C-1", avg_out=30000),
                "account_id": "A-1",
                "amount": 1_000_000_000,
                "rail": "NPSB",
                "device_id": "D-1",
                "geo": "Dhaka",
                "counterparty": {
                    "account_id": "X-1",
                    "bank": "Bank",
                    "name": "Alice",
                    "first_seen": "2026-12-07",
                },
                "memo": "",
            }
            r2 = (await client.post("/decide", json=t2)).json()
            assert r2["decision"] == "APPROVE"
            assert r2["balance_after"] == 4_000_000_000
            assert r2["facts"] == {}

            # received_at earlier than ts -> 400 INVALID_FIELD without consuming seq 3
            bad_recv = copy.deepcopy(t2)
            bad_recv["seq"] = 3
            bad_recv["received_at"] = "2026-12-10T22:09:59+06:00"
            r_bad = await client.post("/decide", json=bad_recv)
            assert r_bad.status_code == 400
            assert r_bad.json() == {"error": "INVALID_FIELD"}

            # seq 3: BENEFICIARY_ADD for X-2
            b3 = {
                "session_id": "S-EDGE",
                "seq": 3,
                "type": "BENEFICIARY_ADD",
                "ts": "2026-12-10T22:12:00+06:00",
                "received_at": "2026-12-10T22:12:01+06:00",
                "customer": _base_customer("C-1", avg_out=30000),
                "beneficiary": {"account_id": "X-2", "bank": "Bank", "name": "Bob"},
            }
            assert (await client.post("/decide", json=b3)).status_code == 200

            # seq 4: RULES_UPDATE with disabled rule + multiple matching rules (HOLD then DECLINE+FREEZE)
            upd = {
                "session_id": "S-EDGE",
                "seq": 4,
                "type": "RULES_UPDATE",
                "ts": "2026-12-10T22:15:00+06:00",
                "received_at": "2026-12-10T22:15:00+06:00",
                "rules": {
                    "version": "R-MULTI",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [
                        {
                            "id": "R-DISABLED",
                            "priority": 1,
                            "enabled": False,
                            "text": (
                                "If the available balance is 0 Taka or more, "
                                "then decline it as card testing, and don't check any further rules."
                            ),
                        },
                        {
                            "id": "R-HOLD-1",
                            "priority": 10,
                            "enabled": True,
                            "text": (
                                "If the number of days ago that the customer first paid this payee is 0 or more, "
                                "then hold it for the analysts as mule activity, and keep checking the rest."
                            ),
                        },
                        {
                            "id": "R-DECLINE-2",
                            "priority": 20,
                            "enabled": True,
                            "text": (
                                "If both the percentage of the customer's average monthly outgoing amount is 100 or more "
                                "and the customer's geo is home, "
                                "then decline it as an account takeover, freeze the account, and keep checking the rest."
                            ),
                        },
                    ],
                },
            }
            assert (await client.post("/decide", json=upd)).status_code == 200

            # seq 5: TRANSFER matching both R-HOLD-1 and R-DECLINE-2 (DECLINE+FREEZE wins; disabled rule's account.balance not echoed)
            t5 = copy.deepcopy(t2)
            t5["seq"] = 5
            t5["ts"] = "2026-12-10T22:20:00+06:00"
            t5["received_at"] = "2026-12-10T22:20:01+06:00"
            t5["amount"] = 30000
            r5 = (await client.post("/decide", json=t5)).json()
            assert r5["decision"] == "DECLINE"
            assert r5["matched_rules"] == ["R-HOLD-1", "R-DECLINE-2"]
            assert r5["reason_codes"] == ["MULE_ACTIVITY", "ACCOUNT_TAKEOVER"]
            assert r5["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
            assert "account.balance" not in r5["facts"]
            assert r5["facts"]["counterparty.first_seen_days"] == 3
            assert r5["facts"]["txn.amount_pct_of_monthly_avg"] == 100
            assert r5["facts"]["txn.geo_is_home"] is True

    asyncio.run(_run())
