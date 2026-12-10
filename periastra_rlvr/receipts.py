"""Canonical SHA-256 verification receipts for Periastra RLVR grading decisions."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Tuple


def canonical_json(obj: Any) -> str:
    """Deterministic canonical JSON representation (sorted keys, compact separators)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sign_grade_receipt(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Attach canonical SHA-256 digest to a grading result dict (non-mutating)."""
    body = {k: v for k, v in payload.items() if k != "sha256"}
    digest = sha256_text(canonical_json(body))
    signed = dict(body)
    signed["sha256"] = digest
    return signed


def verify_grade_receipt(receipt: Dict[str, Any]) -> Tuple[bool, str, str]:
    """Verify a signed grading receipt; returns (is_valid, expected_hex, claimed_hex)."""
    if not isinstance(receipt, dict) or "sha256" not in receipt:
        return False, "", ""
    claimed = str(receipt["sha256"])
    body = {k: v for k, v in receipt.items() if k != "sha256"}
    expected = sha256_text(canonical_json(body))
    return (expected == claimed), expected, claimed
