"""Symbolic verification — RLS Stage 3 (lightweight), with rollback.

Reproduces the RLS paper's symbolic-logic layer as inference-time answer validation: check the
generated answer against hard constraints (option validity), and on failure roll back to a
fallback answer rather than emitting an invalid one. This is the tractable core of the paper's
FOL/description-logic checker + patch-loop; the full temporal/causal Allen-interval reasoning is
future work (needs the EvoKG, see paper Sec iv/v).

Used in the RLS stack alongside pubmed_kb (Stage 1) and CoT-SC reasoning (Stage 2). exp014/exp019:
the valid-letter filter recovered malformed generations to the format-valid space; combined stack
(knowledge retrieval + reasoning + this verifier) is the validated RLS configuration.
"""
from __future__ import annotations
import re
from collections import Counter
from typing import Optional, Sequence


def extract_letter(text: str, valid: Sequence[str]) -> Optional[str]:
    """Pull a standalone option letter, preferring the tail after 'Answer:'."""
    tail = text.split("Answer:")[-1] if "Answer:" in text else text
    cls = "".join(re.escape(v) for v in valid)
    m = re.search(rf"\b([{cls}])\b", tail, re.I) or re.search(rf"\b([{cls}])\b", text, re.I)
    return m.group(1).upper() if m else None


def verify_and_rollback(candidate: Optional[str],
                        valid: Sequence[str],
                        fallback_votes: Optional[Sequence[str]] = None) -> Optional[str]:
    """Hard-constraint check: candidate must be a valid option.

    On violation, roll back to the majority of `fallback_votes` (e.g. the direct-arm answer or the
    self-consistency pool), mirroring the paper's patch-loop that repairs constraint breaches
    instead of accepting them.
    """
    up = valid_up = {v.upper() for v in valid}
    if candidate is not None and candidate.upper() in up:
        return candidate.upper()
    if fallback_votes:
        good = [v.upper() for v in fallback_votes if v and v.upper() in valid_up]
        if good:
            return Counter(good).most_common(1)[0][0]
    return None
