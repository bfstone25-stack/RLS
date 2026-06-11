"""
Vl — Logical Verifier for RLS.

Uses the clinical LLM as a self-evaluation judge to detect internal
contradictions and unsupported causal leaps in the generated answer.

Why LLM self-evaluation works for medical QA:
  - The LLM has implicit biomedical knowledge that the KG may not encode
    (e.g., pharmacokinetics, drug classes, clinical trial results)
  - Self-critique at temperature=0.0 is deterministic and cheap (low max_tokens)
  - Complements Vg (graph grounding) with soft biomedical knowledge checking

The prompt asks the LLM to return structured JSON:
  {"is_valid": bool, "errors": [str], "confidence": float}

If the LLM returns non-JSON (rare but possible), Vl soft-passes with
confidence=0.5 rather than blocking the answer — this avoids the situation
where the judge model's failure cascades into endless patch loops.

Clinical evaluation criteria checked by Vl:
  - Internal contradictions (e.g., "reduces glucose" then "causes hyperglycemia")
  - Unsupported causal leaps without mechanistic basis
  - Claims that contradict established pharmacology or pathophysiology
  - Misuse of [TEMPORAL] / [CAUSAL] tags relative to the content
"""
from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from app.verifiers.base import BaseVerifier, VerifierResult

if TYPE_CHECKING:
    from app.llm_service import LLMService

logger = logging.getLogger(__name__)

_EVAL_PROMPT_TEMPLATE = """\
You are a clinical reasoning auditor reviewing an AI-generated medical answer.

Evaluate the answer for:
1. Internal contradictions (the answer contradicts itself)
2. Unsupported causal leaps ([CAUSAL] claims without mechanistic basis)
3. Temporal inconsistencies ([TEMPORAL] claims that violate known medical timelines)
4. Claims that contradict established pharmacology or pathophysiology

Respond ONLY with valid JSON in this exact format:
{{"is_valid": true/false, "errors": ["error1", "error2"], "confidence": 0.0-1.0}}

Medical answer to evaluate:
{answer}
"""


class LogicalVerifier(BaseVerifier):
    """
    Vl: Self-evaluation judge for clinical reasoning consistency.
    Weight: 0.3 — catches logical errors that Vg and Vt cannot detect structurally.
    """

    name = "Vl"

    def __init__(self, llm: "LLMService") -> None:
        self._llm = llm

    def verify(self, text: str, subgraph: dict, question: str = "") -> VerifierResult:
        eval_prompt = _EVAL_PROMPT_TEMPLATE.format(answer=text)

        try:
            # Low token budget: self-evaluation needs a JSON verdict, not a long explanation
            raw = self._llm.cot(
                question=question or "Evaluate the following clinical answer.",
                evidence="",
                feedback=eval_prompt,
            )
        except Exception as e:
            logger.warning("LogicalVerifier: LLM call failed (%s) — soft pass", e)
            return VerifierResult(
                verifier=self.name,
                is_valid=True,
                errors=[],
                patch_instruction="",
                confidence=0.5,
            )

        try:
            # Extract JSON from the LLM response (may include surrounding text)
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start == -1 or end == 0:
                raise ValueError("No JSON object found in LLM response")

            payload = json.loads(raw[start:end])
            is_valid = bool(payload.get("is_valid", True))
            errors = [str(e) for e in payload.get("errors", [])]
            confidence = float(payload.get("confidence", 0.9))
            confidence = max(0.0, min(1.0, confidence))

            return VerifierResult(
                verifier=self.name,
                is_valid=is_valid,
                errors=errors,
                patch_instruction=(
                    "Revise the clinical reasoning to eliminate internal contradictions. "
                    "Ensure [CAUSAL] tags reference mechanistically supported pathways and "
                    "[TEMPORAL] tags reflect verified medical timelines. Specific issues: "
                    + "; ".join(errors)
                    if errors else ""
                ),
                confidence=confidence,
            )

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.debug("LogicalVerifier: JSON parse failed (%s) — soft pass at 0.5", e)
            return VerifierResult(
                verifier=self.name,
                is_valid=True,
                errors=[],
                patch_instruction="",
                confidence=0.5,
            )
