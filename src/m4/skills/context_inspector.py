# src/m4/skills/context_inspector.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import json


@dataclass
class ContextInspection:
    is_executable: bool
    missing: List[Dict[str, str]]
    clarifying_questions: List[str]
    assumptions: List[Dict[str, str]]
    confidence: float


class ContextInspectorSkill:
    """
    Decide whether a user's question is executable given available context.
    If not executable, propose 1–2 concise clarifying questions.
    """

    def __init__(self, llm):
        self.llm = llm

    def inspect(self, user_question: str, available_context: Dict[str, Any]) -> ContextInspection:
        prompt = self._build_prompt(user_question, available_context)

        # NOTE: Replace `self.llm.complete(...)` with your project's LLM call.
        raw = self.llm.complete(
            prompt=prompt,
            # strongly recommend deterministic for this step
            temperature=0.0,
        )

        parsed = self._safe_parse_json(raw)
        return self._coerce(parsed)

    def _build_prompt(self, user_question: str, ctx: Dict[str, Any]) -> str:
        # Keep it short & strict. The goal is stable JSON.
        return f"""
You are a query-execution gatekeeper for a data analysis assistant.
Given the user's question and the currently available context, decide if it is executable now.

User question:
{user_question}

Available context (JSON):
{json.dumps(ctx, ensure_ascii=False)}

Return ONLY valid JSON with this schema:
{{
  "is_executable": true/false,
  "missing": [{{"field": "...", "why": "..."}}],
  "clarifying_questions": ["..."],   // 1-2 questions max
  "assumptions": [{{"field": "...", "assumption": "..."}}],
  "confidence": 0.0-1.0
}}

Rules:
- Be conservative: if key details are missing (dataset/table, cohort, time window, metric), set is_executable=false.
- Ask at most TWO clarifying questions, phrased as short choices when possible.
- If user context already specifies something, do not ask it again.
- Never invent patient identifiers or PHI.
""".strip()

    def _safe_parse_json(self, raw: str) -> Dict[str, Any]:
        try:
            return json.loads(raw)
        except Exception:
            # last resort: try to extract JSON substring
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(raw[start : end + 1])
                except Exception:
                    pass
        # fallback
        return {
            "is_executable": False,
            "missing": [{"field": "unknown", "why": "Failed to parse model output as JSON."}],
            "clarifying_questions": ["Could you clarify the dataset/tables and the exact cohort/time window to use?"],
            "assumptions": [],
            "confidence": 0.0,
        }

    def _coerce(self, d: Dict[str, Any]) -> ContextInspection:
        # Guardrails
        clar_q = d.get("clarifying_questions") or []
        if not isinstance(clar_q, list):
            clar_q = [str(clar_q)]
        clar_q = [str(x).strip() for x in clar_q if str(x).strip()][:2]  # max 2

        missing = d.get("missing") or []
        if not isinstance(missing, list):
            missing = [{"field": "unknown", "why": str(missing)}]

        assumptions = d.get("assumptions") or []
        if not isinstance(assumptions, list):
            assumptions = []

        conf = d.get("confidence")
        try:
            conf = float(conf)
        except Exception:
            conf = 0.0
        conf = max(0.0, min(1.0, conf))

        is_exec = bool(d.get("is_executable"))
        # If missing fields exist, force non-executable
        if len(missing) > 0 and missing != [{"field": "unknown", "why": "Failed to parse model output as JSON."}]:
            # Only force if missing is meaningful
            is_exec = False

        return ContextInspection(
            is_executable=is_exec,
            missing=[{"field": str(x.get("field", "")), "why": str(x.get("why", ""))} for x in missing],
            clarifying_questions=clar_q,
            assumptions=[{"field": str(x.get("field", "")), "assumption": str(x.get("assumption", ""))} for x in assumptions],
            confidence=conf,
        )
