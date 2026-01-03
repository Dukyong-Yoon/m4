"""
Clinical notes tools for retrieving and searching text data.

This module provides specialized tools for clinical notes that prevent
context overflow by returning snippets instead of full text by default.

Tools:
- search_notes: Full-text search with result snippets
- get_note: Retrieve a single note by ID
- list_patient_notes: List available notes for a patient (metadata only)
- extract_query_evidence: LLM-mandatory evidence extraction from provided text (NO heuristic fallback)
- extract_query_evidence_from_note: Secure version that fetches note text by note_id internally (recommended)
"""

from dataclasses import dataclass
from enum import Enum
import json
import os
from typing import Any, Optional, List

from m4.core.backends import get_backend
from m4.core.datasets import DatasetDefinition, Modality
from m4.core.tools.base import ToolInput, ToolOutput


class NoteType(str, Enum):
    """Types of clinical notes available."""
    DISCHARGE = "discharge"
    RADIOLOGY = "radiology"
    ALL = "all"


# ----------------------------
# Input models
# ----------------------------

@dataclass
class SearchNotesInput(ToolInput):
    """Input for search_notes tool."""
    query: str
    note_type: str = "all"  # discharge, radiology, or all
    limit: int = 5
    snippet_length: int = 300


@dataclass
class GetNoteInput(ToolInput):
    """Input for get_note tool."""
    note_id: str
    max_length: int | None = None  # Optional truncation


@dataclass
class ListPatientNotesInput(ToolInput):
    """Input for list_patient_notes tool."""
    subject_id: int
    note_type: str = "all"  # discharge, radiology, or all
    limit: int = 20


@dataclass
class ExtractQueryEvidenceInput(ToolInput):
    """Input for extract_query_evidence tool.

    NOTE:
      - This tool is LLM-mandatory (Vertex/Gemini proxy required).
      - If you want a secure workflow where the caller never provides raw note text,
        use ExtractQueryEvidenceFromNoteTool instead.
    """
    query: str
    text: str
    return_json: bool = False
    max_evidence_lines: int = 6


@dataclass
class ExtractQueryEvidenceFromNoteInput(ToolInput):
    """Input for extract_query_evidence_from_note tool.

    Security goal:
      - Caller provides only a note_id + query (NOT the raw note text).
      - Tool fetches note text server-side and sends it to Vertex (Gemini proxy).
      - Only decision + minimal evidence returned to caller.
    """
    note_id: str
    query: str
    return_json: bool = False
    max_evidence_lines: int = 6
    max_note_chars: int = 12000  # defensive cap before sending to LLM


# ----------------------------
# Tool implementations
# ----------------------------

class SearchNotesTool:
    """Tool for keyword search across clinical notes.

    Returns snippets around matches to prevent context overflow.
    """
    name = "search_notes"
    description = (
        "Search clinical notes by keyword. Returns snippets, not full text. "
        "Use get_note() to retrieve full content of a specific note."
    )
    input_model = SearchNotesInput
    output_model = ToolOutput

    required_modalities: frozenset[Modality] = frozenset({Modality.NOTES})
    supported_datasets: frozenset[str] | None = None

    def invoke(self, dataset: DatasetDefinition, params: SearchNotesInput) -> ToolOutput:
        backend = get_backend()
        backend_info = backend.get_backend_info(dataset)

        tables_to_search = self._get_tables_for_type(params.note_type)
        if not tables_to_search:
            return ToolOutput(
                result=f"{backend_info}\n**Error:** Invalid note_type '{params.note_type}'. "
                       f"Use 'discharge', 'radiology', or 'all'."
            )

        results = []
        search_term = params.query.replace("'", "''")

        for table in tables_to_search:
            sql = f"""
                SELECT
                    note_id,
                    subject_id,
                    CASE
                        WHEN POSITION(LOWER('{search_term}') IN LOWER(text)) > 0 THEN
                            SUBSTRING(
                                text,
                                GREATEST(1, POSITION(LOWER('{search_term}') IN LOWER(text)) - {params.snippet_length // 2}),
                                {params.snippet_length}
                            )
                        ELSE LEFT(text, {params.snippet_length})
                    END as snippet,
                    LENGTH(text) as note_length
                FROM {table}
                WHERE LOWER(text) LIKE '%{search_term.lower()}%'
                LIMIT {params.limit}
            """
            try:
                result = backend.execute_query(sql, dataset)
                if result.success and result.data:
                    results.append(f"\n**{table.upper()}:**\n{result.data}")
            except Exception as e:
                results.append(f"\n**{table.upper()}:** Error - {e}")

        if not results:
            return ToolOutput(
                result=f"{backend_info}\n**No matches found** for '{params.query}' "
                       f"in {', '.join(tables_to_search)}."
            )

        output = (
            f"{backend_info}\n"
            f"**Search:** '{params.query}' (showing snippets of ~{params.snippet_length} chars)\n"
            f"{''.join(results)}\n\n"
            f"**Tip:** Use `get_note(note_id)` to retrieve full text of a specific note."
        )
        return ToolOutput(result=output)

    def _get_tables_for_type(self, note_type: str) -> list[str]:
        note_type = (note_type or "").lower()
        if note_type == "discharge":
            return ["note_discharge"]
        if note_type == "radiology":
            return ["note_radiology"]
        if note_type == "all":
            return ["note_discharge", "note_radiology"]
        return []

    def is_compatible(self, dataset: DatasetDefinition) -> bool:
        if self.supported_datasets and dataset.name not in self.supported_datasets:
            return False
        return self.required_modalities.issubset(dataset.modalities)


class GetNoteTool:
    """Tool for retrieving a single clinical note by note_id.

    Returns the full note text (potentially long).
    """
    name = "get_note"
    description = (
        "Retrieve full text of a specific clinical note by note_id. "
        "Notes can be very long - consider using search_notes() first."
    )
    input_model = GetNoteInput
    output_model = ToolOutput

    required_modalities: frozenset[Modality] = frozenset({Modality.NOTES})
    supported_datasets: frozenset[str] | None = None

    def invoke(self, dataset: DatasetDefinition, params: GetNoteInput) -> ToolOutput:
        backend = get_backend()
        backend_info = backend.get_backend_info(dataset)

        note_id = params.note_id.replace("'", "''")

        for table in ["note_discharge", "note_radiology"]:
            sql = f"""
                SELECT
                    note_id,
                    subject_id,
                    text,
                    LENGTH(text) as note_length
                FROM {table}
                WHERE note_id = '{note_id}'
                LIMIT 1
            """
            try:
                result = backend.execute_query(sql, dataset)
                if result.success and result.data:
                    # NOTE: result.data format depends on backend; current behavior prints it.
                    data_str = str(result.data)
                    if "note_id" in data_str.lower():
                        if params.max_length and len(data_str) > params.max_length:
                            truncated = data_str[: params.max_length]
                            return ToolOutput(
                                result=f"{backend_info}\n**Note (truncated to {params.max_length} chars):**\n"
                                       f"{truncated}\n\n[...truncated...]"
                            )
                        return ToolOutput(result=f"{backend_info}\n{data_str}")
            except Exception:
                continue

        return ToolOutput(
            result=f"{backend_info}\n**Error:** Note '{params.note_id}' not found. "
                   f"Use `list_patient_notes(subject_id)` or `search_notes(query)` to find valid note IDs."
        )

    def is_compatible(self, dataset: DatasetDefinition) -> bool:
        if self.supported_datasets and dataset.name not in self.supported_datasets:
            return False
        return self.required_modalities.issubset(dataset.modalities)


class ListPatientNotesTool:
    """Tool for listing available notes for a patient (metadata only)."""
    name = "list_patient_notes"
    description = (
        "List available clinical notes for a patient by subject_id. "
        "Returns note metadata (IDs, types, lengths) without full text."
    )
    input_model = ListPatientNotesInput
    output_model = ToolOutput

    required_modalities: frozenset[Modality] = frozenset({Modality.NOTES})
    supported_datasets: frozenset[str] | None = None

    def invoke(self, dataset: DatasetDefinition, params: ListPatientNotesInput) -> ToolOutput:
        backend = get_backend()
        backend_info = backend.get_backend_info(dataset)

        tables_to_query = self._get_tables_for_type(params.note_type)
        if not tables_to_query:
            return ToolOutput(
                result=f"{backend_info}\n**Error:** Invalid note_type '{params.note_type}'. "
                       f"Use 'discharge', 'radiology', or 'all'."
            )

        results = []
        for table in tables_to_query:
            sql = f"""
                SELECT
                    note_id,
                    subject_id,
                    '{table}' as note_type,
                    LENGTH(text) as note_length,
                    LEFT(text, 100) as preview
                FROM {table}
                WHERE subject_id = {params.subject_id}
                LIMIT {params.limit}
            """
            try:
                result = backend.execute_query(sql, dataset)
                if result.success and result.data:
                    results.append(f"\n**{table.upper()} NOTES:**\n{result.data}")
            except Exception as e:
                results.append(f"\n**{table.upper()}:** Error - {e}")

        if not results or all("no rows" in r.lower() for r in results):
            return ToolOutput(
                result=f"{backend_info}\n**No notes found** for subject_id {params.subject_id}.\n\n"
                       f"**Tip:** Verify the subject_id exists in the related dataset."
            )

        output = (
            f"{backend_info}\n"
            f"**Notes for subject_id {params.subject_id}:**\n"
            f"{''.join(results)}\n\n"
            f"**Tip:** Use `get_note(note_id)` to retrieve full text of a specific note."
        )
        return ToolOutput(result=output)

    def _get_tables_for_type(self, note_type: str) -> list[str]:
        note_type = (note_type or "").lower()
        if note_type == "discharge":
            return ["note_discharge"]
        if note_type == "radiology":
            return ["note_radiology"]
        if note_type == "all":
            return ["note_discharge", "note_radiology"]
        return []

    def is_compatible(self, dataset: DatasetDefinition) -> bool:
        if self.supported_datasets and dataset.name not in self.supported_datasets:
            return False
        return self.required_modalities.issubset(dataset.modalities)


# ----------------------------
# LLM-mandatory evidence tools
# ----------------------------

class ExtractQueryEvidenceTool:
    """LLM-mandatory evidence extraction for an arbitrary query from provided text.

    SECURITY POLICY:
      - No heuristic fallback.
      - Requires Gemini proxy (Vertex FastAPI /chat) configured.
    """
    name = "extract_query_evidence"
    description = (
        "LLM-mandatory: Given a free-text query and a clinical note text, decide Yes/No/Unclear "
        "and extract minimal supporting evidence from the note. Requires Gemini proxy."
    )
    input_model = ExtractQueryEvidenceInput
    output_model = ToolOutput

    required_modalities: frozenset[Modality] = frozenset({Modality.NOTES})
    supported_datasets: frozenset[str] | None = None

    def invoke(self, dataset: DatasetDefinition, params: ExtractQueryEvidenceInput) -> ToolOutput:
        query = (params.query or "").strip()
        text = params.text or ""

        if not query:
            return ToolOutput(result="**Error:** query is empty.")
        if not text.strip():
            return ToolOutput(result="**Error:** text is empty.")

        try:
            decision, evidence_lines, notes, confidence = self._llm_query_evidence_or_raise(
                query=query,
                text=text,
                max_items=params.max_evidence_lines,
            )
        except Exception as e:
            return ToolOutput(result=f"**Error:** {e}")

        method = "gemini_proxy"

        if params.return_json:
            payload = {
                "decision": decision,
                "query": query,
                "evidence": evidence_lines,
                "notes": notes,
                "confidence": confidence,
                "method": method,
            }
            return ToolOutput(result=json.dumps(payload, ensure_ascii=False))

        evidence_block = "\n".join(f"- {ln}" for ln in evidence_lines) if evidence_lines else "- (no relevant spans found)"
        out = (
            f"**Decision:** {decision}\n"
            f"**Query:** {query}\n"
            f"**Evidence:**\n{evidence_block}\n\n"
            f"_Method: {method}_"
        )
        return ToolOutput(result=out)

    def _llm_query_evidence_or_raise(self, *, query: str, text: str, max_items: int):
        """LLM-backed extraction via Vertex FastAPI proxy (/chat). No fallback."""
        try:
            from m4.llm.query_evidence import build_query_evidence_messages, parse_query_evidence_response
            from m4.llm.providers.gemini_proxy import GeminiProxyClient
        except Exception as e:
            raise RuntimeError(
                "LLM modules are not available (m4.llm.* import failed). "
                "Ensure src/m4/llm exists and the running environment loads the local package."
            ) from e

        client = GeminiProxyClient.from_env()
        if client is None:
            raise RuntimeError(
                "Gemini proxy is not configured. Set GEMINI_PROXY_URL (and optionally GEMINI_PROXY_PATH=/chat) "
                "in the MCP server process environment and restart the server."
            )

        messages = build_query_evidence_messages(
            query=query,
            text=text,
            max_evidence_items=max_items,
        )

        raw = client.generate(
            messages=messages,
            temperature=float(os.getenv("M4_LLM_TEMPERATURE", "0.0")),
            max_tokens=int(os.getenv("M4_LLM_MAX_TOKENS", "1024")),
            top_p=float(os.getenv("M4_LLM_TOP_P", "0.95")),
        )

        parsed = parse_query_evidence_response(raw)
        return parsed.decision, parsed.evidence, parsed.notes, parsed.confidence

    def is_compatible(self, dataset: DatasetDefinition) -> bool:
        if self.supported_datasets and dataset.name not in self.supported_datasets:
            return False
        return self.required_modalities.issubset(dataset.modalities)


class ExtractQueryEvidenceFromNoteTool:
    """Secure evidence extraction: caller provides note_id (no raw text).

    Recommended for your policy:
      - Claude never receives the note text.
      - m4 server fetches note text internally and sends only to Vertex (Gemini proxy).
    """
    name = "extract_query_evidence_from_note"
    description = (
        "Secure LLM-mandatory: Given note_id + query, fetch note text server-side and return "
        "Yes/No/Unclear with minimal evidence. Requires Gemini proxy."
    )
    input_model = ExtractQueryEvidenceFromNoteInput
    output_model = ToolOutput

    required_modalities: frozenset[Modality] = frozenset({Modality.NOTES})
    supported_datasets: frozenset[str] | None = None

    def invoke(self, dataset: DatasetDefinition, params: ExtractQueryEvidenceFromNoteInput) -> ToolOutput:
        note_id = (params.note_id or "").strip()
        query = (params.query or "").strip()

        if not note_id:
            return ToolOutput(result="**Error:** note_id is empty.")
        if not query:
            return ToolOutput(result="**Error:** query is empty.")

        try:
            note_text = self._fetch_note_text(dataset, note_id)
        except Exception as e:
            return ToolOutput(
                result=f"**Error:** failed to fetch note text for note_id='{note_id}'. {type(e).__name__}: {e}"
            )

        if not note_text.strip():
            return ToolOutput(result=f"**Error:** empty note text for note_id='{note_id}'.")

        if params.max_note_chars and len(note_text) > params.max_note_chars:
            note_text = note_text[: params.max_note_chars]

        tool = ExtractQueryEvidenceTool()
        try:
            decision, evidence_lines, notes, confidence = tool._llm_query_evidence_or_raise(
                query=query,
                text=note_text,
                max_items=params.max_evidence_lines,
            )
        except Exception as e:
            return ToolOutput(result=f"**Error:** {e}")

        method = "gemini_proxy"

        if params.return_json:
            payload = {
                "decision": decision,
                "query": query,
                "note_id": note_id,
                "evidence": evidence_lines,
                "notes": notes,
                "confidence": confidence,
                "method": method,
            }
            return ToolOutput(result=json.dumps(payload, ensure_ascii=False))

        evidence_block = "\n".join(f"- {ln}" for ln in evidence_lines) if evidence_lines else "- (no relevant spans found)"
        out = (
            f"**Decision:** {decision}\n"
            f"**Query:** {query}\n"
            f"**Note ID:** {note_id}\n"
            f"**Evidence:**\n{evidence_block}\n\n"
            f"_Method: {method}_"
        )
        return ToolOutput(result=out)

    def _fetch_note_text(self, dataset: DatasetDefinition, note_id: str) -> str:
        """Fetch raw note text by note_id (server-side)."""
        backend = get_backend()
        safe_note_id = note_id.replace("'", "''")

        for table in ["note_discharge", "note_radiology"]:
            sql = f"""
                SELECT text
                FROM {table}
                WHERE note_id = '{safe_note_id}'
                LIMIT 1
            """
            rows = backend.execute_query_rows(sql, dataset)
            if rows and isinstance(rows[0], dict):
                txt = rows[0].get("text")
                if isinstance(txt, str) and txt.strip():
                    return txt
            try:
                rows = backend.execute_query_rows(sql, dataset)
            except Exception as e:
                raise RuntimeError(
                    f"Backend does not support structured rows for secure note retrieval: {type(e).__name__}: {e}"
                )

            if rows and isinstance(rows[0], dict):
                text = rows[0].get("text")
                if isinstance(text, str) and text.strip():
                    return text

        raise RuntimeError("Note not found in note_discharge or note_radiology.")

    def _extract_text_field(self, data: Any) -> Optional[str]:
        """Extract the 'text' field from common structured return types.

        We intentionally refuse to parse from pretty-printed string tables to avoid
        unreliable extraction and accidental leakage.
        """
        if data is None:
            return None

        # pandas DataFrame-like
        if hasattr(data, "to_dict"):
            try:
                rows = data.to_dict(orient="records")
                if rows and isinstance(rows, list) and isinstance(rows[0], dict):
                    v = rows[0].get("text")
                    return v if isinstance(v, str) else None
            except Exception:
                pass

        # list of dict rows
        if isinstance(data, list) and data and isinstance(data[0], dict):
            v = data[0].get("text")
            return v if isinstance(v, str) else None

        # dict row
        if isinstance(data, dict):
            v = data.get("text")
            return v if isinstance(v, str) else None

        # pretty-printed string (unsafe to parse)
        if isinstance(data, str):
            raise RuntimeError(
                "Backend returned a formatted string, not structured rows. "
                "To support extract_query_evidence_from_note securely, extend backend.execute_query "
                "to return structured rows (e.g., DataFrame or list[dict])."
            )

        return None

    def is_compatible(self, dataset: DatasetDefinition) -> bool:
        if self.supported_datasets and dataset.name not in self.supported_datasets:
            return False
        return self.required_modalities.issubset(dataset.modalities)
