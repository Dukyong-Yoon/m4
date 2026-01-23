"""M4 MCP Server - Thin MCP Protocol Adapter.

This module provides the FastMCP server that exposes M4 tools via MCP protocol.
All business logic is delegated to tool classes in m4.core.tools.

Architecture:
    mcp_server.py (this file) - MCP protocol adapter
        ↓ delegates to
    core/tools/*.py - Tool implementations
        ↓ uses
    core/backends/*.py - Database backends

Tool Surface:
    The MCP tool surface is stable - all tools remain registered regardless of
    the active dataset. Compatibility is enforced per-call via proactive
    capability checking before tool invocation.
"""

from typing import TYPE_CHECKING, Optional

from fastmcp import FastMCP

if TYPE_CHECKING:
    from m4.utils.llm_adapter import LLMAdapter

from m4.auth import init_oauth2, require_oauth2
from m4.core.datasets import DatasetRegistry
from m4.core.tools import ToolRegistry, ToolSelector, init_tools
from m4.core.tools.management import ListDatasetsInput, SetDatasetInput
from m4.core.tools.notes import (
    GetNoteInput,
    ListPatientNotesInput,
    SearchNotesInput,
    # ExtractQueryEvidenceFromNoteInput is imported lazily in the tool function below

)
from m4.core.tools.ask_query import AskQueryInput
from m4.core.tools.tabular import (
    ExecuteQueryInput,
    GetDatabaseSchemaInput,
    GetTableInfoInput,
)

# Create FastMCP server instance
mcp = FastMCP("m4")

# Initialize systems
init_oauth2()
init_tools()

# Tool selector for capability-based filtering
_tool_selector = ToolSelector()

# MCP-exposed tool names (for filtering in set_dataset snapshot)
_MCP_TOOL_NAMES = frozenset(
    {
        "list_datasets",
        "set_dataset",
        "get_database_schema",
        "get_table_info",
        "execute_query",
        "ask_query",
        "search_notes",
        "get_note",
        "list_patient_notes",
        "extract_query_evidence",
        "extract_query_evidence_from_note",
    }
)

# Module-level cache for LLM client (reused across ask_query calls)
_llm_adapter_cache: Optional["LLMAdapter"] = None  # type: ignore[type-arg]


# ==========================================
# MCP TOOLS - Thin adapters to tool classes
# ==========================================


@mcp.tool()
def list_datasets() -> str:
    """📋 List all available datasets and their status.

    Returns:
        A formatted string listing available datasets, indicating which one is active,
        and showing availability of local database and BigQuery support.
    """
    tool = ToolRegistry.get("list_datasets")
    dataset = DatasetRegistry.get_active()
    return tool.invoke(dataset, ListDatasetsInput()).result


@mcp.tool()
def set_dataset(dataset_name: str) -> str:
    """🔄 Switch the active dataset.

    Args:
        dataset_name: The name of the dataset to switch to (e.g., 'mimic-iv-demo').

    Returns:
        Confirmation message with supported tools snapshot, or error if not found.
    """
    # Check if target dataset exists before switching
    target_dataset_def = DatasetRegistry.get(dataset_name.lower())

    tool = ToolRegistry.get("set_dataset")
    dataset = DatasetRegistry.get_active()
    result = tool.invoke(dataset, SetDatasetInput(dataset_name=dataset_name)).result

    # Append supported tools snapshot if dataset is valid
    if target_dataset_def is not None:
        result += _tool_selector.get_supported_tools_snapshot(
            target_dataset_def, _MCP_TOOL_NAMES
        )

    return result


@mcp.tool()
@require_oauth2
def get_database_schema() -> str:
    """📚 Discover what data is available in the database.

    **When to use:** Start here to understand what tables exist.

    Returns:
        List of all available tables in the database with current backend info.
    """
    dataset = DatasetRegistry.get_active()

    # Proactive capability check
    result = _tool_selector.check_compatibility("get_database_schema", dataset)
    if not result.compatible:
        return result.error_message

    tool = ToolRegistry.get("get_database_schema")
    return tool.invoke(dataset, GetDatabaseSchemaInput()).result


@mcp.tool()
@require_oauth2
def get_table_info(table_name: str, show_sample: bool = True) -> str:
    """🔍 Explore a specific table's structure and see sample data.

    **When to use:** After identifying relevant tables from get_database_schema().

    Args:
        table_name: Exact table name (case-sensitive).
        show_sample: Whether to include sample rows (default: True).

    Returns:
        Table structure with column names, types, and sample data.
    """
    dataset = DatasetRegistry.get_active()

    # Proactive capability check
    result = _tool_selector.check_compatibility("get_table_info", dataset)
    if not result.compatible:
        return result.error_message

    tool = ToolRegistry.get("get_table_info")
    return tool.invoke(
        dataset, GetTableInfoInput(table_name=table_name, show_sample=show_sample)
    ).result


@mcp.tool()
@require_oauth2
def execute_query(sql_query: str) -> str:
    """🚀 Execute SQL queries to analyze data.

    **Recommended workflow:**
    1. Use get_database_schema() to list tables
    2. Use get_table_info() to examine structure
    3. Write your SQL query with exact names

    Args:
        sql_query: Your SQL SELECT query (SELECT only).

    Returns:
        Query results or helpful error messages.
    """
    dataset = DatasetRegistry.get_active()

    # Proactive capability check
    result = _tool_selector.check_compatibility("execute_query", dataset)
    if not result.compatible:
        return result.error_message

    tool = ToolRegistry.get("execute_query")
    return tool.invoke(dataset, ExecuteQueryInput(sql_query=sql_query)).result


@mcp.tool()
@require_oauth2
def ask_query(
    question: str,
    context: dict | None = None,
    run_full: bool = False,
) -> str:
    """💬 Answer a natural language question by generating and executing SQL queries.
    
    This tool uses LLM to generate SQL queries from natural language questions,
    validates them with context inspection, and executes them safely.
    
    **When to use:** Use this instead of execute_query when you want to ask
    questions in natural language rather than writing SQL directly.
    
    Args:
        question: Your question in natural language (e.g., "Show me patients over 65").
        context: Optional context dictionary with additional information.
        run_full: If True, execute the full query. If False (default), only show preview.
    
    Returns:
        Query results or clarifying questions if the question needs more context.
    """
    dataset = DatasetRegistry.get_active()
    
    # Proactive capability check
    result = _tool_selector.check_compatibility("ask_query", dataset)
    if not result.compatible:
        return result.error_message
    
    # Lazy import to avoid breaking server boot if LLM is not configured
    try:
        from m4.core.tools.ask_query import AskQueryTool
        from m4.llm.providers.gemini_proxy import GeminiProxyClient
        from m4.utils.llm_adapter import LLMAdapter
    except Exception as e:
        return (
            "ask_query is not available: LLM dependencies not configured. "
            "Ensure GEMINI_PROXY_URL is set in your environment.\n"
            f"Details: {type(e).__name__}: {e}"
        )
    
    # Use cached LLM adapter (reused across calls for performance)
    global _llm_adapter_cache
    
    if _llm_adapter_cache is None:
        # Initialize LLM client (may return None if not configured)
        gemini_client = GeminiProxyClient.from_env()
        if gemini_client is None:
            return (
                "ask_query requires LLM configuration. "
                "Please set GEMINI_PROXY_URL environment variable."
            )
        _llm_adapter_cache = LLMAdapter(gemini_client)
    
    llm_adapter = _llm_adapter_cache
    
    # Get the actual tool instance from registry (reuses core business logic)
    exec_tool = ToolRegistry.get("execute_query")
    
    # Create closure that wraps the tool's invoke method
    # This avoids OAuth2 decorator / MCP context re-entry issues
    def _exec_sql(sql: str) -> str:
        return exec_tool.invoke(dataset, ExecuteQueryInput(sql_query=sql)).result
    
    # Initialize and invoke AskQueryTool
    ask_tool = AskQueryTool(llm_adapter=llm_adapter, execute_query_fn=_exec_sql)
    output = ask_tool.invoke(dataset, AskQueryInput(question=question, context=context, run_full=run_full))
    return output.result


# ==========================================
# CLINICAL NOTES TOOLS
# ==========================================


@mcp.tool()
@require_oauth2
def search_notes(
    query: str,
    note_type: str = "all",
    limit: int = 5,
    snippet_length: int = 300,
) -> str:
    """🔍 Search clinical notes by keyword.

    Returns snippets around matches to prevent context overflow.
    Use get_note() to retrieve full text of specific notes.

    **Note types:** 'discharge' (summaries), 'radiology' (reports), or 'all'

    Args:
        query: Search term to find in notes.
        note_type: Type of notes to search ('discharge', 'radiology', or 'all').
        limit: Maximum number of results per note type (default: 5).
        snippet_length: Characters of context around matches (default: 300).

    Returns:
        Matching snippets with note IDs for follow-up retrieval.
    """
    dataset = DatasetRegistry.get_active()

    result = _tool_selector.check_compatibility("search_notes", dataset)
    if not result.compatible:
        return result.error_message

    tool = ToolRegistry.get("search_notes")
    return tool.invoke(
        dataset,
        SearchNotesInput(
            query=query,
            note_type=note_type,
            limit=limit,
            snippet_length=snippet_length,
        ),
    ).result


@mcp.tool()
@require_oauth2
def get_note(note_id: str, max_length: int | None = None) -> str:
    """📄 Retrieve full text of a specific clinical note.

    **Warning:** Clinical notes can be very long. Consider using
    search_notes() first to find relevant notes, or use max_length
    to truncate output.

    Args:
        note_id: The note ID (e.g., from search_notes or list_patient_notes).
        max_length: Optional maximum characters to return (truncates if exceeded).

    Returns:
        Full note text, or truncated version if max_length specified.
    """
    dataset = DatasetRegistry.get_active()

    result = _tool_selector.check_compatibility("get_note", dataset)
    if not result.compatible:
        return result.error_message

    tool = ToolRegistry.get("get_note")
    return tool.invoke(
        dataset,
        GetNoteInput(note_id=note_id, max_length=max_length),
    ).result


@mcp.tool()
@require_oauth2
def list_patient_notes(
    subject_id: int,
    note_type: str = "all",
    limit: int = 20,
) -> str:
    """List available clinical notes for a patient.

    Returns note metadata (IDs, types, lengths) without full text.
    Use get_note(note_id) to retrieve specific notes.

    **Cross-dataset tip:** Get subject_id from MIMIC-IV queries, then
    use it here to find related clinical notes.

    Args:
        subject_id: Patient identifier (same as in MIMIC-IV).
        note_type: Type of notes to list ('discharge', 'radiology', or 'all').
        limit: Maximum notes to return (default: 20).

    Returns:
        List of available notes with metadata for the patient.
    """
    dataset = DatasetRegistry.get_active()

    result = _tool_selector.check_compatibility("list_patient_notes", dataset)
    if not result.compatible:
        return result.error_message

    tool = ToolRegistry.get("list_patient_notes")
    return tool.invoke(
        dataset,
        ListPatientNotesInput(
            subject_id=subject_id,
            note_type=note_type,
            limit=limit,
        ),
    ).result

@mcp.tool()
# @require_oauth2
def extract_query_evidence(
    query: str,
    text: str,
    *,
    return_json: bool = False,
) -> str:
    """Extract evidence for an arbitrary query from a given note text, then decide Yes/No/Unclear.

    This is a *semantic* (LLM-assisted) utility tool meant to complement `search_notes()`:
    - Use `search_notes()` to find candidate notes/snippets cheaply.
    - Use `get_note()` (or other means) to obtain the full note text.
    - Use this tool to determine whether the note supports the query and to extract minimal evidence.

    Args:
        query: The clinical question / concept to look for (free text).
        text: The note text to analyze (full or partial).
        return_json: If True, return a JSON string with structured fields.
            If False (default), return a human-readable formatted string.

    Returns:
        Decision (Yes/No/Unclear) and minimal supporting evidence spans.
    """
    dataset = DatasetRegistry.get_active()

    # Proactive capability check (tool remains registered; compatibility enforced per-call)
    result = _tool_selector.check_compatibility("extract_query_evidence", dataset)
    if not result.compatible:
        return result.error_message

    # Lazy import to avoid breaking server boot before the tool/input class lands.
    # The actual business logic must live in m4.core.tools (per architecture).
    try:
        from m4.core.tools.notes import ExtractQueryEvidenceInput
    except Exception as e:  # pragma: no cover
        return (
            "extract_query_evidence is not available in this build yet. "
            "The MCP surface is prepared, but the underlying tool implementation is missing.\n"
            f"Details: {type(e).__name__}: {e}"
        )

    tool = ToolRegistry.get("extract_query_evidence")
    return tool.invoke(
        dataset,
        ExtractQueryEvidenceInput(
            query=query,
            text=text,
            return_json=return_json,
        ),
    ).result

@mcp.tool()
# @require_oauth2
def extract_query_evidence_from_note(
    note_id: str,
    query: str,
    *,
    return_json: bool = False,
    max_evidence_lines: int = 6,
    max_note_chars: int = 12000,
) -> str:
    """🧠🔒 Extract evidence for a query from a note referenced by note_id (secure; no raw text input).

    This is the recommended secure interface:
    - The caller provides only note_id + query.
    - The server fetches the note text internally.
    - The note text is sent only to Vertex (Gemini proxy).
    - Only decision and minimal evidence are returned.

    Args:
        note_id: The note ID (e.g., from search_notes or list_patient_notes).
        query: The clinical question / concept to check (free text).
        return_json: If True, return a JSON string with structured fields.
        max_evidence_lines: Max evidence spans/lines returned.
        max_note_chars: Defensive cap on note text sent to the LLM.

    Returns:
        Decision (Yes/No/Unclear) and minimal supporting evidence spans.
    """
    dataset = DatasetRegistry.get_active()

    # Proactive capability check
    result = _tool_selector.check_compatibility("extract_query_evidence_from_note", dataset)
    if not result.compatible:
        return result.error_message

    # Lazy import to avoid breaking server boot if tool/input is missing
    try:
        from m4.core.tools.notes import ExtractQueryEvidenceFromNoteInput
    except Exception as e:  # pragma: no cover
        return (
            "extract_query_evidence_from_note is not available in this build yet. "
            "The MCP surface is prepared, but the underlying tool implementation is missing.\n"
            f"Details: {type(e).__name__}: {e}"
        )

    tool = ToolRegistry.get("extract_query_evidence_from_note")
    return tool.invoke(
        dataset,
        ExtractQueryEvidenceFromNoteInput(
            note_id=note_id,
            query=query,
            return_json=return_json,
            max_evidence_lines=max_evidence_lines,
            max_note_chars=max_note_chars,
        ),
    ).result

@mcp.tool()
def debug_which_server() -> str:
    """
    DEBUG: Return the filesystem path of the running mcp_server.py.
    This helps confirm which server instance Claude is actually connected to.
    """
    return __file__

@mcp.tool()
def debug_tool_registry() -> str:
    """DEBUG: list tool names registered in ToolRegistry."""
    return "\n".join(sorted(t.name for t in ToolRegistry.list_all()))



def main():
    """Main entry point for MCP server."""
    mcp.run()


if __name__ == "__main__":
    main()
