"""
M4 Core Tools - Tool protocol and registry.

This package provides the tool abstraction layer for M4:
- Tool protocol: Interface for all M4 tools
- ToolInput/ToolOutput: Base classes for tool parameters
- ToolRegistry: Registry for managing tools
- ToolSelector: Intelligent tool filtering based on capabilities
- init_tools(): Initialize and register all available tools
"""

import threading

from m4.core.tools.base import Tool, ToolInput, ToolOutput
from m4.core.tools.management import (
    ListDatasetsTool,
    SetDatasetTool,
)
from m4.core.tools.notes import (
    ExtractQueryEvidenceTool,
    ExtractQueryEvidenceFromNoteTool,
    GetNoteTool,
    ListPatientNotesTool,
    SearchNotesTool,
)
from m4.core.tools.registry import CompatibilityResult, ToolRegistry, ToolSelector
from m4.core.tools.tabular import (
    ExecuteQueryTool,
    GetDatabaseSchemaTool,
    GetTableInfoTool,
)

# Track initialization state with thread safety
_tools_lock = threading.Lock()
_tools_initialized = False


def init_tools() -> None:
    """Initialize and register all available tools.

    This function registers all tool classes with the ToolRegistry.
    It is idempotent and thread-safe - calling it multiple times or
    from multiple threads has no additional effect.
    """
    global _tools_initialized

    with _tools_lock:
        # If already initialized and registry is populated, do nothing
        if _tools_initialized and ToolRegistry.list_all():
            return

        # Management tools
        ToolRegistry.register(ListDatasetsTool())
        ToolRegistry.register(SetDatasetTool())

        # Tabular data tools
        ToolRegistry.register(GetDatabaseSchemaTool())
        ToolRegistry.register(GetTableInfoTool())
        ToolRegistry.register(ExecuteQueryTool())

        # Clinical notes tools
        ToolRegistry.register(SearchNotesTool())
        ToolRegistry.register(GetNoteTool())
        ToolRegistry.register(ListPatientNotesTool())
        ToolRegistry.register(ExtractQueryEvidenceTool())
        ToolRegistry.register(ExtractQueryEvidenceFromNoteTool())

        _tools_initialized = True


def reset_tools() -> None:
    """Reset the tool registry and initialization state (for testing)."""
    global _tools_initialized

    with _tools_lock:
        ToolRegistry.reset()
        _tools_initialized = False


__all__ = [
    # Registry / selector
    "CompatibilityResult",
    "ToolRegistry",
    "ToolSelector",
    "init_tools",
    "reset_tools",

    # Base classes
    "Tool",
    "ToolInput",
    "ToolOutput",

    # Management tools
    "ListDatasetsTool",
    "SetDatasetTool",

    # Tabular tools
    "GetDatabaseSchemaTool",
    "GetTableInfoTool",
    "ExecuteQueryTool",

    # Notes tools
    "SearchNotesTool",
    "GetNoteTool",
    "ListPatientNotesTool",
    "ExtractQueryEvidenceTool",
    "ExtractQueryEvidenceFromNoteTool",
]
