"""Ask Query Tool - Natural language question to SQL query execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from m4.core.datasets import DatasetDefinition, Modality
from m4.core.tools.base import Tool, ToolInput, ToolOutput
from m4.skills.context_inspector import ContextInspectorSkill
from m4.utils.llm_adapter import LLMAdapter


def _prompt_generate_sql(question: str, ctx: Dict[str, Any], schema_hint: str = "") -> str:
    """Build a prompt for SQL generation."""
    return f"""
You are a careful data analyst. Write a single SQL query to answer the user's question.

User question:
{question}

Context (JSON-like):
{ctx}

Schema hint (optional):
{schema_hint}

Requirements:
- Output ONLY SQL. No markdown, no explanation.
- Prefer simple, correct queries.
- If the question is ambiguous, return a best-effort query that matches the given context.
""".strip()


def _prompt_repair_sql(sql: str, error_msg: str, ctx: Dict[str, Any], schema_hint: str = "") -> str:
    """Build a prompt for SQL repair."""
    return f"""
You are an expert SQL fixer. The SQL below failed. Fix it.

Failed SQL:
{sql}

Error message:
{error_msg}

Context:
{ctx}

Schema hint (optional):
{schema_hint}

Return ONLY the corrected SQL. No markdown, no explanation.
""".strip()


@dataclass
class AskQueryInput(ToolInput):
    """Input for ask_query tool."""

    question: str
    context: Optional[Dict[str, Any]] = None
    run_full: bool = False


# Note: Using ToolOutput directly with metadata for additional fields
# to maintain compatibility with M4 Tool protocol


class AskQueryTool:
    """
    Tool for answering natural language questions with SQL query execution.
    
    Uses ContextInspectorSkill to decide if a question is executable,
    then generates SQL, runs a preview, and optionally executes the full query.
    """

    name = "ask_query"
    description = (
        "Answer a natural language question by generating and executing SQL queries. "
        "Returns clarifying questions if the question lacks sufficient context."
    )
    input_model = AskQueryInput
    output_model = ToolOutput

    required_modalities: frozenset[Modality] = frozenset({Modality.TABULAR})
    supported_datasets: frozenset[str] | None = None

    def __init__(self, llm_adapter: LLMAdapter, execute_query_fn):
        """Initialize the tool.
        
        Args:
            llm_adapter: An LLMAdapter instance for LLM calls.
            execute_query_fn: A callable that executes SQL queries and returns results as string.
                             Should accept (sql_query: str) -> str.
        """
        self.llm = llm_adapter
        self.inspector = ContextInspectorSkill(self.llm)
        self.execute_query = execute_query_fn

    def invoke(self, dataset: DatasetDefinition, params: AskQueryInput) -> ToolOutput:
        """Process a natural language question and execute it as SQL.
        
        Args:
            dataset: The dataset to query.
            params: AskQueryInput containing question, context, and options.
            
        Returns:
            ToolOutput with query results or clarifying questions.
        """
        context = params.context or {}
        question = params.question

        # 1) Context inspection (LLM → JSON)
        inspection = self.inspector.inspect(question, context)

        if not inspection.is_executable:
            msg = "To run this query, I need a bit more detail:\n"
            for q in inspection.clarifying_questions:
                msg += f"- {q}\n"
            return ToolOutput(
                result=msg,
                metadata={"status": "needs_clarification"},
            )

        # 2) SQL generation
        schema_hint = context.get("schema_hint", "")
        sql_prompt = _prompt_generate_sql(question, context, schema_hint=schema_hint)
        try:
            sql_raw = self.llm.complete(sql_prompt, temperature=0.0).strip()
            # Clean up SQL: remove markdown code fences if present
            if sql_raw.startswith("```"):
                lines = sql_raw.split("\n")
                sql = "\n".join(lines[1:-1]) if len(lines) > 2 else sql_raw
            else:
                sql = sql_raw
            sql = sql.rstrip(";").strip() + ";"
        except Exception as e:
            return ToolOutput(
                result=f"Failed to generate SQL: {str(e)}",
                metadata={"status": "error"},
            )

        # 3) Preview first (probe)
        preview_sql = f"SELECT * FROM ({sql.rstrip(';')}) t LIMIT 20;"
        try:
            preview = self.execute_query(preview_sql)
        except Exception as e:
            # 4) Repair loop (max 2 tries)
            error_msg = str(e)
            for attempt in range(2):
                try:
                    repair_prompt = _prompt_repair_sql(sql, error_msg, context, schema_hint=schema_hint)
                    sql_raw = self.llm.complete(repair_prompt, temperature=0.0).strip()
                    # Clean up SQL: remove markdown code fences if present
                    if sql_raw.startswith("```"):
                        lines = sql_raw.split("\n")
                        sql = "\n".join(lines[1:-1]) if len(lines) > 2 else sql_raw
                    else:
                        sql = sql_raw
                    sql = sql.rstrip(";").strip() + ";"
                    preview_sql = f"SELECT * FROM ({sql.rstrip(';')}) t LIMIT 20;"
                    preview = self.execute_query(preview_sql)
                    break
                except Exception as e2:
                    error_msg = str(e2)
                    if attempt == 1:  # Last attempt
                        return ToolOutput(
                            result=f"Failed to execute query even after repair attempts. Last error: {error_msg}",
                            metadata={"status": "error", "sql": sql, "preview_sql": preview_sql},
                        )
            else:
                return ToolOutput(
                    result=f"Failed to execute query even after repair attempts. Last error: {error_msg}",
                    metadata={"status": "error", "sql": sql, "preview_sql": preview_sql},
                )

        # 5) Optionally run full query
        result = None
        if params.run_full:
            try:
                result = self.execute_query(sql)
            except Exception as e:
                return ToolOutput(
                    result=f"Preview succeeded, but full query failed: {str(e)}",
                    metadata={
                        "status": "error",
                        "sql": sql,
                        "preview_sql": preview_sql,
                        "preview": preview,
                    },
                )

        # Format success message
        result_msg = "Query prepared and executed."
        if result:
            result_msg += f"\n\nFull results:\n{result}"
        else:
            result_msg += f"\n\nPreview (first 20 rows):\n{preview}"

        return ToolOutput(
            result=result_msg,
            metadata={
                "status": "ok",
                "sql": sql,
                "preview_sql": preview_sql,
                "preview": preview,
                "full_result": result,
            },
        )

    def is_compatible(self, dataset: DatasetDefinition) -> bool:
        """Check compatibility."""
        if self.supported_datasets and dataset.name not in self.supported_datasets:
            return False
        if not self.required_modalities.issubset(dataset.modalities):
            return False
        return True
