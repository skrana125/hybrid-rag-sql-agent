import re

import sqlglot
from sqlglot import exp

from config import ALLOWED_TABLES, MAX_SQL_LIMIT

FORBIDDEN_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Alter",
    "Create",
    "TruncateTable",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Copy",
    "Export",
    "Grant",
    "Revoke",
)
FORBIDDEN_NODE_TYPES = tuple(
    cls for name in FORBIDDEN_NODE_NAMES if (cls := getattr(exp, name, None)) is not None
)

FORBIDDEN_FUNCTIONS = frozenset(
    {
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_text",
        "read_blob",
        "glob",
        "delta_scan",
        "sqlite_scan",
        "postgres_scan",
        "mysql_scan",
        "parquet_scan",
        "csv_scan",
    }
)


class SQLGuardrailError(ValueError):
    """Raised when generated SQL violates safety, schema, or read-only rules."""


def extract_sql_from_llm(raw_text: str) -> str:
    """Strips markdown fences and returns the raw SQL text."""
    text = raw_text.strip()
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        text = match.group(1).strip()
    return text.rstrip(";").strip()


def validate_sql(
    raw_sql: str,
    allowed_tables: frozenset[str] = ALLOWED_TABLES,
    max_limit: int = MAX_SQL_LIMIT,
) -> str:
    sql = extract_sql_from_llm(raw_sql)
    if not sql:
        raise SQLGuardrailError("Empty SQL query.")

    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.ParseError as exc:
        raise SQLGuardrailError(f"SQL parse error: {exc}") from exc

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise SQLGuardrailError(f"Exactly one SQL statement is required (got {len(statements)}).")

    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        raise SQLGuardrailError(f"Only read-only SELECT/UNION queries are allowed (got {type(stmt).__name__}).")

    for node_type in FORBIDDEN_NODE_TYPES:
        if stmt.find(node_type) is not None:
            raise SQLGuardrailError(f"Forbidden SQL operation detected: {node_type.__name__}.")

    for func in stmt.find_all(exp.Anonymous):
        if func.name.lower() in FORBIDDEN_FUNCTIONS:
            raise SQLGuardrailError(f"Forbidden function call: {func.name}.")

    for func in stmt.find_all(exp.Func):
        if func.sql_name().lower() in FORBIDDEN_FUNCTIONS:
            raise SQLGuardrailError(f"Forbidden function call: {func.sql_name()}.")

    cte_names = {cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE) if cte.alias_or_name}
    allowed_lower = {t.lower() for t in allowed_tables}

    for table in stmt.find_all(exp.Table):
        name = (table.name or "").strip().lower()
        if not name:
            continue
        if name in FORBIDDEN_FUNCTIONS:
            raise SQLGuardrailError(f"Forbidden table function: {name}.")
        if not table.db and not table.catalog and name in cte_names:
            continue
        if table.catalog or (table.db and table.db.lower() != "main"):
            raise SQLGuardrailError(f"External schema/catalog access is blocked: {table.sql(dialect='duckdb')}.")
        if name not in allowed_lower:
            raise SQLGuardrailError(
                f"Table '{name}' is not in the allowlist {sorted(allowed_lower)}."
            )

    limit_node = stmt.args.get("limit")
    if limit_node is None:
        stmt = stmt.limit(max_limit)
    else:
        expr = limit_node.expression
        if isinstance(expr, exp.Literal) and expr.is_int:
            val = int(expr.this)
            if val <= 0:
                raise SQLGuardrailError("LIMIT must be a positive integer.")
            if val > max_limit:
                stmt = stmt.limit(max_limit)
        else:
            raise SQLGuardrailError("LIMIT clause must be a positive integer literal.")

    return stmt.sql(dialect="duckdb")