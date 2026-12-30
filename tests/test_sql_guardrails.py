import pytest

from sql_guardrails import SQLGuardrailError, validate_sql


def test_allows_valid_select_and_injects_default_limit():
    sql = validate_sql("SELECT category, amount FROM silver_events WHERE amount > 10")
    assert sql.upper().startswith("SELECT")
    assert "LIMIT 100" in sql.upper()


def test_strips_markdown_code_fences_and_semicolon():
    raw = "```sql\nSELECT COUNT(*) FROM gold_anomaly_alerts;\n```"
    sql = validate_sql(raw)
    assert "```" not in sql
    assert sql.endswith("LIMIT 100")


def test_caps_excessive_limit():
    sql = validate_sql("SELECT * FROM silver_events LIMIT 5000", max_limit=50)
    assert "LIMIT 50" in sql.upper()
    assert "5000" not in sql


def test_preserves_smaller_limit():
    sql = validate_sql("SELECT * FROM silver_events LIMIT 5", max_limit=100)
    assert "LIMIT 5" in sql.upper()


def test_allows_cte_and_join_across_allowed_tables():
    query = """
    WITH spikes AS (
        SELECT category, window_start, window_end
        FROM gold_anomaly_alerts
        WHERE alert_reason = 'HIGH_Z_SCORE_SPIKE'
    )
    SELECT sp.category, COUNT(ev.event_id) AS high_events
    FROM spikes sp
    JOIN silver_events ev
      ON ev.category = sp.category
     AND ev.event_ts >= sp.window_start
     AND ev.event_ts < sp.window_end
    GROUP BY sp.category
    """
    sql = validate_sql(query)
    assert "WITH spikes" in sql
    assert "LIMIT 100" in sql.upper()


def test_allows_union_of_allowed_tables():
    query = (
        "SELECT category FROM gold_category_metrics "
        "UNION SELECT category FROM gold_anomaly_alerts"
    )
    sql = validate_sql(query)
    assert "UNION" in sql.upper()
    assert "LIMIT 100" in sql.upper()


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "   ",
        "DROP TABLE silver_events",
        "DELETE FROM silver_events WHERE amount < 10",
        "INSERT INTO silver_events (event_id) VALUES ('x')",
        "UPDATE silver_events SET amount = 0",
        "ALTER TABLE silver_events ADD COLUMN hacked VARCHAR",
        "CREATE TABLE evil (id INT)",
        "PRAGMA table_info('silver_events')",
        "SELECT * FROM silver_events; DROP TABLE silver_events",
        "SELECT * FROM users",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM read_parquet('secret.parquet')",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM glob('*')",
        "SELECT * FROM silver_events LIMIT 0",
        "SELECT * FROM silver_events LIMIT -5",
        "SELECT * FROM silver_events LIMIT (SELECT COUNT(*) FROM silver_events)",
    ],
)
def test_blocks_unsafe_or_disallowed_sql(bad_sql):
    with pytest.raises(SQLGuardrailError):
        validate_sql(bad_sql)