import argparse
import random
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb

CATEGORIES = ["electronics", "fashion", "grocery", "travel", "gaming"]
EVENT_TYPES = ["view", "add_to_cart", "purchase", "refund"]


def create_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("DROP TABLE IF EXISTS gold_anomaly_alerts")
    con.execute("DROP TABLE IF EXISTS gold_category_metrics")
    con.execute("DROP TABLE IF EXISTS silver_events")

    con.execute(
        """
        CREATE TABLE silver_events (
            event_id VARCHAR PRIMARY KEY,
            user_id VARCHAR NOT NULL,
            event_ts TIMESTAMP NOT NULL,
            event_date DATE NOT NULL,
            event_type VARCHAR NOT NULL,
            category VARCHAR NOT NULL,
            device_id VARCHAR,
            amount DOUBLE NOT NULL,
            ingest_ts TIMESTAMP NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE gold_category_metrics (
            event_date DATE NOT NULL,
            window_start TIMESTAMP NOT NULL,
            window_end TIMESTAMP NOT NULL,
            category VARCHAR NOT NULL,
            event_count BIGINT NOT NULL,
            total_amount DOUBLE NOT NULL,
            avg_amount DOUBLE NOT NULL,
            max_amount DOUBLE NOT NULL,
            stddev_amount DOUBLE,
            updated_at TIMESTAMP NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE gold_anomaly_alerts (
            event_date DATE NOT NULL,
            window_start TIMESTAMP NOT NULL,
            window_end TIMESTAMP NOT NULL,
            category VARCHAR NOT NULL,
            event_count BIGINT NOT NULL,
            avg_amount DOUBLE NOT NULL,
            max_amount DOUBLE NOT NULL,
            z_score DOUBLE,
            alert_reason VARCHAR NOT NULL,
            updated_at TIMESTAMP NOT NULL
        )
        """
    )


def seed_synthetic(con: duckdb.DuckDBPyConnection, num_windows: int = 120) -> None:
    rng = random.Random(42)
    base_ts = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc).replace(tzinfo=None)

    silver_rows = []
    metric_rows = []
    alert_rows = []
    event_seq = 1

    for w in range(num_windows):
        ws = base_ts + timedelta(minutes=w * 30)
        we = ws + timedelta(minutes=1)
        event_date = ws.date()

        for cat in CATEGORIES:
            amounts = []
            count = rng.randint(10, 22)
            for _ in range(count):
                amt = round(rng.uniform(12.0, 140.0), 2)
                # Inject ~1.5% spend anomalies
                if rng.random() < 0.015:
                    amt = round(rng.uniform(520.0, 1450.0), 2)
                amounts.append(amt)

                ets = ws + timedelta(seconds=rng.randint(0, 59))
                silver_rows.append(
                    (
                        f"evt_{event_seq:06d}",
                        f"user_{rng.randint(1, 250)}",
                        ets,
                        event_date,
                        rng.choice(EVENT_TYPES),
                        cat,
                        f"dev_{rng.randint(1, 400)}",
                        amt,
                        ets + timedelta(seconds=rng.randint(1, 5)),
                    )
                )
                event_seq += 1

            total_amt = round(sum(amounts), 2)
            avg_amt = round(total_amt / len(amounts), 2)
            max_amt = round(max(amounts), 2)
            std_amt = round(statistics.stdev(amounts), 2) if len(amounts) > 1 else None
            updated_at = we + timedelta(seconds=6)

            metric_rows.append(
                (event_date, ws, we, cat, len(amounts), total_amt, avg_amt, max_amt, std_amt, updated_at)
            )

            z_score = round((max_amt - avg_amt) / std_amt, 2) if std_amt and std_amt > 0 else None
            if (z_score is not None and z_score >= 3.0) or max_amt >= 500.0:
                reason = "HIGH_Z_SCORE_SPIKE" if (z_score is not None and z_score >= 3.0) else "AMOUNT_THRESHOLD_BREACH"
                alert_rows.append(
                    (event_date, ws, we, cat, len(amounts), avg_amt, max_amt, z_score, reason, updated_at)
                )

    con.executemany("INSERT INTO silver_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", silver_rows)
    con.executemany(
        "INSERT INTO gold_category_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        metric_rows,
    )
    con.executemany(
        "INSERT INTO gold_anomaly_alerts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        alert_rows,
    )
    print(
        f"Seeded DuckDB -> silver_events={len(silver_rows):,}, "
        f"gold_category_metrics={len(metric_rows):,}, "
        f"gold_anomaly_alerts={len(alert_rows):,}"
    )


def load_from_project1(con: duckdb.DuckDBPyConnection, lakehouse_dir: Path) -> None:
    from deltalake import DeltaTable

    mapping = {
        "silver_events": lakehouse_dir / "silver" / "events",
        "gold_category_metrics": lakehouse_dir / "gold" / "category_metrics",
        "gold_anomaly_alerts": lakehouse_dir / "gold" / "anomaly_alerts",
    }
    for table_name, delta_path in mapping.items():
        if not (delta_path / "_delta_log").exists():
            raise FileNotFoundError(f"Delta table not found: {delta_path}")
        arrow_tbl = DeltaTable(str(delta_path)).to_pyarrow_table()
        con.register("tmp_arrow", arrow_tbl)
        con.execute(f"DROP TABLE IF EXISTS {table_name}")
        con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM tmp_arrow")
        con.unregister("tmp_arrow")
        print(f"Loaded {table_name} from {delta_path} ({arrow_tbl.num_rows:,} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed local DuckDB for Hybrid-RAG & Text-to-SQL")
    parser.add_argument("--db-path", default="data/lakehouse.duckdb")
    parser.add_argument("--from-lakehouse", default=None, help="Optional path to Project 1 lakehouse_data/")
    args = parser.parse_args()

    db_path = Path(args.db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    try:
        if args.from_lakehouse:
            load_from_project1(con, Path(args.from_lakehouse))
        else:
            create_tables(con)
            seed_synthetic(con)
    finally:
        con.close()


if __name__ == "__main__":
    main()