# Lakehouse SLAs, Anomaly Rules & Incident Runbook

## Alerting Rules
An anomaly alert is written to gold_anomaly_alerts when either condition is met:
1. HIGH_Z_SCORE_SPIKE: z_score >= 3.0 (statistically extreme spike relative to window variance).
2. AMOUNT_THRESHOLD_BREACH: max_amount >= 500.0 USD (triggered even when z_score < 3.0 or stddev_amount is NULL).

## Operational SLAs
- Bronze Ingestion Freshness: <= 2 minutes from Kafka publish to bronze_events commit.
- Silver Watermark Delay: 2 minutes; events arriving later than 2 minutes behind watermark may be dropped.
- Quarantine Rate Threshold: Alert on-call if malformed records in bronze_quarantine exceed 5% of total ingested volume.
- Gold Query Latency Target: Sub-2-second p95 after incremental Liquid Clustering OPTIMIZE (run every 10 micro-batches).

## Incident Response Runbook
- Spike in bronze_quarantine: Inspect error_reason and raw_payload in bronze_quarantine; validate upstream producer schema changes before replaying offsets.
- Duplicate events in Silver: Verify checkpoint integrity and confirm micro-batch deduplication window is running before Delta MERGE.
- Missing Gold windows: Check Silver watermark lag and verify whether upstream events carried stale event_ts values.
- Unexplained HIGH_Z_SCORE_SPIKE: Query gold_anomaly_alerts joined with silver_events on event_date and category to inspect individual high-amount user_id records.