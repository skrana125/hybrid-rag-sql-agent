# Medallion Lakehouse Schema & Metric Definitions

## Silver Layer: silver_events
Stores deduplicated clickstream and transaction events after Bronze schema enforcement and watermarking.
- event_id (VARCHAR): Unique event identifier; deduplicated via insert-only Delta MERGE.
- user_id (VARCHAR): Customer or actor identifier.
- event_ts (TIMESTAMP): Event-time UTC timestamp used for 2-minute watermarking.
- event_date (DATE): Event date used for Liquid Clustering.
- event_type (VARCHAR): One of view, add_to_cart, purchase, or refund.
- category (VARCHAR): Product category (electronics, fashion, grocery, travel, gaming).
- device_id (VARCHAR): Client device identifier (nullable).
- amount (DOUBLE): Transaction or event value in USD.
- ingest_ts (TIMESTAMP): Pipeline ingestion UTC timestamp.

## Gold Layer: gold_category_metrics
1-minute tumbling window rollups per category, Liquid-Clustered by (event_date, category).
- event_date, window_start, window_end, category: Window grain keys.
- event_count (BIGINT): Number of events inside the 1-minute window.
- total_amount (DOUBLE): Sum of event amounts in USD.
- avg_amount (DOUBLE): Mean amount in USD.
- max_amount (DOUBLE): Highest single event amount in USD.
- stddev_amount (DOUBLE): Standard deviation of amounts in the window (NULL if event_count = 1).
- updated_at (TIMESTAMP): Last MERGE timestamp.

## Gold Layer: gold_anomaly_alerts
Stores flagged category windows where spend anomalies breached alerting rules.
- Contains event_date, window_start, window_end, category, event_count, avg_amount, max_amount, z_score, alert_reason, updated_at.
- z_score is computed as (max_amount - avg_amount) / stddev_amount when stddev_amount > 0.