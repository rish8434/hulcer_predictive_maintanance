# Plant reliability: one-page operational runbook

| Incident and symptom | Inspect | Mitigation and verification |
|---|---|---|
| Sensor schema break or suspected unit conversion | /v1/metrics quarantined_batch_count; correlated JSON trace verdict SCHEMA_PIPELINE_FAULT and offending columns | Stop ingestion from the source, correct upstream units/schema; rerun preset or corrected upload. Verify healthy response before resuming. Never force-score the quarantined file. |
| Flag-rate spike with seasonal or covariate shift | /v1/metrics rolling_flag_rate, training_positive_rate; inspect per-sensor PSI and KS in batch response; compare temperature with season and delayed labels | Keep valid batches scoring; review seasonal context, compare baseline and matured labels, investigate feature/label changes. Do not retrain on a drift p-value alone. |
| Bad release, LLM failure or error spike | /healthz, /v1/meta, /v1/metrics p95_latency_ms and llm_fallback_count; trace model_version/generation_mode | Keep deterministic fallback enabled. For bad release run python -m scripts.rollback v1 --url SERVICE_URL with ADMIN_TOKEN set. Recheck meta and score a known preset; restore v2 only after validation. |

**Proposed operating alert thresholds** (tune with real operational data): p95 scoring latency >300 ms at 30 concurrent requests; >=3 quarantined batches in 10 minutes; rolling flag rate >3x training positive rate for 100+ readings.

**Safety:** no real sensor data or secrets in logs, do not expose ADMIN_TOKEN in UI, and treat the risk flag as technician advice. Memory-only counters reset on host restart; forward logs to a durable sink for a real deployment.
