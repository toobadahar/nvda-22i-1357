"""Prometheus metrics (required names from the README plus a few extras).

Every labelled series is initialised at import so /metrics is useful before the first event.
"""

from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS = Counter("nvda_predictions", "Accepted prediction records", ["status"])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures", "Snapshots failing data validation")
DRIFT_DETECTED = Gauge("nvda_drift_detected", "1 if the latest drift check detected drift")
RETRAINS = Counter("nvda_model_retrains", "Retraining attempts by outcome", ["outcome"])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing time excluding polling",
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 90))
SUBMISSION_FAILURES = Counter("nvda_submission_failures", "Failed prediction submission attempts")

# extras
MODEL_INFO = Gauge("nvda_model_info", "Serving model (value 1)", ["model_version"])
MODEL_TRAINED_THROUGH = Gauge("nvda_model_trained_through_timestamp_seconds",
                              "trained_through of the serving model as a unix timestamp")
LAST_EVENT = Gauge("nvda_last_event_timestamp_seconds", "Unix time the last event was processed")
OUTBOX_DEPTH = Gauge("nvda_evidence_outbox_depth", "Evidence records waiting for upload")
QUARANTINED_BARS = Gauge("nvda_quarantined_bars", "Bars quarantined in the latest snapshot")
RETRAIN_BLOCKED = Counter("nvda_retrain_blocked", "Retrain attempts blocked by insufficient data")

for status in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS.labels(status=status)
for outcome in ("promoted", "rejected", "failed"):
    RETRAINS.labels(outcome=outcome)
DRIFT_DETECTED.set(0)
