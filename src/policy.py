"""Frozen decision criteria (drift, quality gate, abstention, retraining).

Every threshold the agent acts on lives here as a module-level constant.
This module must never read environment variables or files: runtime
configuration may change connection settings, never decision criteria.
Rationale for each constant is recorded in DECISIONS.md.
"""

# Baseline (matches the instructor scoring rule)
BASELINE_WINDOW = 60
BASELINE_CLIP = (0.05, 0.95)

# Features / training
FEATURE_MIN_HISTORY = 21          # rows needed before the first complete feature row
MIN_TRAIN_LABELS = 250            # minimum labelled rows to fit a model
WALK_FORWARD_STEP = 20            # refit every 20 sessions in walk-forward evaluation
LOGREG_C = 0.1                    # strong L2 regularisation
SHRINK_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)  # p = baseline + lambda * (p_model - baseline)

# Quality gate for a candidate model
GATE_MIN_EVAL = 100               # minimum walk-forward predictions behind the decision
GATE_MAX_BRIER_RATIO = 1.0        # candidate Brier <= baseline Brier on the same rows
GATE_INCUMBENT_TOLERANCE = 0.002  # candidate Brier <= incumbent Brier + tolerance
