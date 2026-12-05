"""Frozen decision criteria (drift, quality gate, abstention, retraining).

Every threshold the agent acts on lives here as a module-level constant.
This module must never read environment variables or files: runtime
configuration may change connection settings, never decision criteria.
Rationale for each constant is recorded in DECISIONS.md.
"""
