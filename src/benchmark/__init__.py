"""Self-contained access layer to the EPCrisprBenchmark CRISPRi tables."""

from src.benchmark.data import (  # noqa: F401
    ACTIVITY_FEATURES,
    DISTANCE_FEATURE,
    FEATURES_ACTIVITY,
    FEATURES_DISTANCE,
    HELDOUT_URL,
    TRAINING_URL,
    attainable_rho_ceiling,
    enrichment_at_budget,
    ensure_tables,
    leakage_safe_split,
    load_panel,
    normalised_auprc,
    panels_by_cell_type,
)

__all__ = [
    "ACTIVITY_FEATURES",
    "DISTANCE_FEATURE",
    "FEATURES_ACTIVITY",
    "FEATURES_DISTANCE",
    "HELDOUT_URL",
    "TRAINING_URL",
    "attainable_rho_ceiling",
    "enrichment_at_budget",
    "ensure_tables",
    "leakage_safe_split",
    "load_panel",
    "normalised_auprc",
    "panels_by_cell_type",
]
