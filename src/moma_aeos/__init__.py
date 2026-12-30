"""Clean, reproducible MOMA-DRL package for MO-AEOSSP (TAES-2026-0534)."""
from .data import Instance, build_instance, build_rich_subset, load_raw_scenario, load_satellite_elements
from .model import QUALITY_MAPS, ObsRecord, evaluate_schedule, scalar_potential, verify_schedule
from .metrics import (
    dominance_counts,
    holm_bonferroni,
    hypervolume_2d,
    igd,
    nondominated,
    r2_indicator,
    spacing,
    supported_mask,
    wilcoxon_paired_or_onesample,
)

__all__ = [
    "Instance",
    "build_instance",
    "build_rich_subset",
    "load_raw_scenario",
    "load_satellite_elements",
    "QUALITY_MAPS",
    "ObsRecord",
    "evaluate_schedule",
    "scalar_potential",
    "verify_schedule",
    "dominance_counts",
    "holm_bonferroni",
    "hypervolume_2d",
    "igd",
    "nondominated",
    "r2_indicator",
    "spacing",
    "supported_mask",
    "wilcoxon_paired_or_onesample",
]
