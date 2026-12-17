"""Loader, feature blocks and evaluation primitives for the EPCrisprBenchmark panels.

The two released CRISPRi tables (Gschwind et al., *Nature* 2026;657:179-190,
doi:10.1038/s41586-026-10781-4, distributed with
``EngreitzLab/CRISPR_comparison``) are fetched on demand into ``data/raw/`` and
cached, so every experiment in ``scripts/`` runs end-to-end from a clean clone
with no manual download step.

Both tables carry, for every element-gene pair, the chromatin activity of the
perturbed element **measured in the cell type the pair was assayed in**
(H3K27ac / DNase / CTCF / H3K27me3 / H3K4me1 RPM and genome-wide percentiles).
That provenance is what :mod:`scripts.exp1_provenance_and_ceiling` manipulates:
"context-matched" features are the ones shipped with the pair, "stale" features
are activity values taken from the training cell type instead.

Evaluation primitives exported here deliberately avoid raw Spearman rho and raw
average precision as headline numbers: both depend on the composition of the
panel they are computed on, so panels with different hit prevalence and
different measurement power are not comparable. Use
:func:`enrichment_at_budget` (precision at a screening budget, divided by the
panel's hit rate), :func:`normalised_auprc` (AUPRC divided by the hit rate) and
:func:`attainable_rho_ceiling` (the Spearman rho a perfect significance oracle
would reach on that panel) instead.

Project-relative usage::

    from src.benchmark import ensure_tables, load_panel, leakage_safe_split
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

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

_BASE = (
    "https://raw.githubusercontent.com/EngreitzLab/CRISPR_comparison/main/"
    "resources/crispr_data"
)
TRAINING_URL = f"{_BASE}/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz"
HELDOUT_URL = f"{_BASE}/EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz"

#: Cell-type-matched chromatin activity of the perturbed element.
ACTIVITY_FEATURES: Tuple[str, ...] = (
    "H3K27ac_peak_overlap",
    "H3K27ac.RPM",
    "H3K27ac.percentile",
    "H3K27ac.RPM.expandedRegion",
    "H3K27ac.expandedRegion.percentile",
    "DHS.RPM",
    "DHS.percentile",
    "CTCF_peak_overlap",
    "CTCF.RPM",
    "H3K27me3_peak_overlap",
    "H3K27me3.RPM",
    "H3K4me1_peak_overlap",
    "H3K4me1.RPM",
)
DISTANCE_FEATURE: str = "log_dist"

#: Feature blocks used throughout the experiments.
FEATURES_DISTANCE: List[str] = [DISTANCE_FEATURE]
FEATURES_ACTIVITY: List[str] = [DISTANCE_FEATURE, *ACTIVITY_FEATURES]

_POWER_COLUMNS: Tuple[str, ...] = (
    "PowerAtEffectSize10",
    "PowerAtEffectSize15",
    "PowerAtEffectSize20",
    "PowerAtEffectSize25",
    "PowerAtEffectSize50",
)

_ELEMENT_KEYS: List[str] = ["chrom", "chromStart", "chromEnd"]


def ensure_tables(data_dir: Path) -> Dict[str, Path]:
    """Download (once) and return the paths of the two benchmark tables.

    Args:
        data_dir: directory the ``.tsv.gz`` tables are cached in; created if
            missing.

    Returns:
        Mapping ``{"training": path, "heldout": path}``.

    Raises:
        RuntimeError: if a download yields an implausibly small file (the
            usual symptom of a proxy error page served in place of the data).
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Path] = {}
    for key, url in (("training", TRAINING_URL), ("heldout", HELDOUT_URL)):
        dest = data_dir / url.rsplit("/", 1)[-1]
        if not dest.exists() or dest.stat().st_size < 50_000:
            urllib.request.urlretrieve(url, dest)  # noqa: S310 - fixed https URL
        if dest.stat().st_size < 50_000:
            raise RuntimeError(
                f"Downloaded {dest.name} is only {dest.stat().st_size} bytes; "
                "expected a gzipped TSV. Check network access to raw.githubusercontent.com."
            )
        out[key] = dest
    return out


def load_panel(path: Path) -> pd.DataFrame:
    """Load one benchmark table, keeping valid pairs with a measured effect.

    Adds the derived columns used by every experiment: ``y`` (signed effect
    size), ``absy`` (its magnitude, the ranking target), ``sig`` (the
    benchmark's significance call) and ``log_dist`` (log10 bp to the measured
    gene's TSS).

    Args:
        path: path to a ``EPCrisprBenchmark_*.tsv.gz`` table.

    Returns:
        Row-filtered, type-coerced DataFrame with a fresh RangeIndex.
    """
    frame = pd.read_csv(path, sep="\t", low_memory=False)
    frame = frame[frame["ValidConnection"].astype(str).str.upper().eq("TRUE")].copy()
    frame["y"] = pd.to_numeric(frame["EffectSize"], errors="coerce")
    frame["absy"] = frame["y"].abs()
    frame["sig"] = frame["Significant"].astype(str).str.upper().eq("TRUE")
    frame["log_dist"] = np.log10(
        pd.to_numeric(frame["distanceToTSS"], errors="coerce").abs() + 1.0
    )
    for column in (*ACTIVITY_FEATURES, *_POWER_COLUMNS):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["element_id"] = (
        frame["chrom"].astype(str)
        + ":"
        + frame["chromStart"].astype(str)
        + "-"
        + frame["chromEnd"].astype(str)
    )
    return frame[frame["y"].notna()].reset_index(drop=True)


def panels_by_cell_type(heldout: pd.DataFrame, min_pairs: int = 50) -> List[Tuple[str, pd.DataFrame]]:
    """Split the held-out table into one evaluation panel per cell type.

    Args:
        heldout: frame returned by :func:`load_panel` on the held-out table.
        min_pairs: panels smaller than this are dropped as uninformative.

    Returns:
        ``[(cell_type, frame), ...]`` sorted by cell type, each frame reindexed.
    """
    panels: List[Tuple[str, pd.DataFrame]] = []
    for cell_type, frame in heldout.groupby("CellType"):
        if len(frame) < min_pairs:
            continue
        panels.append((str(cell_type), frame.reset_index(drop=True)))
    return sorted(panels, key=lambda item: item[0])


def leakage_safe_split(
    training: pd.DataFrame,
    target_fraction: float = 0.15,
    halo_bp: int = 25_000,
    max_iterations: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Chromosome-holdout split with halo deconfliction of borderline elements.

    Whole chromosomes are moved to the test side (largest first) until they
    hold at least ``target_fraction`` of the pairs; then any training element
    lying within ``halo_bp`` of a test element is iteratively moved to the test
    side, until :func:`src.utils.leakage.check_halo_overlap` reports none. The
    halo matters because a frozen sequence model's receptive field, and the
    local chromatin signal itself, extend far beyond the perturbed element.

    Args:
        training: frame returned by :func:`load_panel` on the training table.
        target_fraction: minimum share of pairs placed on the test side.
        halo_bp: exclusion radius around each test element.
        max_iterations: cap on halo-cleaning rounds.

    Returns:
        ``(train_frame, test_frame, heldout_chromosomes)``.
    """
    from src.utils.leakage import check_halo_overlap

    elements = (
        training.groupby(_ELEMENT_KEYS, as_index=False)
        .size()
        .rename(columns={"size": "n_pairs"})
    )
    per_chrom = elements.groupby("chrom")["n_pairs"].sum().sort_values(ascending=False)
    total = int(per_chrom.sum())
    heldout_chroms: List[str] = []
    accumulated = 0
    for chrom, n_pairs in per_chrom.items():
        if accumulated / total >= target_fraction:
            break
        heldout_chroms.append(str(chrom))
        accumulated += int(n_pairs)

    test_elements = elements[elements["chrom"].isin(heldout_chroms)]
    train_elements = elements[~elements["chrom"].isin(heldout_chroms)]
    for _ in range(max_iterations):
        violations = check_halo_overlap(
            list(zip(train_elements["chrom"], train_elements["chromStart"], train_elements["chromEnd"])),
            list(zip(test_elements["chrom"], test_elements["chromStart"], test_elements["chromEnd"])),
            halo_bp=halo_bp,
        )
        if not violations:
            break
        offending = {(v.chrom, v.train_start, v.train_end) for v in violations}
        normalised = pd.Series(
            [
                (str(c)[3:] if str(c).lower().startswith("chr") else str(c), int(s), int(e))
                for c, s, e in zip(
                    train_elements["chrom"], train_elements["chromStart"], train_elements["chromEnd"]
                )
            ],
            index=train_elements.index,
        )
        moving = normalised.isin(offending)
        if not bool(moving.any()):
            break
        test_elements = pd.concat([test_elements, train_elements[moving]])
        train_elements = train_elements[~moving]

    test_index = test_elements.set_index(_ELEMENT_KEYS).index
    is_test = training.set_index(_ELEMENT_KEYS).index.isin(test_index)
    return (
        training[~is_test].reset_index(drop=True),
        training[is_test].reset_index(drop=True),
        heldout_chroms,
    )


def enrichment_at_budget(
    significant: Sequence[bool], score: Sequence[float], budget: float = 0.02, min_k: int = 10
) -> float:
    """Precision among the top-scoring ``budget`` share, divided by the hit rate.

    This is the quantity a screening campaign actually experiences: "if I can
    assay 2% of the candidates, how many more hits do I get than by assaying
    2% at random?". Dividing by the panel's own hit rate makes panels with
    different prevalence directly comparable.

    Args:
        significant: boolean hit mask.
        score: ranking score (higher = assay sooner).
        budget: share of the panel that can be assayed.
        min_k: floor on the number of ranked candidates, for small panels.

    Returns:
        Fold enrichment over the panel base rate (1.0 = no better than random).
    """
    hits = np.asarray(significant, dtype=bool)
    values = np.asarray(score, dtype=float)
    if hits.size == 0:
        return float("nan")
    k = max(min_k, int(budget * hits.size))
    k = min(k, hits.size)
    order = np.argsort(-values, kind="mergesort")[:k]
    base_rate = float(hits.mean())
    if base_rate <= 0.0:
        return float("nan")
    return float(hits[order].mean()) / base_rate


def normalised_auprc(significant: Sequence[bool], score: Sequence[float]) -> float:
    """Average precision divided by the panel's hit rate (lift over random).

    Raw AUPRC is bounded below by the hit rate, which ranges from 1.8% to 31%
    across the benchmark's cell types; the normalised value is comparable
    across panels (1.0 = no better than random).
    """
    from sklearn.metrics import average_precision_score

    hits = np.asarray(significant, dtype=bool)
    base_rate = float(hits.mean())
    if base_rate <= 0.0 or hits.all():
        return float("nan")
    return float(average_precision_score(hits, np.asarray(score, dtype=float))) / base_rate


def attainable_rho_ceiling(significant: Sequence[bool], abs_effect: Sequence[float]) -> float:
    """Spearman rho a perfect significance oracle attains on this panel.

    A model that ranks element-gene pairs can at best recover the ordering
    information carried by the binary significance call; everything below that
    call is measurement noise on ``|EffectSize|``. The oracle's rho therefore
    bounds what any classifier-like predictor can reach, and it varies by a
    factor of ~4 across the benchmark's panels, which is why raw rho values are
    not comparable between cell types.

    Args:
        significant: boolean hit mask.
        abs_effect: measured ``|EffectSize|`` per pair.

    Returns:
        Spearman rho between the significance indicator and ``|EffectSize|``.
    """
    hits = pd.Series(np.asarray(significant, dtype=float))
    effect = pd.Series(np.asarray(abs_effect, dtype=float))
    return float(hits.rank().corr(effect.rank()))
