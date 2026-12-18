"""Unit test of the halo filter used by the pre-specified analysis (synthetic intervals only)."""

import importlib.util
import os

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "run_audit_guarantee",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "analysis", "run_audit_guarantee.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
halo_keep = _mod.halo_keep
split_comps = _mod.split_comps


def test_halo_keep_basic():
    # test element at [100000, 100500) on chr1; halo 25000
    tc, ts, te = np.array(["chr1"]), np.array([100_000]), np.array([100_500])
    pc = np.array(["chr1", "chr1", "chr1", "chr2", "chr1"])
    ps = np.array([60_000, 76_000, 125_501, 100_000, 100_100])
    pe = np.array([60_500, 76_500, 126_000, 100_500, 100_200])
    keep = halo_keep(pc, ps, pe, tc, ts, te, halo=25_000)
    # [60000,60500)+-25000 -> [35000,85500) no overlap; [76000..)->[51000,101500) overlaps;
    # [125501..)->[100501,151000) after test end (100500) -> keep; other chrom keep; inside -> drop
    assert keep.tolist() == [True, False, True, True, False]


def test_halo_keep_nested_intervals():
    # a long early test interval must still be seen after later short ones (running max of ends)
    tc = np.array(["chr1", "chr1"])
    ts = np.array([0, 10_000])
    te = np.array([500_000, 10_100])
    keep = halo_keep(np.array(["chr1"]), np.array([300_000]), np.array([300_100]), tc, ts, te, halo=1_000)
    assert keep.tolist() == [False]


def test_split_comps_respects_clusters_and_fractions():
    rng = np.random.default_rng(0)
    comp = np.repeat(np.arange(300), rng.integers(1, 6, 300))
    part = split_comps(comp, (0.5, 0.25, 0.25), np.random.default_rng(1))
    for c in np.unique(comp):  # a cluster never straddles two parts
        assert len(np.unique(part[comp == c])) == 1
    frac = np.bincount(part) / len(part)
    assert abs(frac[0] - 0.5) < 0.05 and abs(frac[1] - 0.25) < 0.05
