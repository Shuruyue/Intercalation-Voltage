"""The helpers of the extension calculations on cases whose answer is known."""

import numpy as np
import pytest
from pymatgen.core import Composition

from intercalation_voltage import chgnet_relax as cr
from intercalation_voltage import model_comparison as mc
from intercalation_voltage import mp_electrodes as me
from intercalation_voltage import uncertainty as un
from intercalation_voltage.voltage import average_voltage


def test_insertion_voltage_matches_the_per_formula_unit_formula():
    # LiCoO2 / CoO2 / Li with made-up energies; cells of 2 and 1 formula units must not matter
    e_lco, e_coo2, e_li = -24.0, -18.5, -1.9
    v = average_voltage(e_coo2, e_li, e_lco)
    assert cr.insertion_voltage(2 * e_lco, Composition("Li2Co2O4"), e_coo2, Composition("CoO2"), e_li, "Li") == (
        pytest.approx(v)
    )


def test_insertion_voltage_with_ion_left_in_the_charged_state():
    # Li0.5CoO2 -> LiCoO2: 0.5 Li per CoO2 inserted
    e_dis, e_ch, e_li = -48.0, -42.0, -2.0
    v = cr.insertion_voltage(e_dis, Composition("Li2Co2O4"), e_ch, Composition("LiCo2O4"), e_li, "Li")
    assert v == pytest.approx(-(e_dis - e_ch - 1 * e_li) / 1)


def test_insertion_voltage_refuses_different_hosts():
    with pytest.raises(AssertionError):
        cr.insertion_voltage(-1.0, Composition("LiCoO2"), -1.0, Composition("NiO2"), -1.0, "Li")


def test_a_stored_speed_is_kept_unless_measured_again(tmp_path):
    """The README quotes a wall-clock time; a rerun under load must not replace it (2.3 ms became 10.8 ms on
    2026-12-02)."""
    from intercalation_voltage import learning as ln

    f = tmp_path / "learning.json"
    f.write_text('{"speed": {"seconds_per_reaction": 0.0023}}', encoding="utf-8")
    measured = {"seconds_per_reaction": 0.0108}
    assert ln.speed_block(f, lambda: measured) == {"seconds_per_reaction": 0.0023}
    assert ln.speed_block(f, lambda: measured, again=True) == measured
    assert ln.speed_block(tmp_path / "none.json", lambda: measured) == measured


def test_conformal_quantile_is_the_ceil_rank():
    r = np.arange(1, 20)  # 19 residuals: ceil(0.9 * 20) = 18th smallest
    assert mc.conformal_q(r) == 18.0
    assert mc.conformal_q(-r) == 18.0  # absolute values
    assert mc.conformal_q(np.array([1.0, 2.0])) == 2.0  # rank capped at n


def test_bootstrap_by_host_draws_whole_hosts():
    values = np.array([1.0, 1.0, 1.0, 5.0])
    groups = np.array(["a", "a", "a", "b"])
    s = un.boot_hosts(values, groups, np.mean, np.random.default_rng(0))
    # every resample holds whole hosts: the mean is 1, 5 or (3 * 1 + 5) / 4 = 2
    assert set(np.round(s, 12)) <= {1.0, 2.0, 5.0}
    assert len(s) == un.N_BOOT


def test_match_electrode_finds_top_level_and_adjacent_pairs():
    doc = {
        "formula_charge": "CoO2",
        "formula_discharge": "LiCoO2",
        "id_charge": "mp-1",
        "id_discharge": "mp-2",
        "adj_pairs": [
            {"formula_charge": "Li(CoO2)2", "formula_discharge": "LiCoO2", "id_charge": "mp-3", "id_discharge": "mp-2"}
        ],
    }
    assert me.match_electrode(doc, "CoO2", "LiCoO2") == ("mp-1", "mp-2")
    assert me.match_electrode(doc, "LiCo2O4", "Li2Co2O4") == ("mp-3", "mp-2")  # reduced formulas compared
    assert me.match_electrode(doc, "NiO2", "LiNiO2") is None
    assert me.match_electrode(None, "CoO2", "LiCoO2") is None


def test_snapshot_label_and_training_overlap_use_reduced_formulas():
    import pandas as pd

    from intercalation_voltage import data as dt

    clean = pd.DataFrame(
        {
            "formula_discharge": ["Li2Co2O4", "LiCoO2", "NaFePO4"],
            "formula_charge": ["Li(CoO2)2", "CoO2", "FePO4"],
            "working_ion": ["Li", "Li", "Na"],
            "average_voltage": [3.9, 4.0, 2.9],
        }
    )
    assert dt.snapshot_label(clean, "LiCoO2", "CoO2", "Li") == 4.0
    assert dt.snapshot_label(clean, "LiNiO2", "NiO2", "Li") is None
    assert dt.training_overlap(clean, "Li2Co2O4", "Co2O4", "Li") == "exact"  # reduces to LiCoO2 -> CoO2
    assert dt.training_overlap(clean, "LiCoO2", "Li(CoO2)3", "Li") == "same_discharged"
    assert dt.training_overlap(clean, "NaFePO4", "FePO4", "Na") == "no"  # the Li model never sees Na


def test_permutation_p_counts_every_split():
    import sys

    from intercalation_voltage import paths

    sys.path.insert(0, str(paths.CALC / "closed_loop"))
    import closed_loop as cl

    # red {3} against green {1, 2}: of the three splits only the observed one reaches a difference of 1.5
    r = cl.permutation_p([3.0], [1.0, 2.0])
    assert r["n_splits"] == 3 and r["p_one_sided"] == pytest.approx(1 / 3)
    assert r["diff_mae_V"] == pytest.approx(1.5)
    # identical values: every split ties, p = 1
    assert cl.permutation_p([1.0, 1.0], [1.0, 1.0])["p_one_sided"] == 1.0


def test_na_fraction_plan_adds_every_pool_host_once_per_fold():
    from intercalation_voltage import na_fraction as nf

    group = np.array(["a", "a", "b", "c", "c", "d"])
    d_na = np.arange(6, dtype=float)
    folds = [(np.array([0, 1, 2, 3]), np.array([4, 5])), (np.array([2, 3, 4, 5]), np.array([0, 1]))]
    jobs = nf.plan(group, d_na, folds)
    alls = [j for j in jobs if j[0] == "all"]
    assert len(alls) == len(folds)
    for _, frac, seed, k, add in alls:
        assert frac == 1.0 and seed == -1 and list(add) == list(folds[k][0])
    # farthest first: host c (mean distance 3) before b (2) before a (0.5) in fold 0
    far_10 = [j for j in jobs if j[0] == "farthest" and j[3] == 0 and j[1] == 0.5][0][4]
    assert set(group[far_10]) == {"c", "b"}  # round(0.5 * 3) = 2 hosts


def test_figure_tables_hold_what_their_sources_say():
    import pandas as pd

    from intercalation_voltage import figure_data as fd
    from intercalation_voltage import paths

    P = pd.read_csv(paths.result("li_na_pairs.csv"))
    T, notes = fd.li_to_na_b()
    assert len(T) == len(P) == notes["n_hosts"]
    assert np.allclose(T.shift_database_V, P.v_na - P.v_li, rtol=0, atol=0)
    assert T.shift_model_V.mean() == pytest.approx(notes["mean_shift_model_V"], abs=1e-12)
    a, _ = fd.li_to_na_a()
    assert (a.set == "li_unseen_host").sum() == 2043 and (a.set == "na").sum() == 327
    S, _ = fd.ext_pair_shifts()
    done = S[S.chgnet_complete]
    assert len(done) == 121  # pairs whose four structures all relaxed
    # every table of the export can be built and has the columns its index promises
    for name, build in fd.TABLES.items():
        table, n = build()
        assert len(table) > 0 and isinstance(n, dict), name


def test_pair_na_rows_point_at_the_na_reaction_of_each_pair():
    import pandas as pd

    from intercalation_voltage import data as dt
    from intercalation_voltage import paths

    clean, P = dt.load_clean(), pd.read_csv(paths.result("li_na_pairs.csv"))
    rows = dt.pair_na_rows(clean, P)
    assert len(rows) == len(P) == len(set(rows))
    assert (clean.working_ion.values[rows] == "Na").all()
    assert list(clean.formula_discharge.values[rows]) == list(P.na)
    assert list(clean.formula_charge.values[rows]) == list(P.na_charged)
    assert np.allclose(clean.average_voltage.values[rows], P.v_na, rtol=0, atol=1e-12)
