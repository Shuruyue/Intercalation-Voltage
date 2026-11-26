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
