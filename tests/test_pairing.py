"""Mode-pairing checks (R2.4), no case data.   pytest tests/test_pairing.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aoir.updating import objective as ob  # noqa: E402


import pytest


@pytest.fixture
def fixed_mac(monkeypatch):
    """make the pairing see a prescribed MAC matrix (shapes are placeholders)."""
    def setup(M):
        M = np.asarray(M, float)
        monkeypatch.setattr(ob, "mac_matrix", lambda a, b: M.copy())
        return np.ones((M.shape[0], 3)), np.ones((M.shape[1], 3))
    return setup


def test_hungarian_beats_greedy_on_conflict(fixed_mac):
    # greedy takes (0,0)=0.90 first, leaving target 1 with 0.10;
    # Hungarian takes (0,1)+(1,0) = 0.85+0.80 > 0.90+0.10
    M = np.array([[0.90, 0.85], [0.80, 0.10]])
    mod, meas = fixed_mac(M)
    f_mod, f_meas = [1.0, 1.1], [1.0, 1.1]
    g = ob.pair_modes(f_mod, f_meas, mod, meas, method="mac")
    h = ob.pair_modes(f_mod, f_meas, mod, meas, method="mac_hungarian")
    assert g == [0, 1] and h == [1, 0]
    assert len(set(h)) == len(h)                       # one-to-one


def test_hungarian_respects_threshold_and_window(fixed_mac):
    M = np.array([[0.40, 0.0], [0.0, 0.95]])
    mod, meas = fixed_mac(M)
    assert ob.pair_modes([1.0, 2.0], [1.0, 2.0], mod, meas, method="mac_hungarian",
                         mac_min=0.5) == [None, 1]
    # candidate 1 is 100 % away from target 1 -> outside a 25 % window
    assert ob.pair_modes([1.0, 4.0], [1.0, 2.0], mod, meas, method="mac_hungarian",
                         f_window=0.25) == [0, None]


def test_tie_break_prefers_closer_frequency_one_to_one(fixed_mac):
    M = np.array([[0.88, 0.0], [0.90, 0.0], [0.0, 0.95]])
    mod, meas = fixed_mac(M)
    f_mod, f_meas = [3.01, 3.16, 3.52], [3.00, 3.50]
    assert ob.pair_modes(f_mod, f_meas, mod, meas, method="mac_hungarian") == [1, 2]
    assert ob.pair_modes(f_mod, f_meas, mod, meas, method="mac_hungarian",
                         tie_break_gap=0.05) == [0, 2]
    assert ob.pair_modes(f_mod, f_meas, mod, meas, method="mac_hungarian",
                         tie_break_gap=0.01) == [1, 2]   # gap 0.02 > 0.01: no tie


def test_pair_detail_flags_ambiguity():
    M = np.array([[0.885, 0.0], [0.870, 0.0], [0.0, 0.94]])
    d = ob.pair_detail(M, [0, 2], ambiguity_gap=0.05)
    assert d[0]["runner_up"] == 1 and d[0]["ambiguous"] and abs(d[0]["gap"] - 0.015) < 1e-9
    assert not d[1]["ambiguous"]
