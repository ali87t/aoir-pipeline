"""pytest wrapper:  pytest tests            (pipeline gate, ~3 min)
                 AOIR_TEST_PSO=1 pytest tests   (+ locked PSO, slow)"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regression  # noqa: E402

CASES = sorted(d for d in os.listdir(regression.BASE)
               if os.path.isdir(os.path.join(regression.BASE, d)) and d != "demo_fresh")


def test_new_case(tmp_path):
    assert regression.check_fresh_case(str(tmp_path), update=False)


@pytest.mark.parametrize("case", CASES)
def test_pipeline(case, tmp_path):
    if not os.path.isdir(os.path.join(regression.REPO, "cases", case)):
        pytest.skip(f"cases/{case} not present")
    assert regression.check_pipeline(case, str(tmp_path), update=False)


@pytest.mark.skipif(os.environ.get("AOIR_TEST_PSO") != "1", reason="set AOIR_TEST_PSO=1")
@pytest.mark.parametrize("case", CASES)
def test_locked_pso(case, tmp_path):
    if not os.path.isdir(os.path.join(regression.REPO, "cases", case)):
        pytest.skip(f"cases/{case} not present")
    assert regression.check_pso(case, str(tmp_path))
