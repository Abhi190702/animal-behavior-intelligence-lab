"""Independent checks on replicate-level statistical aggregation."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "publication_study", Path(__file__).parents[1] / "scripts/run_publication_study.py"
)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_constant_replicates_have_exact_mean_and_interval():
    assert study.bootstrap_mean([3.0] * 100) == {
        "n": 100,
        "mean": 3.0,
        "ci_low": 3.0,
        "ci_high": 3.0,
    }


def test_bootstrap_is_repeatable_and_translation_equivariant():
    a = study.bootstrap_mean(np.arange(100.0))
    assert a == study.bootstrap_mean(np.arange(100.0))
    b = study.bootstrap_mean(np.arange(100.0) + 7)
    for key in ["mean", "ci_low", "ci_high"]:
        assert b[key] == pytest.approx(a[key] + 7)


@pytest.mark.parametrize("values", [[], [1, np.nan], [np.inf]])
def test_missing_or_invalid_replicates_are_not_silently_excluded(values):
    with pytest.raises(ValueError):
        study.bootstrap_mean(values)
