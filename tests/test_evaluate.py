"""Tests for evaluate.py with a small made-up model. The real test set is not used here."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))
from evaluate import compare_parts
from pipeline import add_features
from test_pipeline import make_ad


class AlwaysThreeMillion:
    def predict(self, rows):
        return pd.Series(3_000_000.0, index=rows.index)


def test_each_part_is_scored_separately():
    exact = add_features(pd.DataFrame([make_ad(price=3_000_000.0)] * 4))
    wrong = add_features(pd.DataFrame([make_ad(price=2_000_000.0), make_ad(price=2_900_000.0)]))
    scores, segments, checked = compare_parts(AlwaysThreeMillion(), {"validation": exact, "test": wrong})
    scores = scores.set_index("data")
    assert scores.loc["validation", "MAE"] == 0
    assert scores.loc["test", "MAE"] == pytest.approx(550_000)
    assert scores.loc["test", "within_10%"] == pytest.approx(50)
    assert set(segments["data"]) == {"validation", "test"}
    assert len(checked["test"]) == 2
