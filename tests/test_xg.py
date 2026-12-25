import numpy as np
import pandas as pd
import pytest

from sports_predictor.football.poisson import walk_forward_expected_goals
from sports_predictor.football.xg import shot_rates, shot_xg


def test_rates_recover_known_conversion():
    rng = np.random.default_rng(0)
    on, off = rng.poisson(4.5, 20000), rng.poisson(8, 20000)
    goals = rng.binomial(on, 0.28) + rng.binomial(off, 0.02)
    rates = shot_rates(on + off, on, goals)
    assert rates == pytest.approx([0.28, 0.02], abs=0.01)
    assert shot_xg(on + off, on, rates).sum() == pytest.approx(goals.sum())  # mismo total que los goles


def test_xg_by_hand():
    assert shot_xg([10], [4], np.array([0.3, 0.05])) == pytest.approx([4 * 0.3 + 6 * 0.05])


def test_weights_ignore_matches_with_zero_weight():
    shots, on, goals = np.array([10, 12, 9, 30]), np.array([4, 5, 3, 1]), np.array([1, 2, 1, 9])
    weights = np.array([1.0, 1.0, 1.0, 0.0])
    assert shot_rates(shots, on, goals, weights) == pytest.approx(shot_rates(shots[:3], on[:3], goals[:3]))


def make_matches(rounds=14):
    rng = np.random.default_rng(3)
    rows = []
    for r in range(rounds):
        order = rng.permutation(["A", "B", "C", "D"])
        for h, a in [(order[0], order[1]), (order[2], order[3])]:
            hst, ast = rng.poisson(5), rng.poisson(4)
            rows.append((pd.Timestamp("2020-01-01") + pd.Timedelta(days=7 * r), h, a, rng.binomial(hst, 0.3),
                         rng.binomial(ast, 0.3), hst + rng.poisson(8), ast + rng.poisson(7), hst, ast))
    return pd.DataFrame(rows, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HS", "AS", "HST", "AST"])


def test_shots_model_has_no_leakage():
    matches, cut = make_matches(), 20  # primer partido de una fecha
    changed = matches.copy()
    changed.loc[cut:, ["FTHG", "FTAG", "HS", "AS", "HST", "AST"]] = [9, 0, 40, 1, 30, 0]
    options = dict(half_life_days=60, goal_weight=0.5)
    base, new = walk_forward_expected_goals(matches, 8, **options), walk_forward_expected_goals(changed, 8, **options)
    for a, b in zip(base, new):
        assert b[8:cut + 2] == pytest.approx(a[8:cut + 2])
    assert not new[0][cut + 2:] == pytest.approx(base[0][cut + 2:])


def test_goal_weight_one_is_the_original_model():
    matches = make_matches()
    original = walk_forward_expected_goals(matches, 8, half_life_days=60)
    without_shots = walk_forward_expected_goals(matches.drop(columns=["HS", "AS", "HST", "AST"]), 8, half_life_days=60, goal_weight=1.0)
    for a, b in zip(original, without_shots):
        assert a[8:] == pytest.approx(b[8:])
