import numpy as np
import pandas as pd
import pytest

from sports_predictor.football.poisson import walk_forward_expected_goals
from sports_predictor.football.predict import (
    PREDICTION_COLS,
    MARKET_TEMPERATURE,
    append_predictions,
    bookmaker_odds,
    fit_goal_model,
    load_fixtures,
    not_started,
    predict_fixtures,
    published_before_kickoff,
    read_history,
    team_strengths,
)


def make_matches():
    rows = []
    teams = ["A", "B", "C", "D"]
    rng = np.random.default_rng(3)
    day = pd.Timestamp("2020-01-01")
    for r in range(12):
        order = rng.permutation(teams)
        for h, a in [(order[0], order[1]), (order[2], order[3])]:
            rows.append((day + pd.Timedelta(days=7 * r), h, a, int(rng.poisson(1.5)), int(rng.poisson(1.1))))
    return pd.DataFrame(rows, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])


def fixtures_for(matches, rows):
    f = matches.iloc[rows][["Date", "HomeTeam", "AwayTeam"]].reset_index(drop=True)
    f["AvgH"], f["AvgD"], f["AvgA"] = 2.0, 3.5, 4.0
    f["AvgOver25"], f["AvgUnder25"] = 1.8, 2.0
    f["Kickoff"] = f["Date"] + pd.Timedelta(hours=15)
    return f


def test_matches_the_evaluated_model():
    # Predecir la última fecha "en vivo" da lo mismo que el recorrido usado en la evaluación.
    matches = make_matches()
    rate_h, rate_a, rho = walk_forward_expected_goals(matches, 8, half_life_days=365.0)
    last = [22, 23]
    model = fit_goal_model(matches, matches["Date"].iloc[22])
    pred = predict_fixtures(model, fixtures_for(matches, last), "2020-03-17")
    assert pred["exp_goals_home"].to_numpy() == pytest.approx(rate_h[last], abs=1e-3)
    assert pred["exp_goals_away"].to_numpy() == pytest.approx(rate_a[last], abs=1e-3)
    assert model["rho"] == pytest.approx(rho[22], abs=1e-3)


def test_model_ignores_matches_on_or_after_the_date():
    matches = make_matches()
    changed = matches.copy()
    changed.loc[20:, ["FTHG", "FTAG"]] = 9
    as_of = matches["Date"].iloc[20]
    a, b = fit_goal_model(matches, as_of), fit_goal_model(changed, as_of)
    assert a["params"] == pytest.approx(b["params"])
    assert a["rho"] == pytest.approx(b["rho"])


def test_prediction_columns_and_probabilities():
    matches = make_matches()
    model = fit_goal_model(matches, "2020-06-01")
    pred = predict_fixtures(model, fixtures_for(matches, [0, 1]), "2020-06-01")
    assert list(pred.columns) == PREDICTION_COLS
    assert (pred[["p_home", "p_draw", "p_away"]].sum(axis=1) - 1).abs().max() < 1e-3
    assert (pred[["market_home", "market_draw", "market_away"]].sum(axis=1) - 1).abs().max() < 1e-3
    assert pred["market_over25"].iloc[0] == pytest.approx((1 / 1.8) / (1 / 1.8 + 1 / 2.0), abs=1e-4)


def test_unknown_team_is_treated_as_average():
    matches = make_matches()
    model = fit_goal_model(matches, "2020-06-01")
    fixtures = fixtures_for(matches, [0])
    fixtures.loc[0, ["HomeTeam", "AwayTeam"]] = ["Nuevo", "Otro nuevo"]
    pred = predict_fixtures(model, fixtures, "2020-06-01")
    base, home_adv = model["params"][0], model["params"][1]
    assert pred["exp_goals_home"].iloc[0] == pytest.approx(np.exp(base + home_adv), abs=1e-3)
    assert pred["exp_goals_away"].iloc[0] == pytest.approx(np.exp(base), abs=1e-3)
    strengths = team_strengths(model, ["A", "Nuevo"])
    assert set(strengths["team"]) == {"A", "Nuevo"}


def test_history_never_rewrites_published_predictions(tmp_path):
    matches = make_matches()
    model = fit_goal_model(matches, "2020-06-01")
    first = predict_fixtures(model, fixtures_for(matches, [0, 1]), "2020-06-01")
    history = append_predictions(read_history(tmp_path / "no_existe.csv"), first)
    assert len(history) == 2

    later = predict_fixtures(model, fixtures_for(matches, [1, 2]), "2020-06-08")
    later["p_home"] = 0.99  # aunque el modelo cambie, lo ya publicado no se toca
    history = append_predictions(history, later)
    assert len(history) == 3
    assert history["p_home"].iloc[1] == first["p_home"].iloc[1]
    assert history["published_at"].iloc[1] == pd.Timestamp("2020-06-01")

    path = tmp_path / "predictions.csv"
    history.to_csv(path, index=False, date_format="%Y-%m-%d")
    # Sin cuotas de casas esas columnas quedan vacías; se comparan como vacío, sin importar su tipo.
    same = lambda df: df.astype(object).where(df.notna(), None)  # noqa: E731
    pd.testing.assert_frame_equal(same(read_history(path)), same(history), check_dtype=False)


def test_load_fixtures_filters_league_and_parses_dates(tmp_path):
    text = (
        "﻿Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA,Avg>2.5,Avg<2.5\n"
        "E1,06/11/2026,20:00,X,Y,2,3,4,1.9,1.9\n"
        "E0,07/11/2026,15:00,A,B,1.5,4,6,1.7,2.1\n"
    )
    path = tmp_path / "fixtures.csv"
    path.write_text(text, encoding="utf-8")
    fixtures = load_fixtures(path)
    assert len(fixtures) == 1
    assert fixtures["Date"].iloc[0] == pd.Timestamp("2026-11-07")
    assert fixtures["AvgOver25"].iloc[0] == 1.7
    assert fixtures["Kickoff"].iloc[0] == pd.Timestamp("2026-11-07 15:00")  # en invierno, Londres es UTC


def test_kickoff_uses_london_time_and_tolerates_missing_hours(tmp_path):
    path = tmp_path / "fixtures.csv"
    path.write_text("Div,Date,Time,HomeTeam,AwayTeam\nE0,22/08/2026,15:00,A,B\nE0,23/08/2026,,C,D\n", encoding="utf-8")
    fixtures = load_fixtures(path)
    assert fixtures["Kickoff"].iloc[0] == pd.Timestamp("2026-08-22 14:00")  # en verano, Londres va una hora por delante
    assert pd.isna(fixtures["Kickoff"].iloc[1])


def test_started_matches_are_rejected():
    fixtures = pd.DataFrame({
        "Date": pd.to_datetime(["2026-12-26", "2026-12-26", "2026-12-26", "2026-12-27"]),
        "Kickoff": pd.to_datetime(["2026-12-26 12:30", "2026-12-26 15:00", None, None]),
    })
    assert list(not_started(fixtures, "2026-12-26 12:00")) == [True, True, False, True]
    assert list(not_started(fixtures, "2026-12-26 12:25")) == [False, True, False, True]  # faltan menos de 10 minutos
    assert list(not_started(fixtures, "2026-12-26 23:00")) == [False, False, False, True]


def test_late_predictions_do_not_count():
    history = pd.DataFrame({
        "Date": pd.to_datetime(["2026-12-26", "2026-12-26", "2026-11-20", "2026-11-27"]),
        "HomeTeam": ["A", "C", "E", "Nott'm Forest"], "AwayTeam": ["B", "D", "F", "Chelsea"],
        "kickoff_utc": ["2026-12-26T15:00Z", "2026-12-26T15:00Z", None, None],
        "published_utc": ["2026-12-26T10:00Z", "2026-12-26T15:30Z", None, None],
    })
    assert list(published_before_kickoff(history)) == [True, False, True, False]


def test_old_history_without_times_can_still_be_read_and_extended(tmp_path):
    matches = make_matches()
    model = fit_goal_model(matches, "2020-06-01")
    old = predict_fixtures(model, fixtures_for(matches, [0]), "2020-06-01").drop(columns=["kickoff_utc", "published_utc"])
    path = tmp_path / "predictions.csv"
    old.to_csv(path, index=False)
    history = append_predictions(read_history(path), predict_fixtures(model, fixtures_for(matches, [1]), "2020-06-08T09:30"))
    assert list(history.columns) == PREDICTION_COLS
    assert pd.isna(history["published_utc"].iloc[0]) and history["published_utc"].iloc[1] == "2020-06-08T09:30Z"


def test_value_uses_best_bookmaker_and_marks_signals():
    matches = make_matches()
    model = fit_goal_model(matches, "2020-06-01")
    fixtures = fixtures_for(matches, [0, 1])  # mercado promedio: 2.0 / 3.5 / 4.0
    fixtures[["B365H", "B365D", "B365A"]] = [[2.05, 3.4, 4.0], [2.0, 3.5, 3.9]]
    fixtures[["BWH", "BWD", "BWA"]] = [[1.95, 3.6, 4.6], [2.0, 3.4, 3.8]]
    pred = predict_fixtures(model, fixtures, "2020-06-01T10:00")
    assert list(pred[["best_home", "best_draw", "best_away"]].iloc[0]) == [2.05, 3.6, 4.6]
    assert list(pred[["book_home", "book_draw", "book_away"]].iloc[0]) == ["Bet365", "Bet&Win", "Bet&Win"]
    # Con peso 0 para el modelo, la probabilidad final es la del mercado recalibrada.
    market = np.array([1 / 2.0, 1 / 3.5, 1 / 4.0]) ** (1 / MARKET_TEMPERATURE)
    final = pred[["final_home", "final_draw", "final_away"]].to_numpy()
    assert final[0] == pytest.approx(market / market.sum(), abs=1e-3)
    assert pred["signal"].iloc[0] == "A"  # 4.60 está muy por encima del promedio de 4.00
    assert pd.isna(pred["signal"].iloc[1])  # ninguna casa se aparta del resto


def test_bookmaker_odds_keeps_only_complete_named_houses():
    fixtures = fixtures_for(make_matches(), [0, 1])
    fixtures[["B365H", "B365D", "B365A"]] = [[2.0, 3.4, 4.0], [2.1, np.nan, 3.9]]
    odds = bookmaker_odds(fixtures, "2020-06-01T10:00")
    assert len(odds) == 1 and odds["bookmaker"].iloc[0] == "Bet365"


def test_without_odds_there_is_no_signal():
    matches = make_matches()
    fixtures = fixtures_for(matches, [0])
    fixtures[["AvgH", "AvgD", "AvgA"]] = np.nan
    pred = predict_fixtures(fit_goal_model(matches, "2020-06-01"), fixtures, "2020-06-01")
    assert pd.isna(pred["signal"].iloc[0]) and pd.isna(pred["model_signal"].iloc[0])


def test_empty_history_can_be_used(tmp_path):
    header = tmp_path / "predictions.csv"
    header.write_text(",".join(PREDICTION_COLS) + "\n", encoding="utf-8")
    matches = make_matches()
    for path in (header, tmp_path / "no_existe.csv"):
        history = read_history(path)
        assert len(history) == 0 and len(published_before_kickoff(history)) == 0
        assert len(matches.merge(history[["Date", "HomeTeam", "AwayTeam"]])) == 0  # las fechas son del mismo tipo


def test_goals_value_uses_bet365_and_marks_signals():
    matches = make_matches()
    fixtures = fixtures_for(matches, [0, 1])  # mercado promedio: más de 2.5 a 1.8 y menos a 2.0
    fixtures[["B365Over25", "B365Under25"]] = [[2.1, 1.9], [1.8, 2.0]]
    pred = predict_fixtures(fit_goal_model(matches, "2020-06-01"), fixtures, "2020-06-01")
    assert pred["goals_signal"].iloc[0] == "O"  # Bet365 paga 2.10 y el promedio, 1.80
    assert pd.isna(pred["goals_signal"].iloc[1])
    assert list(pred["b365_over25"]) == [2.1, 1.8]
    assert pred["p_btts"].between(0, 1).all()


def test_goals_without_bet365_have_no_signal():
    matches = make_matches()
    pred = predict_fixtures(fit_goal_model(matches, "2020-06-01"), fixtures_for(matches, [0]), "2020-06-01")
    assert pd.isna(pred["goals_signal"].iloc[0]) and pd.isna(pred["model_goals_signal"].iloc[0])
    assert pred["p_btts"].notna().all()
