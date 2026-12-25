"""Predicción de partidos que todavía no se jugaron, con el modelo Dixon-Coles + antigüedad.

Es el mismo modelo que evalúa scripts/evaluate_models.py, ajustado con todos los partidos
anteriores a una fecha. Las predicciones publicadas se guardan en un historial que nunca se reescribe.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from sports_predictor.betting import best_value
from sports_predictor.ensemble import blend, temperature_scale
from sports_predictor.football.data import BOOKMAKERS
from sports_predictor.football.poisson import (
    both_score_probability,
    expected_goals,
    fit_poisson,
    fit_rho,
    outcome_probabilities,
    over_probability,
    score_matrices,
)
from sports_predictor.odds import implied_probabilities

HALF_LIFE_DAYS = 365.0  # la vida media elegida en las ocho ventanas de reports/final_report.md
PENALTY = 10.0
SIGNAL_THRESHOLD = 0.02  # valor mínimo de una cuota para marcarla como señal; fijado antes de evaluarlo
# Probabilidad final = mezcla de modelo y mercado, recalibrada. Los valores salen de scripts/evaluate_value.py con
# las temporadas 2016/17 a 2025/26. Con peso 0 decide solo el mercado: no se
# detectó que el modelo aporte información adicional.
MODEL_WEIGHT = 0.0
MARKET_TEMPERATURE = 0.951
# Lo mismo para más/menos de 2.5 goles.
GOALS_MODEL_WEIGHT = 0.0
GOALS_TEMPERATURE = 0.964
MATCH_KEY = ["Date", "HomeTeam", "AwayTeam"]
PREDICTION_COLS = MATCH_KEY + [
    "published_at", "exp_goals_home", "exp_goals_away", "p_home", "p_draw", "p_away", "p_over25",
    "market_home", "market_draw", "market_away", "market_over25",
    "kickoff_utc", "published_utc",
    # Valor en las cuotas: probabilidad final, mejor cuota y casa de cada resultado, y señales (H, D, A o vacío).
    "final_home", "final_draw", "final_away", "best_home", "best_draw", "best_away",
    "book_home", "book_draw", "book_away", "signal", "model_signal",
    # Mercados de goles: ambos anotan (solo el modelo, la fuente no trae cuotas) y más/menos de 2.5, con la
    # cuota de Bet365, la única casa con nombre que lo trae. Señales: O (más de 2.5), U (menos) o vacío.
    "p_btts", "final_over25", "b365_over25", "b365_under25", "goals_signal", "model_goals_signal",
]
TEXT_COLS = ["published_at", "kickoff_utc", "published_utc", "book_home", "book_draw", "book_away", "signal", "model_signal",
             "goals_signal", "model_goals_signal"]
ODDS_COLS = MATCH_KEY + ["published_utc", "bookmaker", "odds_home", "odds_draw", "odds_away"]
SIDES = ["home", "draw", "away"]
TIME_FORMAT = "%Y-%m-%dT%H:%MZ"  # horas en UTC
MIN_LEAD = pd.Timedelta(minutes=10)  # margen entre calcular la predicción y que quede guardada
# Hasta diciembre de 2026 el historial no guardaba horas. Por la hora de los commits de la rama
# site-data se sabe que solo esta predicción se publicó con el partido ya empezado.
LATE_WITHOUT_TIME = {("2026-11-27", "Nott'm Forest", "Chelsea")}


def load_fixtures(path: Path, league: str = "E0") -> pd.DataFrame:
    """Lee el archivo de próximos partidos de football-data.co.uk y deja los de una liga.

    Conserva las cuotas promedio del mercado y las de cada casa de BOOKMAKERS que venga en el archivo.
    """
    raw = pd.read_csv(path, encoding="utf-8-sig")
    raw = raw[raw["Div"] == league]
    out = pd.DataFrame({
        "Date": pd.to_datetime(raw["Date"].str.strip(), format="%d/%m/%Y"),
        "HomeTeam": raw["HomeTeam"].str.strip(),
        "AwayTeam": raw["AwayTeam"].str.strip(),
    })
    for name, source in [("AvgH", "AvgH"), ("AvgD", "AvgD"), ("AvgA", "AvgA"),
                         ("AvgOver25", "Avg>2.5"), ("AvgUnder25", "Avg<2.5"),
                         ("B365Over25", "B365>2.5"), ("B365Under25", "B365<2.5")]:
        out[name] = raw[source] if source in raw.columns else float("nan")
    for code in BOOKMAKERS:
        if {f"{code}H", f"{code}D", f"{code}A"} <= set(raw.columns):
            for o in "HDA":
                out[f"{code}{o}"] = raw[f"{code}{o}"]
    # La hora viene en horario de Londres; se guarda en UTC. Sin hora queda en NaT.
    time = raw["Time"].astype("string").str.strip() if "Time" in raw.columns else pd.Series(pd.NA, raw.index, "string")
    local = pd.to_datetime(raw["Date"].str.strip() + " " + time, format="%d/%m/%Y %H:%M", errors="coerce")
    out["Kickoff"] = local.dt.tz_localize("Europe/London").dt.tz_convert("UTC").dt.tz_localize(None)
    return out.sort_values("Date", kind="stable").reset_index(drop=True)


def not_started(fixtures: pd.DataFrame, now) -> pd.Series:
    """Partidos que todavía se pueden predecir en el momento `now` (UTC, sin zona horaria).

    Si se conoce la hora de inicio, deben faltar más de MIN_LEAD. Si no se conoce, solo se aceptan
    partidos de días posteriores, porque uno de hoy podría haber empezado ya.
    """
    now = pd.Timestamp(now)
    known = fixtures["Kickoff"].notna()
    return (known & (fixtures["Kickoff"] > now + MIN_LEAD)) | (~known & (fixtures["Date"] > now.normalize()))


def fit_goal_model(matches: pd.DataFrame, as_of, half_life_days: float = HALF_LIFE_DAYS, penalty: float = PENALTY):
    """Ajusta el modelo con los partidos de fecha estrictamente anterior a `as_of`.

    Devuelve un diccionario con los equipos conocidos, los parámetros del Poisson y `rho`.
    """
    as_of = pd.Timestamp(as_of)
    past = matches[matches["Date"] < as_of]
    teams = sorted(set(past["HomeTeam"]) | set(past["AwayTeam"]))
    index = {team: i for i, team in enumerate(teams)}
    home, away = past["HomeTeam"].map(index).to_numpy(), past["AwayTeam"].map(index).to_numpy()
    home_goals, away_goals = past["FTHG"].to_numpy(), past["FTAG"].to_numpy()
    age_days = (as_of - past["Date"]).dt.days.to_numpy()
    weights = 0.5 ** (age_days / half_life_days)

    params = fit_poisson(home, away, home_goals, away_goals, len(teams), penalty, weights=weights)
    rate_home, rate_away = expected_goals(params, home, away, len(teams))
    rho = fit_rho(rate_home, rate_away, home_goals, away_goals, weights)
    return {"teams": teams, "params": params, "rho": rho}


def _rates(model, home_teams, away_teams):
    """Goles esperados; un equipo sin partidos anteriores se trata como equipo promedio (ataque y defensa 0)."""
    n = len(model["teams"])
    index = {team: i for i, team in enumerate(model["teams"])}
    params = model["params"]
    # Se añade una casilla extra en 0 para los equipos desconocidos.
    extended = np.concatenate([params[:2], params[2:2 + n], [0.0], params[2 + n:], [0.0]])
    home = np.array([index.get(team, n) for team in home_teams])
    away = np.array([index.get(team, n) for team in away_teams])
    return expected_goals(extended, home, away, n + 1)


def bookmaker_odds(fixtures: pd.DataFrame, published_at) -> pd.DataFrame:
    """Cuotas 1X2 de cada casa, una fila por partido y casa. Se omiten las casas sin las tres cuotas."""
    frames = []
    for code, name in BOOKMAKERS.items():
        if f"{code}H" in fixtures.columns:
            frame = fixtures[MATCH_KEY].copy()
            frame["published_utc"] = pd.Timestamp(published_at).strftime(TIME_FORMAT)
            frame["bookmaker"] = name
            frame[["odds_home", "odds_draw", "odds_away"]] = fixtures[[f"{code}{o}" for o in "HDA"]].to_numpy()
            frames.append(frame.dropna())
    if not frames:
        return pd.DataFrame(columns=ODDS_COLS)
    return pd.concat(frames, ignore_index=True)[ODDS_COLS]


def _add_value(out: pd.DataFrame, fixtures: pd.DataFrame, probs, market, published_at) -> None:
    """Añade a `out` la probabilidad final, la mejor cuota con su casa y las señales de valor."""
    final = temperature_scale(blend([probs, market], (MODEL_WEIGHT, 1 - MODEL_WEIGHT)), MARKET_TEMPERATURE)
    odds = bookmaker_odds(fixtures, published_at)
    keys = pd.MultiIndex.from_frame(fixtures[MATCH_KEY])
    best = np.full((len(fixtures), 3), np.nan)
    for j, side in enumerate(SIDES):
        out[f"final_{side}"] = final[:, j]
        # La casa con la cuota más alta; si empatan, la primera en el orden de BOOKMAKERS.
        top = odds.loc[odds.groupby(MATCH_KEY)[f"odds_{side}"].idxmax()].set_index(MATCH_KEY) if len(odds) else None
        best[:, j] = np.nan if top is None else top[f"odds_{side}"].reindex(keys).to_numpy(dtype=float)
        out[f"best_{side}"] = best[:, j]
        out[f"book_{side}"] = None if top is None else top["bookmaker"].reindex(keys).to_numpy()
    for column, p in (("signal", final), ("model_signal", probs)):
        out[column] = _signals(p, best, "HDA")


def _signals(probs, odds, codes: str) -> np.ndarray:
    """Código del resultado con más valor de cada partido, o None si no llega a SIGNAL_THRESHOLD."""
    pick, value = best_value(probs, odds)
    return np.where(value >= SIGNAL_THRESHOLD, np.array(list(codes))[pick], None)


def _add_goals_value(out: pd.DataFrame, fixtures: pd.DataFrame, p_over, market) -> None:
    """Añade a `out` el valor en más/menos de 2.5. Las columnas van en orden (menos, más)."""
    model = np.column_stack([1 - p_over, p_over])
    final = temperature_scale(blend([model, market], (GOALS_MODEL_WEIGHT, 1 - GOALS_MODEL_WEIGHT)), GOALS_TEMPERATURE)
    odds = fixtures.reindex(columns=["B365Under25", "B365Over25"]).to_numpy(dtype=float)
    out["final_over25"] = final[:, 1]
    out["b365_under25"], out["b365_over25"] = odds.T
    out["goals_signal"], out["model_goals_signal"] = _signals(final, odds, "UO"), _signals(model, odds, "UO")


def predict_fixtures(model, fixtures: pd.DataFrame, published_at) -> pd.DataFrame:
    """Probabilidades del modelo y del mercado para cada partido de `fixtures`."""
    rate_home, rate_away = _rates(model, fixtures["HomeTeam"], fixtures["AwayTeam"])
    matrices = score_matrices(rate_home, rate_away, np.full(len(fixtures), model["rho"]))
    probs = outcome_probabilities(matrices)
    market = implied_probabilities(fixtures[["AvgH", "AvgD", "AvgA"]])
    market_ou = implied_probabilities(fixtures[["AvgUnder25", "AvgOver25"]])
    out = fixtures[MATCH_KEY].copy()
    out["published_at"] = pd.Timestamp(published_at).normalize()
    out["exp_goals_home"], out["exp_goals_away"] = rate_home, rate_away
    out["p_home"], out["p_draw"], out["p_away"] = probs.T
    out["p_over25"] = over_probability(matrices)
    out["market_home"], out["market_draw"], out["market_away"] = market.T
    out["market_over25"] = market_ou[:, 1]
    out["p_btts"] = both_score_probability(matrices)
    _add_goals_value(out, fixtures, over_probability(matrices), market_ou)
    out["kickoff_utc"] = fixtures["Kickoff"].dt.strftime(TIME_FORMAT)
    out["published_utc"] = pd.Timestamp(published_at).strftime(TIME_FORMAT)
    _add_value(out, fixtures, probs, market, published_at)
    numeric = [c for c in PREDICTION_COLS if c not in MATCH_KEY + TEXT_COLS]
    out[numeric] = out[numeric].round(4)
    return out[PREDICTION_COLS]


def team_strengths(model, teams) -> pd.DataFrame:
    """Goles esperados a favor y en contra de cada equipo contra un rival promedio, en campo neutral."""
    n = len(model["teams"])
    index = {team: i for i, team in enumerate(model["teams"])}
    base = model["params"][0]
    attack, defense = model["params"][2:2 + n], model["params"][2 + n:]
    rows = [
        {"team": t, "goals_for": float(np.exp(base + attack[index[t]])) if t in index else float(np.exp(base)),
         "goals_against": float(np.exp(base - defense[index[t]])) if t in index else float(np.exp(base))}
        for t in teams
    ]
    out = pd.DataFrame(rows)
    out["difference"] = out["goals_for"] - out["goals_against"]
    return out.sort_values("difference", ascending=False).reset_index(drop=True)


def read_history(path: Path) -> pd.DataFrame:
    """Lee el historial de predicciones publicadas; si no existe, devuelve uno vacío."""
    # reindex: las columnas que se añadieron después quedan vacías en las filas antiguas.
    history = pd.read_csv(path) if Path(path).exists() else pd.DataFrame()
    history = history.reindex(columns=PREDICTION_COLS)
    # Conversión explícita: parse_dates deja como texto las columnas de un archivo que solo tiene cabecera.
    for column in ("Date", "published_at"):
        history[column] = pd.to_datetime(history[column])
    return history


def read_odds(path: Path) -> pd.DataFrame:
    """Lee el historial de cuotas por casa; si no existe, devuelve uno vacío."""
    if not Path(path).exists():
        return pd.DataFrame(columns=ODDS_COLS)
    return pd.read_csv(path, parse_dates=["Date"])[ODDS_COLS]


def published_before_kickoff(history: pd.DataFrame) -> pd.Series:
    """Qué predicciones se publicaron antes de que empezara el partido. Las demás no cuentan como predicción."""
    published = pd.to_datetime(history["published_utc"], format=TIME_FORMAT)
    kickoff = pd.to_datetime(history["kickoff_utc"], format=TIME_FORMAT)
    keys = zip(history["Date"].dt.strftime("%Y-%m-%d"), history["HomeTeam"], history["AwayTeam"])
    late = pd.Series([key in LATE_WITHOUT_TIME for key in keys], index=history.index, dtype=bool)
    return ~(late | (published >= kickoff))


def append_predictions(history: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Añade al historial solo los partidos que aún no estaban. Lo ya publicado nunca se modifica."""
    known = set(map(tuple, history[MATCH_KEY].itertuples(index=False)))
    is_new = [key not in known for key in map(tuple, new[MATCH_KEY].itertuples(index=False))]
    frames = [f for f in (history, new[is_new]) if len(f)]
    if not frames:
        return history
    return pd.concat(frames, ignore_index=True)[PREDICTION_COLS]
