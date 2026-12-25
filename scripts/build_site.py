"""Genera el sitio estático de la demo en _site/ (HTML, CSS y gráficos).

Lee los partidos de data/raw/ (incluida la temporada en curso), el historial de predicciones
publicadas (site_data/predictions.csv, con las cuotas por casa en odds.csv junto a él) y los
resultados de la evaluación (reports/).
No entrena nada nuevo salvo el modelo Dixon-Coles + antigüedad de la temporada en curso.

Uso (desde la raíz del repo):
    python scripts/build_site.py
    python scripts/build_site.py --as-of 2026-11-05 --history otra/ruta.csv   # ver el sitio como en esa fecha
"""
import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventana: solo guarda el archivo
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from jinja2 import Environment, FileSystemLoader, select_autoescape  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sports_predictor import __version__  # noqa: E402
from sports_predictor.betting import best_value, closing_line_value  # noqa: E402
from sports_predictor.ensemble import temperature_scale  # noqa: E402
from sports_predictor.football.baselines import outcome_index  # noqa: E402
from sports_predictor.football.data import load_matches  # noqa: E402
from sports_predictor.football.poisson import (  # noqa: E402
    outcome_probabilities,
    over_probability,
    score_matrices,
    walk_forward_expected_goals,
)
from sports_predictor.football.predict import (  # noqa: E402
    GOALS_TEMPERATURE,
    HALF_LIFE_DAYS,
    MARKET_TEMPERATURE,
    MATCH_KEY,
    PENALTY,
    SIGNAL_THRESHOLD,
    fit_goal_model,
    published_before_kickoff,
    read_history,
    read_odds,
    team_strengths,
)
from sports_predictor.metrics import log_loss  # noqa: E402
from sports_predictor.odds import implied_probabilities  # noqa: E402

OUT = ROOT / "_site"
REPO_URL = "https://github.com/zumaetaadriel2/sports-predictor-az"
RECENT_MATCHES = 10  # partidos que se muestran cuando no hay próximos partidos
OUTCOME_NAMES = {"H": "Local", "D": "Empate", "A": "Visitante"}
MODEL_COLS = ["p_home", "p_draw", "p_away"]
MARKET_COLS = ["market_home", "market_draw", "market_away"]
FINAL_COLS = ["final_home", "final_draw", "final_away"]
BEST_COLS = ["best_home", "best_draw", "best_away"]
BOOK_COLS = ["book_home", "book_draw", "book_away"]
CLOSING_COLS = ["AvgCH", "AvgCD", "AvgCA"]
GOALS_ODDS_COLS = ["b365_under25", "b365_over25"]  # en orden (menos, más), igual que el cierre
GOALS_CLOSING_COLS = ["AvgCUnder25", "AvgCOver25"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--as-of", default=None, help="Construye el sitio como en esa fecha AAAA-MM-DD (por defecto, hoy en UTC)")
    parser.add_argument("--history", default=str(ROOT / "site_data" / "predictions.csv"), help="Archivo de historial")
    args = parser.parse_args()
    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()

    matches = load_matches(ROOT / "data" / "raw", include_holdout=True)
    matches = matches[matches["Date"] < as_of].reset_index(drop=True)
    season = matches["Season"].iloc[-1]
    history = read_history(args.history)
    history = history[history["published_at"] <= as_of]
    # Una predicción publicada con el partido ya empezado no cuenta: se excluye y se informa.
    on_time = published_before_kickoff(history)
    history, n_late = history[on_time], int((~on_time).sum())

    # Predicciones publicadas: las que ya tienen resultado y las que siguen pendientes.
    merged = history.merge(matches[MATCH_KEY + ["FTHG", "FTAG", "FTR"] + CLOSING_COLS + GOALS_CLOSING_COLS], on=MATCH_KEY, how="left")
    upcoming = merged[merged["FTR"].isna() & (merged["Date"] >= as_of)].sort_values("Date")
    settled = merged[merged["FTR"].notna()].sort_values("Date", ascending=False)

    backtest = _season_backtest(matches, season, OUT / "season_log_loss.png")
    odds = read_odds(Path(args.history).with_name("odds.csv"))
    value = [_value_row(row) for row in upcoming.dropna(subset=FINAL_COLS + BEST_COLS).itertuples(index=False)]
    context = {
        "version": __version__,
        "updated": _date(as_of),
        "repo_url": REPO_URL,
        "season": season,
        "upcoming": [{**_card(row), "books": _books(row, odds)} for row in upcoming.itertuples(index=False)],
        "value": sorted(value, key=lambda v: v["value_number"], reverse=True),
        "threshold": f"{SIGNAL_THRESHOLD:.0%}",
        "goals": [_goals_row(row) for row in upcoming.dropna(subset=["p_btts"]).itertuples(index=False)],
        "strategies": _strategies(settled),
        "settled": [_settled_row(row) for row in settled.head(20).itertuples(index=False)],
        "settled_summary": _settled_summary(settled),
        "n_late": n_late,
        "backtest": backtest,
        "recent": backtest["recent"] if backtest else [],
        "strengths": _strengths(matches, season, as_of),
        "models": _historical_models(),
        "betting": _betting_summary(),
        "half_life": int(HALF_LIFE_DAYS),
    }

    OUT.mkdir(exist_ok=True)
    env = Environment(loader=FileSystemLoader(ROOT / "site" / "templates"), autoescape=select_autoescape(["html"]))
    for page in ("index.html", "metodologia.html"):
        (OUT / page).write_text(env.get_template(page).render(**context), encoding="utf-8")
    shutil.copy(ROOT / "site" / "static" / "style.css", OUT / "style.css")
    shutil.copy(ROOT / "reports" / "model_calibration.png", OUT / "model_calibration.png")
    shutil.copy(ROOT / "reports" / "betting_profit.png", OUT / "betting_profit.png")
    print(f"Sitio generado en {OUT.relative_to(ROOT)}/ con fecha {as_of.date()}: "
          f"{len(upcoming)} partidos próximos, {len(settled)} predicciones publicadas con resultado.")


def _date(value) -> str:
    return pd.Timestamp(value).strftime("%d/%m/%Y")


def _percent(values) -> list[int]:
    """Porcentajes enteros que suman 100 (para que las barras no dejen huecos)."""
    values = np.asarray(values, dtype=float)
    if np.isnan(values).any():
        return []
    scaled = values / values.sum() * 100
    floors = np.floor(scaled).astype(int)
    for i in np.argsort(scaled - floors)[::-1][: 100 - floors.sum()]:
        floors[i] += 1
    return [int(v) for v in floors]


def _card(row) -> dict:
    kickoff = getattr(row, "kickoff_utc", None)
    london = "" if pd.isna(kickoff) else f"{pd.Timestamp(kickoff).tz_convert('Europe/London'):%H:%M}"
    return {
        "date": _date(row.Date), "time": london, "home": row.HomeTeam, "away": row.AwayTeam,
        "model": _percent([row.p_home, row.p_draw, row.p_away]),
        "market": _percent([row.market_home, row.market_draw, row.market_away]),
        "goals_home": f"{row.exp_goals_home:.2f}", "goals_away": f"{row.exp_goals_away:.2f}",
        "over": f"{row.p_over25:.0%}",
        "market_over": "" if np.isnan(row.market_over25) else f"{row.market_over25:.0%}",
        "btts": "" if pd.isna(getattr(row, "p_btts", None)) else f"{row.p_btts:.0%}",
    }


def _value_row(row) -> dict:
    """La cuota con más valor de un partido, con la probabilidad final y también según solo el modelo."""
    odds = np.array([[getattr(row, c) for c in BEST_COLS]], dtype=float)
    final = np.array([[getattr(row, c) for c in FINAL_COLS]], dtype=float)
    pick, value = (x[0] for x in best_value(final, odds))
    model_pick, model_value = (x[0] for x in best_value([[getattr(row, c) for c in MODEL_COLS]], odds))
    names = list(OUTCOME_NAMES.values())
    return {
        "match": f"{row.HomeTeam} – {row.AwayTeam}", "pick": names[pick], "odds": f"{odds[0, pick]:.2f}",
        "book": getattr(row, BOOK_COLS[pick]), "prob": f"{final[0, pick]:.0%}", "fair": f"{1 / final[0, pick]:.2f}",
        "value": f"{value:+.1%}", "value_number": value, "signal": not pd.isna(row.signal),
        "model": f"{names[model_pick]} a {odds[0, model_pick]:.2f}: {model_value:+.0%}",
    }


def _goals_row(row) -> dict:
    """Más/menos de 2.5 (con valor en Bet365) y ambos anotan (solo probabilidad y cuota justa) de un partido."""
    out = {
        "match": f"{row.HomeTeam} – {row.AwayTeam}", "value": None, "signal": not pd.isna(row.goals_signal),
        "btts": f"{row.p_btts:.0%}", "btts_yes": f"{1 / row.p_btts:.2f}", "btts_no": f"{1 / (1 - row.p_btts):.2f}",
    }
    odds = np.array([[getattr(row, c) for c in GOALS_ODDS_COLS]], dtype=float)
    if np.isnan(odds).any() or pd.isna(row.final_over25):
        return out
    final = np.array([[1 - row.final_over25, row.final_over25]])
    pick, value = (x[0] for x in best_value(final, odds))
    model_pick, model_value = (x[0] for x in best_value([[1 - row.p_over25, row.p_over25]], odds))
    names = ["Menos de 2.5", "Más de 2.5"]
    return {
        **out, "pick": names[pick], "prob": f"{final[0, pick]:.0%}", "odds": f"{odds[0, pick]:.2f}",
        "fair": f"{1 / final[0, pick]:.2f}", "value": f"{value:+.1%}",
        "model": f"{names[model_pick]} a {odds[0, model_pick]:.2f}: {model_value:+.0%}",
    }


def _books(row, odds: pd.DataFrame) -> dict | None:
    """Cuotas de cada casa para un partido, con la mejor de cada resultado marcada y la cuota justa."""
    mine = odds[(odds["Date"] == row.Date) & (odds["HomeTeam"] == row.HomeTeam) & (odds["AwayTeam"] == row.AwayTeam)]
    final = [getattr(row, c) for c in FINAL_COLS]
    if not len(mine) or pd.isna(final).any():
        return None
    prices = mine[["odds_home", "odds_draw", "odds_away"]]
    return {
        "rows": [{"name": name, "odds": [(f"{o:.2f}", o == top) for o, top in zip(line, prices.max())]}
                 for name, line in zip(mine["bookmaker"], prices.to_numpy())],
        "fair": [f"{1 / p:.2f}" for p in final],
    }


def _strategies(settled: pd.DataFrame) -> list[dict]:
    """Dinero ficticio, 1 unidad por señal: resultado histórico (reports/value.md) y registro en vivo."""
    over = np.where(settled["FTHG"] + settled["FTAG"] > 2.5, "O", "U")
    result = dict(codes="HDA", actual=settled["FTR"].to_numpy(), odds=BEST_COLS, closing=CLOSING_COLS,
                  temperature=MARKET_TEMPERATURE, past=_past_results("value_summary.csv", "Mejor casa con nombre"))
    goals = dict(codes="UO", actual=over, odds=GOALS_ODDS_COLS, closing=GOALS_CLOSING_COLS,
                 temperature=GOALS_TEMPERATURE, past=_past_results("value_goals_summary.csv", "Bet365"))
    blend, model = "Mezcla modelo y mercado", "Solo modelo"
    return [
        _strategy(settled, "1X2: señal de la web", "signal", blend, **result),
        _strategy(settled, "1X2: creerle solo al modelo", "model_signal", model, **result),
        _strategy(settled, "2.5 goles: señal de la web", "goals_signal", blend, **goals),
        _strategy(settled, "2.5 goles: creerle solo al modelo", "model_goals_signal", model, **goals),
    ]


def _past_results(file: str, odds: str) -> pd.DataFrame:
    past = pd.read_csv(ROOT / "reports" / file, dtype=str)
    past = past[(past["Cuotas"] == odds) & (past["Valor mínimo"] == f"{SIGNAL_THRESHOLD:.0%}")]
    return past.set_index("Probabilidad")


def _strategy(settled, label, column, name, *, codes, actual, odds, closing, temperature, past) -> dict:
    """Una fila del registro: apuestas pasadas y en vivo de la señal guardada en `column`."""
    row = {"label": label, "past_n": past.loc[name, "Apuestas"], "past_roi": past.loc[name, "ROI"],
           "past_se": past.loc[name, "Error estándar"], "roi": "–", "se": "–", "clv": "–"}
    has_bet = settled[column].notna().to_numpy()
    bets = settled[has_bet]
    row["n"] = len(bets)
    if len(bets):
        pick = bets[column].map({code: i for i, code in enumerate(codes)}).to_numpy()
        at = np.arange(len(bets))
        taken = bets[odds].to_numpy(dtype=float)[at, pick]
        profit = np.where(bets[column].to_numpy() == actual[has_bet], taken - 1, -1.0)
        row["roi"] = f"{profit.mean():+.1%}"
        if len(bets) > 1:
            row["se"] = f"{profit.std(ddof=1) / np.sqrt(len(bets)):.1%}"
        closing_probs = temperature_scale(implied_probabilities(bets[closing]), temperature)[at, pick]
        clv = closing_line_value(taken, closing_probs)
        if not np.isnan(clv).all():
            row["clv"] = f"{np.nanmean(clv):+.1%}"
    return row


def _settled_row(row) -> dict:
    card = _card(row)
    card["score"] = f"{int(row.FTHG)}-{int(row.FTAG)}"
    card["result"] = OUTCOME_NAMES[row.FTR]
    card["p_result"] = f"{[row.p_home, row.p_draw, row.p_away]['HDA'.index(row.FTR)]:.0%}"
    return card


def _settled_summary(settled: pd.DataFrame):
    """Log loss del modelo y del mercado en las predicciones publicadas que ya tienen resultado."""
    with_market = settled.dropna(subset=MARKET_COLS)
    if not len(with_market):
        return None
    outcomes = outcome_index(with_market["FTR"])
    return {
        "n": len(with_market),
        "model": f"{log_loss(with_market[MODEL_COLS].to_numpy(), outcomes):.4f}",
        "market": f"{log_loss(with_market[MARKET_COLS].to_numpy(), outcomes):.4f}",
    }


def _season_backtest(matches: pd.DataFrame, season: str, chart: Path):
    """Modelo contra mercado en la temporada en curso, recalculado partido a partido.

    Cada predicción solo usa partidos anteriores a su fecha, pero se calcula ahora: es una
    reconstrucción, no un registro de lo que se publicó en su momento.
    """
    first = int((matches["Season"] == season).to_numpy().argmax())
    rate_home, rate_away, rho = walk_forward_expected_goals(matches, first, PENALTY, HALF_LIFE_DAYS)
    current = matches.iloc[first:]
    matrices = score_matrices(rate_home[first:], rate_away[first:], rho[first:])
    model = outcome_probabilities(matrices)
    market = implied_probabilities(current[["AvgH", "AvgD", "AvgA"]])

    # Últimos partidos jugados, para mostrarlos cuando la fuente no trae próximos partidos.
    last = slice(-RECENT_MATCHES, None)
    recent = current.tail(RECENT_MATCHES)[MATCH_KEY + ["FTHG", "FTAG", "FTR"]].copy()
    recent["exp_goals_home"], recent["exp_goals_away"] = rate_home[first:][last], rate_away[first:][last]
    recent[MODEL_COLS] = model[last]
    recent["p_over25"] = over_probability(matrices)[last]
    recent[MARKET_COLS] = market[last]
    recent["market_over25"] = implied_probabilities(current[["AvgUnder25", "AvgOver25"]])[:, 1][last]
    recent_rows = [_settled_row(row) for row in recent.itertuples(index=False)]

    keep = ~np.isnan(market).any(axis=1)
    if not keep.any():
        return None
    outcomes = outcome_index(current["FTR"])[keep]
    model, market = model[keep], market[keep]

    rows = np.arange(len(outcomes))
    counts = rows + 1
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for probs, label in [(model, "Modelo"), (market, "Mercado")]:
        ax.plot(counts, np.cumsum(-np.log(probs[rows, outcomes])) / counts, label=label)
    ax.set_xlabel("Partidos jugados en la temporada")
    ax.set_ylabel("Log loss acumulado (menos es mejor)")
    ax.legend()
    ax.grid(alpha=0.3)
    chart.parent.mkdir(exist_ok=True)
    fig.savefig(chart, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return {
        "n": len(outcomes), "chart": chart.name,
        "model": f"{log_loss(model, outcomes):.4f}", "market": f"{log_loss(market, outcomes):.4f}",
        "recent": recent_rows,
    }


def _strengths(matches: pd.DataFrame, season: str, as_of) -> list[dict]:
    current = matches[matches["Season"] == season]
    teams = sorted(set(current["HomeTeam"]) | set(current["AwayTeam"]))
    table = team_strengths(fit_goal_model(matches, as_of), teams)
    return [
        {"rank": i + 1, "team": r.team, "goals_for": f"{r.goals_for:.2f}", "goals_against": f"{r.goals_against:.2f}",
         "difference": f"{r.difference:+.2f}"}
        for i, r in enumerate(table.itertuples(index=False))
    ]


def _betting_summary() -> list[dict]:
    """Resultado de la simulación de apuestas, sin ventaja mínima (ver reports/betting.md)."""
    table = pd.read_csv(ROOT / "reports" / "betting_summary.csv", dtype=str)
    table = table[table["Ventaja mínima"] == "0%"]
    return [
        {"model": r["Modelo"], "odds": r["Cuotas"], "bets": r["Apuestas"], "roi": r["ROI"],
         "se": r["Error estándar"], "seasons": r["Temporadas en positivo"]}
        for _, r in table.iterrows()
    ]


def _historical_models() -> list[dict]:
    """Métricas 1X2 de la evaluación histórica. Todas las temporadas de prueba tienen 380 partidos,
    así que el promedio por temporada es igual al valor global del informe."""
    metrics = pd.read_csv(ROOT / "reports" / "model_metrics_by_season.csv")
    table = metrics[metrics["market"] == "1X2"].groupby("model")[["log_loss", "brier", "rps"]].mean()
    table = table.sort_values("log_loss", ascending=False)
    return [
        {"name": name, "log_loss": f"{r.log_loss:.4f}", "brier": f"{r.brier:.4f}", "rps": f"{r.rps:.4f}",
         "highlight": name == "Dixon-Coles + antigüedad", "market": name.startswith("Mercado")}
        for name, r in zip(table.index, table.itertuples(index=False))
    ]


if __name__ == "__main__":
    main()
