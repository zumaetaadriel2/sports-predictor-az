"""Mide si las señales de valor que muestra la web habrían funcionado en el pasado.

Valor de una cuota = probabilidad × cuota − 1. Se comparan tres probabilidades:
    Solo modelo      Dixon-Coles + antigüedad, el modelo de la web.
    Mezcla           promedio de modelo y mercado, recalibrado. Es la que usa la web para las señales.
    Solo mercado     la probabilidad promedio del mercado, recalibrada: ¿basta con comparar casas?

Los pesos y la temperatura se eligen en cada ventana solo con temporadas de entrenamiento.
Fijado antes de ver los resultados: la señal de la web usa la mezcla, la mejor cuota entre casas
con nombre y un valor mínimo de SIGNAL_THRESHOLD.

También mide los mercados de goles: más/menos de 2.5 (con cuotas) y ambos anotan (sin cuotas, solo la
calidad de la probabilidad).

Guarda reports/value.md, reports/value_summary.csv y reports/value_goals_summary.csv. No hay nada aleatorio.

Uso (desde la raíz del repo, tarda menos de un minuto):
    python scripts/evaluate_value.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sports_predictor.betting import best_value, closing_line_value, flat_bets  # noqa: E402
from sports_predictor.ensemble import blend, fit_blend_weights, fit_temperature, temperature_scale  # noqa: E402
from sports_predictor.football.baselines import outcome_index  # noqa: E402
from sports_predictor.football.data import BEST_BOOK_COLS, BEST_COLS, load_matches  # noqa: E402
from sports_predictor.football.poisson import (  # noqa: E402
    both_score_probability,
    outcome_probabilities,
    over_probability,
    score_matrices,
    walk_forward_expected_goals,
)
from sports_predictor.football.predict import (  # noqa: E402
    GOALS_MODEL_WEIGHT,
    GOALS_TEMPERATURE,
    HALF_LIFE_DAYS,
    MARKET_TEMPERATURE,
    MODEL_WEIGHT,
    PENALTY,
    SIGNAL_THRESHOLD,
)
from sports_predictor.metrics import log_loss  # noqa: E402
from sports_predictor.odds import implied_probabilities  # noqa: E402
from sports_predictor.validation import expanding_season_splits  # noqa: E402

MIN_TRAIN_SEASONS = 3
WEIGHT_STEP = 0.05
MODEL, BLEND, MARKET = "Solo modelo", "Mezcla modelo y mercado", "Solo mercado"
ODDS = {"Promedio del mercado": "Avg", "Mejor casa con nombre": "Best", "Máximo de todo el mercado": "Max"}
THRESHOLDS = [0.0, 0.02, 0.05]


def main() -> None:
    matches = load_matches(ROOT / "data" / "raw")
    season = matches["Season"].to_numpy()
    seasons = list(matches["Season"].unique())
    y = outcome_index(matches["FTR"])
    first = int((season == seasons[1]).argmax())
    rate_home, rate_away, rho = walk_forward_expected_goals(matches, first, PENALTY, HALF_LIFE_DAYS)
    model = np.full((len(matches), 3), np.nan)
    matrices = score_matrices(rate_home[first:], rate_away[first:], rho[first:])
    model[first:] = outcome_probabilities(matrices)
    market = implied_probabilities(matches[["AvgH", "AvgD", "AvgA"]])
    predicted = np.arange(len(matches)) >= first

    probs = {MODEL: model, BLEND: np.full_like(model, np.nan), MARKET: np.full_like(model, np.nan)}
    closing = implied_probabilities(matches[["AvgCH", "AvgCD", "AvgCA"]])
    chosen, tested = [], np.zeros(len(matches), dtype=bool)
    for train_seasons, test_season in expanding_season_splits(seasons, MIN_TRAIN_SEASONS):
        train, test = np.isin(season, train_seasons) & predicted, season == test_season
        tested |= test
        weight, temperature = _fit(model[train], market[train], y[train])
        probs[BLEND][test] = temperature_scale(blend([model[test], market[test]], (weight, 1 - weight)), temperature)
        market_t = fit_temperature(market[train], y[train])
        probs[MARKET][test] = temperature_scale(market[test], market_t)
        closing[test] = temperature_scale(closing[test], market_t)  # misma corrección que al mercado previo
        chosen.append({"Temporada de prueba": test_season, "Peso del modelo": f"{weight:.2f}",
                       "Temperatura de la mezcla": f"{temperature:.2f}", "Temperatura del mercado": f"{market_t:.2f}"})

    rows = []
    for name, p in probs.items():
        for label, prefix in ODDS.items():
            odds = matches[[f"{prefix}H", f"{prefix}D", f"{prefix}A"]].to_numpy()
            for threshold in THRESHOLDS:
                rows.append({"Probabilidad": name, "Cuotas": label, "Valor mínimo": f"{threshold:.0%}",
                             **_simulate(p[tested], odds[tested], y[tested], closing[tested], season[tested], threshold)})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "reports" / "value_summary.csv", index=False)

    quality = pd.DataFrame([{"Probabilidad": n, "Log loss": log_loss(p[tested], y[tested])}
                            for n, p in {**probs, "Mercado sin recalibrar": market}.items()])
    live_weight, live_temperature = _fit(model[predicted], market[predicted], y[predicted])
    signal = table[(table["Probabilidad"] == BLEND) & (table["Cuotas"] == "Mejor casa con nombre")
                   & (table["Valor mínimo"] == f"{SIGNAL_THRESHOLD:.0%}")].iloc[0]
    best = matches.loc[tested, BEST_COLS].to_numpy()
    bet, profit = flat_bets(probs[BLEND][tested], best, y[tested], SIGNAL_THRESHOLD)
    by_season = pd.DataFrame([
        {"Temporada": s, "Señales": int((season[tested][bet] == s).sum()),
         "Ganancia (unidades)": f"{profit[season[tested][bet] == s].sum():+.1f}"}
        for s in np.unique(season[tested])
    ])
    pick, _ = best_value(probs[BLEND][tested], best)
    book = matches.loc[tested, BEST_BOOK_COLS].to_numpy()[np.arange(len(pick)), pick][bet]
    bet_season = season[tested][bet]
    by_book = pd.DataFrame([
        {"Casa": b, "Señales": int((book == b).sum()), "Ganancia (unidades)": f"{profit[book == b].sum():+.1f}",
         "Última temporada con señales": max(bet_season[book == b])}
        for b in sorted(set(book), key=lambda b: -(book == b).sum())
    ])
    lines = [
        "# ¿Funcionan las señales de valor?",
        "",
        "Generado por `python scripts/evaluate_value.py`. No editar a mano.",
        "",
        f"Simulación sobre los {tested.sum()} partidos de prueba (2018/19 a 2025/26), 1 unidad ficticia por señal.",
        "",
        "- **Valor de una cuota:** probabilidad × cuota − 1. Se apuesta al resultado con más valor si supera el mínimo.",
        "- **Mezcla:** promedio ponderado del modelo de la web y del mercado, recalibrado con temperatura. El peso y la "
        "temperatura se eligen en cada ventana solo con temporadas de entrenamiento.",
        "- **Mejor casa con nombre:** la cuota más alta entre las casas que el archivo identifica (Bet365, Bet&Win, etc.), sin "
        "Betfair Exchange. **Máximo de todo el mercado:** incluye casas sin identificar; es un límite optimista.",
        "- **Ventaja sobre el cierre:** cuota tomada × probabilidad de cierre − 1, desde 2019/20. La probabilidad de cierre va "
        "sin margen y recalibrada igual que la del mercado. En "
        "la mezcla y en el mercado es positiva en buena parte por construcción, porque el valor ya se mide contra ese mismo "
        "mercado: ahí no prueba nada. En el modelo solo sí informa: si es negativa, el mercado no se movió hacia sus apuestas.",
        "- **No incluye** comisiones, impuestos, límites de apuesta ni cuentas cerradas por ganar. No es consejo de apuestas.",
        "",
        f"## La señal que usa la web (fijada de antemano: mezcla, mejor casa con nombre, valor mínimo {SIGNAL_THRESHOLD:.0%})", "",
        f"{signal['Apuestas']} apuestas, ROI {signal['ROI']} (error estándar {signal['Error estándar']}), "
        f"{signal['Temporadas en positivo']} temporadas en positivo, ventaja sobre el cierre {signal['Ventaja sobre el cierre']}.", "",
        _markdown_table(by_season), "",
        _markdown_table(by_book), "",
        "La cantidad de señales depende de las casas que trae el archivo en cada temporada, y varias de las que las "
        "generaban ya no figuran en los próximos partidos.", "",
        "## Todas las variantes", "", _markdown_table(table), "",
        "## Calidad de cada probabilidad (menos es mejor)", "", _markdown_table(quality), "",
        "La recalibración no mejora por sí sola al mercado. Su efecto práctico es que marca menos señales en cuotas muy "
        "altas, donde el resultado depende de unos pocos aciertos.", "",
        "## Elecciones en cada ventana", "", _markdown_table(pd.DataFrame(chosen)), "",
        f"Con todas las temporadas hasta {seasons[-1]}, que es lo que usa la web: peso del modelo {live_weight:.2f}, "
        f"temperatura {live_temperature:.3f}.", "",
    ]
    lines += _goals_report(matches, matrices, first, seasons)
    (ROOT / "reports" / "value.md").write_text("\n".join(lines), encoding="utf-8")
    print(quality.to_string(index=False, float_format="%.4f"))
    print(pd.DataFrame(chosen).to_string(index=False))
    print(table.to_string(index=False))
    print(f"Web: peso del modelo {live_weight:.2f}, temperatura {live_temperature:.3f}")
    if (round(live_weight, 2), round(live_temperature, 3)) != (MODEL_WEIGHT, MARKET_TEMPERATURE):
        print("AVISO: no coincide con MODEL_WEIGHT y MARKET_TEMPERATURE de football/predict.py; hay que actualizarlos.")


def _goals_report(matches, matrices, first, seasons) -> list[str]:
    """Más/menos de 2.5 goles (mismo método que el 1X2) y ambos anotan. Columnas en orden (no, sí)."""
    season = matches["Season"].to_numpy()
    predicted = np.arange(len(matches)) >= first
    over = ((matches["FTHG"] + matches["FTAG"]) > 2.5).to_numpy().astype(int)
    btts = ((matches["FTHG"] > 0) & (matches["FTAG"] > 0)).to_numpy().astype(int)
    model, btts_model = np.full((len(matches), 2), np.nan), np.full((len(matches), 2), np.nan)
    for target, p in ((model, over_probability(matrices)), (btts_model, both_score_probability(matrices))):
        target[first:] = np.column_stack([1 - p, p])
    market = implied_probabilities(matches[["AvgUnder25", "AvgOver25"]])
    closing = implied_probabilities(matches[["AvgCUnder25", "AvgCOver25"]])
    mixed, base = np.full_like(model, np.nan), np.full_like(model, np.nan)
    weights, tested = [], np.zeros(len(matches), dtype=bool)
    for train_seasons, test_season in expanding_season_splits(seasons, MIN_TRAIN_SEASONS):
        train, test = np.isin(season, train_seasons) & predicted, season == test_season
        tested |= test
        weight, temperature = _fit(model[train], market[train], over[train])
        mixed[test] = temperature_scale(blend([model[test], market[test]], (weight, 1 - weight)), temperature)
        closing[test] = temperature_scale(closing[test], fit_temperature(market[train], over[train]))
        base[test] = [1 - btts[train].mean(), btts[train].mean()]
        weights.append(f"{weight:.2f}")

    rows = []
    for name, p in ((MODEL, model), (BLEND, mixed)):
        for label, prefix in (("Bet365", "B365"), ("Máximo de todo el mercado", "Max")):
            odds = matches[[f"{prefix}Under25", f"{prefix}Over25"]].to_numpy(dtype=float)
            for threshold in THRESHOLDS:
                rows.append({"Probabilidad": name, "Cuotas": label, "Valor mínimo": f"{threshold:.0%}",
                             **_simulate(p[tested], odds[tested], over[tested], closing[tested], season[tested], threshold)})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "reports" / "value_goals_summary.csv", index=False)

    at, y = np.arange(tested.sum()), btts[tested]
    gain = np.log(btts_model[tested][at, y]) - np.log(base[tested][at, y])
    live = _fit(model[predicted], market[predicted], over[predicted])
    print(table.to_string(index=False))
    print(f"Goles: pesos {weights}; web: peso del modelo {live[0]:.2f}, temperatura {live[1]:.3f}")
    if (round(live[0], 2), round(live[1], 3)) != (GOALS_MODEL_WEIGHT, GOALS_TEMPERATURE):
        print("AVISO: no coincide con GOALS_MODEL_WEIGHT y GOALS_TEMPERATURE de football/predict.py; hay que actualizarlos.")
    return [
        "## Más/menos de 2.5 goles", "",
        "Mismo método. Bet365 es la única casa con nombre que trae este mercado, desde 2019/20.", "",
        _markdown_table(table), "",
        f"Peso elegido para el modelo en cada ventana: {', '.join(weights)}. Log loss: modelo "
        f"{log_loss(model[tested], over[tested]):.4f}, mezcla {log_loss(mixed[tested], over[tested]):.4f}, "
        f"mercado {log_loss(market[tested], over[tested]):.4f}.", "",
        "## Ambos anotan", "",
        "La fuente no trae cuotas de este mercado, así que no se puede medir si daría ganancias. Solo se mide la "
        "probabilidad del modelo contra decir siempre la frecuencia histórica.", "",
        f"- Log loss: modelo {log_loss(btts_model[tested], y):.4f}, frecuencia histórica {log_loss(base[tested], y):.4f}.",
        f"- Mejora por partido: {gain.mean():+.4f}, error estándar {gain.std(ddof=1) / np.sqrt(len(gain)):.4f}.",
        f"- Promedio predicho {btts_model[tested][:, 1].mean():.1%}, ocurrido {y.mean():.1%}.", "",
    ]


def _fit(model, market, y):
    """Peso del modelo en la mezcla y temperatura, elegidos con el log loss de los partidos dados."""
    weights = fit_blend_weights([model, market], y, WEIGHT_STEP)
    return weights[0], fit_temperature(blend([model, market], weights), y)


def _simulate(probs, odds, y, closing, season, threshold) -> dict:
    bet, profit = flat_bets(probs, odds, y, threshold)
    if len(profit) < 2:
        return {"Apuestas": int(bet.sum()), "ROI": "–", "Error estándar": "–", "Temporadas en positivo": "–",
                "Ventaja sobre el cierre": "–", "Error del cierre": "–"}
    pick, _ = best_value(probs, odds)
    rows = np.arange(len(pick))
    clv = closing_line_value(odds[rows, pick], closing[rows, pick])[bet]
    clv = clv[~np.isnan(clv)]
    by_season = [profit[season[bet] == s].mean() for s in np.unique(season[bet])]
    return {
        "Apuestas": int(bet.sum()), "ROI": f"{profit.mean():+.1%}",
        "Error estándar": f"{profit.std(ddof=1) / np.sqrt(len(profit)):.1%}",
        "Temporadas en positivo": f"{sum(r > 0 for r in by_season)} de {len(by_season)}",
        "Ventaja sobre el cierre": f"{clv.mean():+.1%}", "Error del cierre": f"{clv.std(ddof=1) / np.sqrt(len(clv)):.1%}",
    }


def _markdown_table(df: pd.DataFrame) -> str:
    def fmt(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep] + body)


if __name__ == "__main__":
    main()
