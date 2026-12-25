"""Mide si el xG aproximado con tiros mejora el modelo de goles de la web (Dixon-Coles + antigüedad).

Misma ventana expansiva que scripts/evaluate_models.py. En cada ventana se eligen, solo con
temporadas de entrenamiento, la vida media y cuánto pesan los goles frente al xG con tiros.

Regla de decisión, fijada antes de ver los resultados: el xG pasa a la web solo si baja el log loss
1X2 del modelo actual en al menos MIN_Z errores estándar (diferencia por partido) y no empeora el
log loss de más/menos de 2.5 goles.

Guarda reports/xg_metrics.md y reports/xg_metrics_by_season.csv. No hay nada aleatorio.

Uso (desde la raíz del repo, tarda menos de un minuto):
    python scripts/evaluate_xg.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sports_predictor.football.baselines import outcome_index  # noqa: E402
from sports_predictor.football.data import load_matches  # noqa: E402
from sports_predictor.football.poisson import (  # noqa: E402
    outcome_probabilities,
    over_probability,
    score_matrices,
    walk_forward_expected_goals,
)
from sports_predictor.metrics import brier_score, log_loss, rps  # noqa: E402
from sports_predictor.odds import implied_probabilities  # noqa: E402
from sports_predictor.validation import expanding_season_splits  # noqa: E402

MIN_TRAIN_SEASONS = 3
PENALTY = 10.0
HALF_LIVES = [730, 365, 180]
GOAL_WEIGHTS = [1.0, 0.75, 0.5, 0.25, 0.0]  # 1 = solo goles (modelo actual), 0 = solo xG con tiros
MIN_Z = 2.0
CURRENT, SHOTS, MARKET = "Dixon-Coles + antigüedad (web)", "Dixon-Coles + antigüedad + xG con tiros", "Mercado: promedio"


def _walk(task):
    matches, first, half_life, goal_weight = task
    rate_home, rate_away, rho = walk_forward_expected_goals(matches, first, PENALTY, half_life, goal_weight)
    matrices = score_matrices(rate_home[first:], rate_away[first:], rho[first:])
    probs, p_over = np.full((len(matches), 3), np.nan), np.full(len(matches), np.nan)
    probs[first:], p_over[first:] = outcome_probabilities(matrices), over_probability(matrices)
    return (half_life, goal_weight), probs, np.column_stack([1 - p_over, p_over])


def main() -> None:
    matches = load_matches(ROOT / "data" / "raw")
    season = matches["Season"].to_numpy()
    seasons = list(matches["Season"].unique())
    outcomes = outcome_index(matches["FTR"])
    over = ((matches["FTHG"] + matches["FTAG"]) > 2.5).to_numpy().astype(int)
    first = int((season == seasons[1]).argmax())

    tasks = [(matches, first, h, g) for h, g in product(HALF_LIVES, GOAL_WEIGHTS)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = {key: (p, o) for key, p, o in pool.map(_walk, tasks)}

    market = implied_probabilities(matches[["AvgH", "AvgD", "AvgA"]])
    market_ou = implied_probabilities(matches[["AvgUnder25", "AvgOver25"]])
    chosen, rows = [], []
    final = {m: (np.full((len(matches), 3), np.nan), np.full((len(matches), 2), np.nan)) for m in (CURRENT, SHOTS)}
    final[MARKET] = (market, market_ou)
    tested = np.zeros(len(matches), dtype=bool)
    for train_seasons, test_season in expanding_season_splits(seasons, MIN_TRAIN_SEASONS):
        test = season == test_season
        val = np.isin(season, train_seasons) & (np.arange(len(matches)) >= first)
        tested |= test
        picks = {
            CURRENT: min((k for k in results if k[1] == 1.0), key=lambda k: log_loss(results[k][0][val], outcomes[val])),
            SHOTS: min(results, key=lambda k: log_loss(results[k][0][val], outcomes[val])),
        }
        for model, key in picks.items():
            final[model][0][test], final[model][1][test] = results[key][0][test], results[key][1][test]
        chosen.append({"Temporada de prueba": test_season, "Vida media (web)": str(picks[CURRENT][0]),
                       "Vida media (con tiros)": str(picks[SHOTS][0]), "Peso de los goles": f"{picks[SHOTS][1]:.2f}"})
        for model, (p, p_ou) in final.items():
            rows.append({"test_season": test_season, "model": model, "log_loss": log_loss(p[test], outcomes[test]),
                         "log_loss_over25": log_loss(p_ou[test], over[test])})

    y, y_ou = outcomes[tested], over[tested]
    overall = pd.DataFrame([{
        "Modelo": m, "Log loss": log_loss(p[tested], y), "Brier": brier_score(p[tested], y), "RPS": rps(p[tested], y),
        "Log loss más/menos 2.5": log_loss(o[tested], y_ou),
    } for m, (p, o) in final.items()])
    gain, se = _paired_gain(final[CURRENT][0][tested], final[SHOTS][0][tested], y)
    gain_ou, se_ou = _paired_gain(final[CURRENT][1][tested], final[SHOTS][1][tested], y_ou)
    adopt = gain / se >= MIN_Z and gain_ou >= 0

    by_season = pd.DataFrame(rows)
    by_season.to_csv(ROOT / "reports" / "xg_metrics_by_season.csv", index=False, float_format="%.5f")
    pivot = by_season.pivot(index="test_season", columns="model", values="log_loss")[list(final)]
    pivot.insert(0, "Temporada de prueba", pivot.index)
    lines = [
        "# ¿Ayudan los goles esperados (xG) aproximados con tiros?",
        "",
        "Generado por `python scripts/evaluate_xg.py`. No editar a mano.",
        "",
        "- **Idea:** los goles dependen mucho del azar y los tiros menos. Cada tiro se valora según la frecuencia con la que "
        "termina en gol (una tasa para los tiros a puerta y otra para el resto), y ese xG se mezcla con los goles al ajustar "
        "el ataque y la defensa de cada equipo.",
        "- **No es xG comercial:** solo cuenta tiros, no sabe desde dónde ni cómo se remató.",
        f"- **Evaluación:** los mismos {tested.sum()} partidos de prueba y la misma ventana expansiva que el informe final. En "
        f"cada ventana se eligen, solo con temporadas de entrenamiento, la vida media (entre {HALF_LIVES} días) y el peso de "
        f"los goles (entre {GOAL_WEIGHTS}; 1 es el modelo actual). Las tasas por tiro se estiman en cada fecha solo con partidos anteriores.",
        f"- **Regla fijada de antemano:** pasa a la web si mejora el log loss 1X2 en al menos {MIN_Z:g} errores estándar y no "
        "empeora el de más/menos de 2.5 goles.",
        "- En todas las métricas, menos es mejor.",
        "",
        f"## Global ({tested.sum()} partidos)", "", _markdown_table(overall), "",
        "## Decisión", "",
        f"- Mejora en 1X2: {gain:+.4f} de log loss por partido, error estándar {se:.4f} ({gain / se:+.1f} errores estándar).",
        f"- Mejora en más/menos de 2.5: {gain_ou:+.4f}, error estándar {se_ou:.4f} ({gain_ou / se_ou:+.1f} errores estándar).",
        f"- **{'Cumple la regla: pasa a la web.' if adopt else 'No cumple la regla: la web sigue con el modelo actual.'}**", "",
        "## Elecciones en cada ventana (solo con entrenamiento)", "", _markdown_table(pd.DataFrame(chosen)), "",
        "## Log loss 1X2 por temporada de prueba", "", _markdown_table(pivot), "",
    ]
    (ROOT / "reports" / "xg_metrics.md").write_text("\n".join(lines), encoding="utf-8")
    print(overall.to_string(index=False, float_format="%.4f"))
    print("\n".join(lines[lines.index("## Decisión") + 2:lines.index("## Decisión") + 5]))


def _paired_gain(current, candidate, y):
    """Cuánto baja el log loss por partido al pasar de `current` a `candidate`, y su error estándar."""
    rows = np.arange(len(y))
    diff = np.log(candidate[rows, y]) - np.log(current[rows, y])
    return diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff))


def _markdown_table(df: pd.DataFrame) -> str:
    def fmt(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep] + body)


if __name__ == "__main__":
    main()
