"""Goles esperados (xG) aproximados a partir de los tiros.

Los goles de un partido dependen mucho del azar; los tiros, menos. Aquí se valora cada tiro según
la frecuencia con la que terminan en gol:

    xG = tasa_a_puerta × tiros a puerta + tasa_fuera × tiros que no fueron a puerta

No es el xG comercial, que conoce la posición y el tipo de cada tiro: solo cuenta tiros.
"""
import numpy as np
from scipy.optimize import nnls


def shot_rates(shots, on_target, goals, weights=None) -> np.ndarray:
    """Tasas de gol (a puerta, fuera) que mejor explican los goles, por mínimos cuadrados no negativos.

    Se reescalan para que el xG total sea igual a los goles totales (ponderados por `weights`).
    """
    on_target = np.asarray(on_target, dtype=float)
    off_target = np.asarray(shots, dtype=float) - on_target
    goals = np.asarray(goals, dtype=float)
    w = np.ones(len(goals)) if weights is None else np.asarray(weights, dtype=float)
    design = np.column_stack([on_target, off_target])
    rates, _ = nnls(design * np.sqrt(w)[:, None], goals * np.sqrt(w))
    return rates * (w @ goals) / (w @ (design @ rates))


def shot_xg(shots, on_target, rates) -> np.ndarray:
    """xG aproximado de cada equipo en cada partido con las tasas dadas."""
    on_target = np.asarray(on_target, dtype=float)
    return rates[0] * on_target + rates[1] * (np.asarray(shots, dtype=float) - on_target)
