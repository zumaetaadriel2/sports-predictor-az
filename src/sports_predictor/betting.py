"""Simulación de apuestas a partir de probabilidades y cuotas decimales. Sirve para cualquier deporte.

No es una estrategia recomendada: sirve para medir si las probabilidades de un modelo tienen
ventaja frente a las cuotas del mercado.
"""
import numpy as np


def best_value(probs, odds):
    """Resultado con mayor valor esperado de cada partido y ese valor (probabilidad × cuota − 1).

    Los resultados sin cuota se ignoran; un partido sin ninguna cuota tiene valor −inf.
    """
    value = np.asarray(probs, dtype=float) * np.asarray(odds, dtype=float) - 1
    value = np.where(np.isnan(value), -np.inf, value)
    pick = value.argmax(axis=1)
    return pick, value[np.arange(len(value)), pick]


def flat_bets(probs, odds, outcomes, threshold: float = 0.0):
    """Una apuesta de 1 unidad por partido al resultado con mayor valor esperado según el modelo.

    Solo se apuesta si el mejor valor esperado del partido (ver `best_value`) supera `threshold`.

    Devuelve (máscara de partidos en los que se apostó, ganancia de cada apuesta en unidades):
    cuota − 1 si se acierta, −1 si no.
    """
    odds = np.asarray(odds, dtype=float)
    pick, value = best_value(probs, odds)
    bet = value > threshold
    profit = np.where(pick == np.asarray(outcomes, dtype=int), odds[np.arange(len(odds)), pick] - 1, -1.0)
    return bet, profit[bet]


def closing_line_value(taken_odds, closing_probs) -> np.ndarray:
    """Cuánto mejor fue la cuota tomada que la cuota justa de cierre: cuota × probabilidad de cierre − 1.

    El cierre resume toda la información previa al partido. Si es positivo de forma sostenida, hay
    indicio de ventaja, y se nota con muchas menos apuestas que en la ganancia.
    """
    return np.asarray(taken_odds, dtype=float) * np.asarray(closing_probs, dtype=float) - 1
