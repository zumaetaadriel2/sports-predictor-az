# ¿Ayudan los goles esperados (xG) aproximados con tiros?

Generado por `python scripts/evaluate_xg.py`. No editar a mano.

- **Idea:** los goles dependen mucho del azar y los tiros menos. Cada tiro se valora según la frecuencia con la que termina en gol (una tasa para los tiros a puerta y otra para el resto), y ese xG se mezcla con los goles al ajustar el ataque y la defensa de cada equipo.
- **No es xG comercial:** solo cuenta tiros, no sabe desde dónde ni cómo se remató.
- **Evaluación:** los mismos 3040 partidos de prueba y la misma ventana expansiva que el informe final. En cada ventana se eligen, solo con temporadas de entrenamiento, la vida media (entre [730, 365, 180] días) y el peso de los goles (entre [1.0, 0.75, 0.5, 0.25, 0.0]; 1 es el modelo actual). Las tasas por tiro se estiman en cada fecha solo con partidos anteriores.
- **Regla fijada de antemano:** pasa a la web si mejora el log loss 1X2 en al menos 2 errores estándar y no empeora el de más/menos de 2.5 goles.
- En todas las métricas, menos es mejor.

## Global (3040 partidos)

| Modelo | Log loss | Brier | RPS | Log loss más/menos 2.5 |
|---|---|---|---|---|
| Dixon-Coles + antigüedad (web) | 0.9739 | 0.5783 | 0.2015 | 0.6822 |
| Dixon-Coles + antigüedad + xG con tiros | 0.9745 | 0.5787 | 0.2016 | 0.6814 |
| Mercado: promedio | 0.9584 | 0.5680 | 0.1965 | 0.6755 |

## Decisión

- Mejora en 1X2: -0.0006 de log loss por partido, error estándar 0.0004 (-1.6 errores estándar).
- Mejora en más/menos de 2.5: +0.0008, error estándar 0.0003 (+2.8 errores estándar).
- **No cumple la regla: la web sigue con el modelo actual.**

## Elecciones en cada ventana (solo con entrenamiento)

| Temporada de prueba | Vida media (web) | Vida media (con tiros) | Peso de los goles |
|---|---|---|---|
| 2018/19 | 365 | 365 | 0.75 |
| 2019/20 | 365 | 365 | 1.00 |
| 2020/21 | 365 | 365 | 1.00 |
| 2021/22 | 365 | 365 | 0.75 |
| 2022/23 | 365 | 365 | 1.00 |
| 2023/24 | 365 | 365 | 1.00 |
| 2024/25 | 365 | 365 | 1.00 |
| 2025/26 | 365 | 365 | 1.00 |

## Log loss 1X2 por temporada de prueba

| Temporada de prueba | Dixon-Coles + antigüedad (web) | Dixon-Coles + antigüedad + xG con tiros | Mercado: promedio |
|---|---|---|---|
| 2018/19 | 0.9035 | 0.9058 | 0.8936 |
| 2019/20 | 0.9723 | 0.9723 | 0.9726 |
| 2020/21 | 1.0156 | 1.0156 | 1.0042 |
| 2021/22 | 0.9532 | 0.9555 | 0.9360 |
| 2022/23 | 0.9944 | 0.9944 | 0.9658 |
| 2023/24 | 0.9328 | 0.9328 | 0.9093 |
| 2024/25 | 0.9932 | 0.9932 | 0.9706 |
| 2025/26 | 1.0261 | 1.0261 | 1.0153 |
