# ¿Funcionan las señales de valor?

Generado por `python scripts/evaluate_value.py`. No editar a mano.

Simulación sobre los 3040 partidos de prueba (2018/19 a 2025/26), 1 unidad ficticia por señal.

- **Valor de una cuota:** probabilidad × cuota − 1. Se apuesta al resultado con más valor si supera el mínimo.
- **Mezcla:** promedio ponderado del modelo de la web y del mercado, recalibrado con temperatura. El peso y la temperatura se eligen en cada ventana solo con temporadas de entrenamiento.
- **Mejor casa con nombre:** la cuota más alta entre las casas que el archivo identifica (Bet365, Bet&Win, etc.), sin Betfair Exchange. **Máximo de todo el mercado:** incluye casas sin identificar; es un límite optimista.
- **Ventaja sobre el cierre:** cuota tomada × probabilidad de cierre − 1, desde 2019/20. La probabilidad de cierre va sin margen y recalibrada igual que la del mercado. En la mezcla y en el mercado es positiva en buena parte por construcción, porque el valor ya se mide contra ese mismo mercado: ahí no prueba nada. En el modelo solo sí informa: si es negativa, el mercado no se movió hacia sus apuestas.
- **No incluye** comisiones, impuestos, límites de apuesta ni cuentas cerradas por ganar. No es consejo de apuestas.

## La señal que usa la web (fijada de antemano: mezcla, mejor casa con nombre, valor mínimo 2%)

382 apuestas, ROI +4.9% (error estándar 4.6%), 2 de 8 temporadas en positivo, ventaja sobre el cierre +2.7%.

| Temporada | Señales | Ganancia (unidades) |
|---|---|---|
| 2018/19 | 137 | +29.1 |
| 2019/20 | 188 | -3.7 |
| 2020/21 | 25 | +4.8 |
| 2021/22 | 9 | -6.2 |
| 2022/23 | 7 | -1.6 |
| 2023/24 | 2 | -0.5 |
| 2024/25 | 13 | -2.3 |
| 2025/26 | 1 | -1.0 |

| Casa | Señales | Ganancia (unidades) | Última temporada con señales |
|---|---|---|---|
| Interwetten | 144 | +32.1 | 2022/23 |
| Pinnacle | 138 | -2.9 | 2022/23 |
| VC Bet | 34 | -0.3 | 2020/21 |
| Bet&Win | 33 | -3.4 | 2024/25 |
| Bet365 | 18 | -5.7 | 2024/25 |
| 1xBet | 10 | -1.1 | 2024/25 |
| William Hill | 4 | +0.9 | 2023/24 |
| BetMGM | 1 | -1.0 | 2025/26 |

La cantidad de señales depende de las casas que trae el archivo en cada temporada, y varias de las que las generaban ya no figuran en los próximos partidos.

## Todas las variantes

| Probabilidad | Cuotas | Valor mínimo | Apuestas | ROI | Error estándar | Temporadas en positivo | Ventaja sobre el cierre | Error del cierre |
|---|---|---|---|---|---|---|---|---|
| Solo modelo | Promedio del mercado | 0% | 2699 | -6.4% | 3.8% | 2 de 8 | -8.1% | 0.2% |
| Solo modelo | Promedio del mercado | 2% | 2497 | -6.9% | 4.1% | 2 de 8 | -8.3% | 0.2% |
| Solo modelo | Promedio del mercado | 5% | 2168 | -6.6% | 4.5% | 2 de 8 | -8.8% | 0.2% |
| Solo modelo | Mejor casa con nombre | 0% | 2946 | -1.9% | 3.9% | 2 de 8 | -4.0% | 0.2% |
| Solo modelo | Mejor casa con nombre | 2% | 2771 | -3.3% | 4.1% | 2 de 8 | -4.1% | 0.2% |
| Solo modelo | Mejor casa con nombre | 5% | 2484 | -2.2% | 4.4% | 2 de 8 | -4.4% | 0.2% |
| Solo modelo | Máximo de todo el mercado | 0% | 3018 | -0.3% | 4.0% | 2 de 8 | -2.0% | 0.2% |
| Solo modelo | Máximo de todo el mercado | 2% | 2912 | -0.6% | 4.1% | 2 de 8 | -2.0% | 0.2% |
| Solo modelo | Máximo de todo el mercado | 5% | 2638 | -0.1% | 4.4% | 2 de 8 | -2.1% | 0.2% |
| Mezcla modelo y mercado | Promedio del mercado | 0% | 466 | -0.2% | 3.5% | 1 de 3 | +1.1% | 0.3% |
| Mezcla modelo y mercado | Promedio del mercado | 2% | 51 | -4.9% | 10.0% | 0 de 1 | +2.5% | 0.7% |
| Mezcla modelo y mercado | Promedio del mercado | 5% | 0 | – | – | – | – | – |
| Mezcla modelo y mercado | Mejor casa con nombre | 0% | 1383 | +1.1% | 2.6% | 3 de 8 | +1.0% | 0.2% |
| Mezcla modelo y mercado | Mejor casa con nombre | 2% | 382 | +4.9% | 4.6% | 2 de 8 | +2.7% | 0.4% |
| Mezcla modelo y mercado | Mejor casa con nombre | 5% | 24 | +6.2% | 23.9% | 3 de 6 | +6.6% | 2.9% |
| Mezcla modelo y mercado | Máximo de todo el mercado | 0% | 2541 | +0.3% | 2.3% | 4 de 8 | +2.0% | 0.1% |
| Mezcla modelo y mercado | Máximo de todo el mercado | 2% | 1066 | +6.9% | 3.8% | 7 de 8 | +3.7% | 0.3% |
| Mezcla modelo y mercado | Máximo de todo el mercado | 5% | 119 | -6.6% | 10.7% | 3 de 8 | +8.0% | 0.9% |
| Solo mercado | Promedio del mercado | 0% | 466 | -0.2% | 3.5% | 1 de 3 | +1.1% | 0.3% |
| Solo mercado | Promedio del mercado | 2% | 51 | -4.9% | 10.0% | 0 de 1 | +2.5% | 0.7% |
| Solo mercado | Promedio del mercado | 5% | 0 | – | – | – | – | – |
| Solo mercado | Mejor casa con nombre | 0% | 1383 | +1.1% | 2.6% | 3 de 8 | +1.0% | 0.2% |
| Solo mercado | Mejor casa con nombre | 2% | 382 | +4.9% | 4.6% | 2 de 8 | +2.7% | 0.4% |
| Solo mercado | Mejor casa con nombre | 5% | 24 | +6.2% | 23.9% | 3 de 6 | +6.6% | 2.9% |
| Solo mercado | Máximo de todo el mercado | 0% | 2541 | +0.3% | 2.3% | 4 de 8 | +2.0% | 0.1% |
| Solo mercado | Máximo de todo el mercado | 2% | 1066 | +6.9% | 3.8% | 7 de 8 | +3.7% | 0.3% |
| Solo mercado | Máximo de todo el mercado | 5% | 119 | -6.6% | 10.7% | 3 de 8 | +8.0% | 0.9% |

## Calidad de cada probabilidad (menos es mejor)

| Probabilidad | Log loss |
|---|---|
| Solo modelo | 0.9739 |
| Mezcla modelo y mercado | 0.9588 |
| Solo mercado | 0.9588 |
| Mercado sin recalibrar | 0.9584 |

La recalibración no mejora por sí sola al mercado. Su efecto práctico es que marca menos señales en cuotas muy altas, donde el resultado depende de unos pocos aciertos.

## Elecciones en cada ventana

| Temporada de prueba | Peso del modelo | Temperatura de la mezcla | Temperatura del mercado |
|---|---|---|---|
| 2018/19 | 0.00 | 0.90 | 0.90 |
| 2019/20 | 0.00 | 0.87 | 0.87 |
| 2020/21 | 0.00 | 0.91 | 0.91 |
| 2021/22 | 0.00 | 0.95 | 0.95 |
| 2022/23 | 0.00 | 0.94 | 0.94 |
| 2023/24 | 0.00 | 0.94 | 0.94 |
| 2024/25 | 0.00 | 0.93 | 0.93 |
| 2025/26 | 0.00 | 0.94 | 0.94 |

Con todas las temporadas hasta 2025/26, que es lo que usa la web: peso del modelo 0.00, temperatura 0.951.

## Más/menos de 2.5 goles

Mismo método. Bet365 es la única casa con nombre que trae este mercado, desde 2019/20.

| Probabilidad | Cuotas | Valor mínimo | Apuestas | ROI | Error estándar | Temporadas en positivo | Ventaja sobre el cierre | Error del cierre |
|---|---|---|---|---|---|---|---|---|
| Solo modelo | Bet365 | 0% | 1713 | -5.1% | 2.6% | 2 de 7 | -5.3% | 0.2% |
| Solo modelo | Bet365 | 2% | 1376 | -5.0% | 2.9% | 3 de 7 | -5.3% | 0.2% |
| Solo modelo | Bet365 | 5% | 984 | -1.8% | 3.6% | 4 de 7 | -5.4% | 0.2% |
| Solo modelo | Máximo de todo el mercado | 0% | 2725 | -2.7% | 2.1% | 3 de 8 | -1.6% | 0.1% |
| Solo modelo | Máximo de todo el mercado | 2% | 2306 | -2.1% | 2.3% | 3 de 8 | -1.6% | 0.2% |
| Solo modelo | Máximo de todo el mercado | 5% | 1734 | -2.8% | 2.7% | 3 de 8 | -1.6% | 0.2% |
| Mezcla modelo y mercado | Bet365 | 0% | 6 | -13.3% | 57.0% | 1 de 3 | -0.4% | 4.7% |
| Mezcla modelo y mercado | Bet365 | 2% | 2 | +0.0% | 100.0% | 0 de 1 | +6.8% | 6.7% |
| Mezcla modelo y mercado | Bet365 | 5% | 0 | – | – | – | – | – |
| Mezcla modelo y mercado | Máximo de todo el mercado | 0% | 956 | -4.5% | 3.1% | 4 de 8 | +0.6% | 0.3% |
| Mezcla modelo y mercado | Máximo de todo el mercado | 2% | 93 | -5.3% | 10.0% | 4 de 7 | +6.3% | 2.0% |
| Mezcla modelo y mercado | Máximo de todo el mercado | 5% | 6 | +4.0% | 65.8% | 1 de 3 | +30.4% | 13.9% |

Peso elegido para el modelo en cada ventana: 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00. Log loss: modelo 0.6822, mezcla 0.6760, mercado 0.6755.

## Ambos anotan

La fuente no trae cuotas de este mercado, así que no se puede medir si daría ganancias. Solo se mide la probabilidad del modelo contra decir siempre la frecuencia histórica.

- Log loss: modelo 0.6893, frecuencia histórica 0.6918.
- Mejora por partido: +0.0025, error estándar 0.0024.
- Promedio predicho 53.3%, ocurrido 53.5%.
