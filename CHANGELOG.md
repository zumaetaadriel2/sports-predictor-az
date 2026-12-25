# Changelog

Todos los cambios relevantes de este proyecto se documentan en este archivo.
El formato sigue [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y el proyecto usa
[versionado semántico](https://semver.org/lang/es/).

## [Unreleased]

### Added
- Mercados de goles: valor en más/menos de 2.5 con la cuota de Bet365 y su registro con dinero ficticio, y probabilidad con cuota justa de ambos anotan (la fuente no trae cuotas de ese mercado). Creerle solo al modelo en más/menos de 2.5 perdió un 5.0 % (± 2.9 %) en partidos pasados.

## [0.4.0] - 2026-12-25

Valor en las cuotas, comparación entre casas y publicación diaria.

### Added
- Valor en las cuotas: el sitio muestra la mejor cuota y casa de cada partido, la cuota justa, el valor y la comparación entre casas, y lleva un registro con dinero ficticio de las señales, comparado con la cuota de cierre.
- Evaluación de las señales de valor (`reports/value.md`): no se detecta que el modelo aporte información que el mercado no tenga (peso 0 en las 8 temporadas) y las señales no demuestran ganancias.
- El historial guarda las cuotas de cada casa en el momento de publicar (`odds.csv` en la rama `site-data`).
- Goles esperados (xG) aproximados con tiros, mezclados con los goles al ajustar el modelo (`reports/xg_metrics.md`). No mejoraron el 1X2 y mejoraron muy poco el más/menos de 2.5, así que el sitio no los usa.

### Changed
- El sitio se actualiza todos los días, con tres intentos diarios, porque GitHub retrasa las tareas programadas varias horas.

### Fixed
- Ya no se publican predicciones de partidos que empezaron: se guarda la hora de inicio y la de publicación, y se descarta lo que llega tarde. La única predicción publicada tarde (27/11/2026) queda fuera de las métricas del sitio.
- Un fallo de red al leer la rama `site-data` detiene la actualización, en vez de empezar un historial nuevo.

## [0.3.0] - 2026-11-27

Combinación de modelos y simulación de apuestas contra el mercado.

### Added
- Combinación ponderada de Elo, Dixon-Coles + antigüedad y LightGBM, con pesos elegidos en cada ventana repitiendo la ventana expansiva dentro de las temporadas de entrenamiento (log loss 1X2 0.9716, el mejor modelo propio).
- LightGBM con hiperparámetros ajustados de la misma forma, y recalibración con escalado de temperatura. Ninguno de los dos mejoró de forma apreciable.
- Simulación de apuestas (`reports/betting.md` y sección "¿Sirve para apostar?" en el sitio): con cuotas reales el modelo pierde aproximadamente el margen de la casa, y ni con la mejor cuota del mercado aparece una ventaja.

## [0.2.0] - 2026-11-26

Demo web pública con predicciones de los próximos partidos, actualizada automáticamente.

### Added
- Predicción de los próximos partidos con el modelo Dixon-Coles + antigüedad e historial de predicciones publicadas, que nunca se reescribe.
- Sitio estático de demostración (`scripts/build_site.py`): próxima jornada, rendimiento en la temporada en curso, resultados históricos, fuerza de los equipos y metodología.
- Flujos de GitHub Actions: pruebas en cada PR y publicación automática del sitio en GitHub Pages tres veces por semana, con el historial de predicciones en la rama `site-data`.
- Descarga del archivo de próximos partidos (`scripts/download_data.py --fixtures`).
- Cuando la fuente no trae próximos partidos (parones, receso de verano), el sitio muestra los últimos 10 partidos con la predicción reconstruida del modelo y del mercado.

### Changed
- `scripts/download_data.py --include-current` vuelve a bajar siempre la temporada en curso.

### Fixed
- Las métricas por temporada se guardan con más decimales, para que las cifras que muestra el sitio coincidan con el informe final.

## [0.1.0] - 2026-11-11

Primera versión: predicción del resultado 1X2 y de los goles de la Premier League, comparada contra el mercado.

### Added
- Carga y limpieza de los CSV de football-data.co.uk (temporadas 2015/16 a 2025/26, 4180 partidos), con validaciones.
- Revisión de las columnas de cuotas disponibles por temporada (`docs/ODDS_COLUMNS.md`).
- Métricas log loss, Brier y RPS, curva de calibración, probabilidades implícitas sin el margen de la casa y división temporal de ventana expansiva.
- Baselines: frecuencias históricas y Elo con ventaja de local, con ajuste opcional de sus parámetros dentro del entrenamiento.
- Modelo de goles de Poisson, con corrección de Dixon-Coles y peso por antigüedad de los partidos.
- Modelo LightGBM con forma reciente, forma de local o visitante, días de descanso, Elo y goles esperados.
- Informe final (`reports/final_report.md`) y prueba final sobre la temporada reservada 2026/27 (`reports/final_test.md`).

### Resultados
Resultado 1X2, log loss en 3040 partidos de prueba (2018/19 a 2025/26); menos es mejor:

| Modelo | Log loss |
|---|---|
| Frecuencias históricas | 1.0675 |
| LightGBM | 0.9808 |
| Elo fijo | 0.9786 |
| Dixon-Coles + antigüedad | 0.9739 |
| Mercado (promedio, sin margen) | 0.9584 |

El mejor modelo propio supera al baseline ingenuo y al Elo por un margen pequeño, y queda por debajo del mercado.

[0.4.0]: https://github.com/zumaetaadriel2/sports-predictor-az/releases/tag/v0.4.0
[0.3.0]: https://github.com/zumaetaadriel2/sports-predictor-az/releases/tag/v0.3.0
[0.2.0]: https://github.com/zumaetaadriel2/sports-predictor-az/releases/tag/v0.2.0
[0.1.0]: https://github.com/zumaetaadriel2/sports-predictor-az/releases/tag/v0.1.0
