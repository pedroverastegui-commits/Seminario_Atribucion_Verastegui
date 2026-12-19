# Conjuntos de datos

Los datos no se incluyen en el repositorio. Descárgalos de sus fuentes oficiales, guárdalos en `data/raw/` y registra su huella con `sha256sum data/raw/* > data/raw/SHA256SUMS`.

| Conjunto | Uso | Fuente |
| --- | --- | --- |
| Criteo Attribution Modeling for Bidding | H3, H4, H5; calibración | https://ailab.criteo.com/criteo-attribution-modeling-bidding-dataset/ |
| Google Analytics 360 (Google Merchandise Store) | H3 | Conjunto público de BigQuery `bigquery-public-data.google_analytics_sample` |
| UCI Bank Marketing | Calibración del simulador | https://archive.ics.uci.edu/dataset/222/bank+marketing |
| Criteo Uplift | Contraste causal de H2 | https://ailab.criteo.com/criteo-uplift-prediction-dataset/ |
| Hillstrom (MineThatData) | Contraste causal de H2 | https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html |
| X5 RetailHero | Contraste causal de H2 | https://ods.ai/competitions/x5-retailhero-uplift-modeling/data |

Cada conjunto se usa según sus condiciones de uso. Ninguno contiene datos personales identificables.
