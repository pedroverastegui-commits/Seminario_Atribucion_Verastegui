# MTA-Causal: framework de atribución multi-touch causal con aprendizaje profundo para optimizar la inversión en marketing multicanal bajo restricciones de privacidad

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn)](https://scikit-learn.org/)
[![Licencia del código](https://img.shields.io/badge/C%C3%B3digo-MIT-green)](LICENSE)
[![Datos](https://img.shields.io/badge/Datos-p%C3%BAblicos%20(ver%20ATTRIBUTION.md)-lightgrey)](ATTRIBUTION.md)
[![Estado](https://img.shields.io/badge/Estado-Proyecto%20de%20tesis%20(dic.%202026)-orange)](#estado-del-proyecto)

Repositorio oficial del código, las configuraciones experimentales y el material complementario del proyecto de tesis:

> P. P. Verástegui Roca, **"Atribución multi-touch causal con aprendizaje profundo para optimizar la inversión en marketing multicanal bajo restricciones de privacidad,"** proyecto de tesis de Maestría en Inteligencia Artificial, Universidad Nacional Mayor de San Marcos, 2026. Asesor: L. A. Bravo Roldan.
>
> Unidad de Posgrado, Facultad de Ingeniería de Sistemas e Informática, Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Perú.

> ⚠️ **Alcance.** El framework apoya la decisión de inversión entre canales; no reemplaza un experimento de incrementalidad en campo. La reasignación de presupuesto se evalúa por replay offline, que estima el efecto sin medir la reacción real de los usuarios.

---

## Contenido

- [Resumen](#resumen)
- [Arquitectura del framework](#arquitectura-del-framework)
- [Datos](#datos)
- [Diseño experimental e hipótesis](#diseño-experimental-e-hipótesis)
- [Resultados](#resultados)
- [Configuración experimental](#configuración-experimental)
- [Instalación](#instalación)
- [Uso](#uso)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Ética y gobierno de datos](#ética-y-gobierno-de-datos)
- [Licencia](#licencia)
- [Cita](#cita)

---

## Resumen

Las organizaciones reparten su presupuesto de marketing entre canales con reglas fijas, como el último clic, o con modelos que confunden la presencia de un canal con su efecto: el cliente que ya iba a comprar recibe más mensajes y el canal parece funcionar aunque no haya causado la compra. Además, el fin de las cookies de terceros reduce los datos individuales disponibles para medir.

MTA-Causal es un framework de **cinco etapas** que pasa del recorrido del cliente a la decisión de presupuesto, con una **capa de privacidad** que transforma los datos en reportes agregados, con retraso y con ruido. Compara cuatro familias de modelos:

| Modelo | Familia | Cómo asigna el crédito | Implementación |
|---|---|---|---|
| **M0** | Reglas heurísticas | Por posición: último clic, primer clic, lineal, decaimiento temporal | `models/rules.py` |
| **M1** | Probabilística y teoría de juegos | Efecto de remoción (cadena de Markov) y valor de Shapley | `models/markov_shapley.py` |
| **M2** | Aprendizaje profundo | Pesos de atención de una red LSTM | `models/sequence.py` |
| **M3** | Aprendizaje profundo causal | Cambio contrafactual en la probabilidad de conversión al retirar cada canal, con ajuste por propensión | `models/sequence.py`, `models/causal.py` |

- **Canales del escenario bancario simulado:** correo electrónico, SMS, notificación de aplicación, display y asesor.
- **Espacio experimental:** 4 modelos × 3 niveles de confusión (H2) · 2 conjuntos reales (H3) · 4 niveles de presupuesto (H4) · 12 condiciones de privacidad (H5), cada condición con 5 semillas.

### Aportes

1. Un **simulador de recorridos** con atribución verdadera conocida, calibrado con datos bancarios públicos, que permite medir el error de atribución contra una verdad, algo imposible con datos reales.
2. Un **framework reproducible** que traduce la atribución causal en una reasignación del presupuesto por canal y la evalúa por replay offline.
3. Un **protocolo de evaluación bajo privacidad** que mide cuánto de la mejora se conserva con reportes agregados, con retraso y con ruido diferencial.
4. Código abierto, configuraciones por hipótesis y pruebas automáticas de reproducibilidad (este repositorio).

---

## Arquitectura del framework

![Framework](figures/F1_framework.png)

```
                ┌──────────────────────────── FRAMEWORK MTA-CAUSAL ────────────────────────────┐
 Datos ──► Recorridos ──► Modelo (M0–M3) ──► Atribución por canal ──► Decisión de presupuesto
 simulador   ventana 30 d     P(conversión)      remoción contrafactual     reparto ∝ retorno/costo
 Criteo      últimos 20       del recorrido      o pesos de atención         replay 1/2…1/16
 GA360       contactos
   │
   └──► Capa de privacidad: agregación (diaria/semanal) · retraso (24/72 h) · ruido de Laplace (ε = 0,5 / 1 / 4)
                └────────────────────────────────────────────────────────────────────────────┘
```

El sesgo que el framework busca corregir se resume en el grafo causal de la Figura 3: la intención del cliente aumenta a la vez su exposición a los canales y su probabilidad de convertir.

![Grafo causal](figures/F3_dag_confusion.png)

---

## Datos

Ningún conjunto público reúne recorridos multicanal con costos, contexto bancario y una verdad causal conocida. Por eso el framework combina un simulador propio con conjuntos públicos, cada uno con un papel definido.

| Fuente | Tamaño | Partición | Uso |
|---|---|---|---|
| Simulador propio (5 canales) | 100 000 usuarios por nivel de confusión y semilla | 60/20/20 por usuario | CE1, H2 |
| Criteo Attribution Modeling for Bidding | 16,5 M impresiones · 45 000 conversiones · 700 campañas (30 días) | Temporal: días 1–18 / 19–24 / 25–30 | H3, H4, H5 |
| Google Analytics 360 (Google Merchandise Store) | Sesiones de agosto 2016 a agosto 2017 | Temporal 60/20/20 | H3 |
| UCI Bank Marketing | 45 211 contactos de telemarketing | — | Calibración del simulador |
| Criteo Uplift · Hillstrom · X5 RetailHero | 13,9 M · 64 000 · ≈200 000 usuarios | — | Contraste causal de H2 |

### Construcción de recorridos y partición

| Paso | Regla |
|---|---|
| Recorrido | Contactos ordenados por usuario; ventana de 30 días; últimos 20 contactos |
| Variables por contacto | Canal (embedding), tiempo desde el contacto anterior, clic, costo |
| Canales en Criteo | Las 10 campañas con más impresiones; el resto en una categoría residual |
| Partición | Temporal por fecha del primer contacto; **cada usuario en un solo subconjunto** |
| Submuestreo de negativos | Solo en entrenamiento, con corrección p′ = p / (p + (1 − p)/r) |
| Transformaciones | Ajustadas solo con entrenamiento y aplicadas sin reajuste a validación y prueba |

### Descarga

Los conjuntos públicos no se redistribuyen. Las fuentes oficiales y las instrucciones de descarga están en [`data/README.md`](data/README.md) y [`ATTRIBUTION.md`](ATTRIBUTION.md).

---

## Diseño experimental e hipótesis

![Diseño experimental](figures/F2_diseno_experimental.png)

El estudio sigue la ciencia del diseño (DSRM, Peffers et al., 2007) y la estrategia *Technical Risk & Efficacy* del marco FEDS (Venable et al., 2016). Las comparaciones son pareadas: todos los modelos usan los mismos recorridos, particiones y semillas.

| Enunciado | Qué evalúa | Datos | Prueba | Regla de decisión (α = 0,05) |
|---|---|---|---|---|
| **CE1** | El simulador reproduce los datos de referencia | Simulador, Criteo, UCI | Comparación directa y huella SHA-256 | Diferencias ≤ 10 % y huellas idénticas |
| **H2** | M3 atribuye mejor que M2 con confusión alta | Simulador | Bootstrap pareado (B = 1000) | Límite inferior del IC 95 % de la reducción del MAE > 20 % |
| **H3** | M3 no es inferior a M2 en AUC | Criteo y GA360 | DeLong unilateral | No inferioridad (margen 0,01) en ambos conjuntos |
| **H4** | M3 reduce el CPA frente a last-click | Criteo (replay) | Bootstrap pareado; Holm en presupuestos secundarios | Límite inferior del IC 95 % de la reducción del CPA > 5 % (presupuesto 1/4) |
| **H5** | M3 conserva la mejora bajo privacidad | Criteo transformado | Bootstrap por condición; Holm sobre 12 condiciones | Retención > 80 % |

### Episodios de evaluación (FEDS)

| Episodio | Tipo | Contenido | Estado |
|---|---|---|---|
| E1 | Artificial, formativo | Verificación del simulador (CE1) | Verificación parcial realizada (ver [Resultados](#resultados)) |
| E2 | Artificial, formativo | Piloto de punta a punta; número de semillas | Ene–mar 2027 |
| E3 | Artificial, sumativo | Atribución con verdad conocida (H2) | Mar–abr 2027 |
| E4 | Artificial, sumativo | Predicción y presupuesto (H3, H4) | Abr–may 2027 |
| E5 | Artificial, sumativo | Robustez bajo privacidad (H5) | May 2027 |

---

## Resultados

### Estado del proyecto

Este repositorio acompaña la versión final del **proyecto** de tesis (diciembre de 2026). Los experimentos sumativos (H2 a H5) se ejecutarán entre enero y junio de 2027; esta sección se actualizará con sus resultados.

| Componente | Estado |
|---|---|
| Simulador con atribución verdadera conocida | ✅ Implementado y verificado (CE1, parcial) |
| Recorridos y partición sin fuga | ✅ Implementado y probado |
| M0 reglas · M1 Markov y Shapley | ✅ Implementados y probados |
| M3 de referencia (modelo de resultado contrafactual) | ✅ Implementado y probado |
| M2 LSTM con atención · M3 causal secuencial | 🟡 Implementados; ajuste de hiperparámetros en el piloto (E2) |
| Métricas, replay, bootstrap, DeLong, Holm | ✅ Implementados y probados |
| Capa de privacidad (12 condiciones) | ✅ Implementada y probada |
| Lectores de Criteo y GA360; ejecución de H3–H5 | ⏳ Pendientes (E4, E5) |

### Verificación del simulador (E1, criterio CE1)

Resultado de `python scripts/verify_simulator.py --n-users 100000 --seeds 1 2 3 4 5` (15 ejecuciones; datos en [`results/ce1_verificacion.csv`](results/ce1_verificacion.csv)):

| Nivel de confusión | Tasa de conversión (media; rango) | Diferencia máx. con UCI (11,7 %) | Contactos por usuario | Usuarios sin contacto | Reproducible |
|---|---|---:|---:|---:|:---:|
| Bajo | 11,68 % (11,49–11,89) | 1,8 % | 7,50 | 0,2 % | ✅ 5/5 |
| Medio | 11,70 % (11,53–11,82) | 1,5 % | 7,49 | 2,8 % | ✅ 5/5 |
| Alto | 11,69 % (11,55–11,83) | 1,3 % | 7,49 | 14,3 % | ✅ 5/5 |

- La tasa de conversión queda dentro del umbral de 10 % de CE1 en las 15 ejecuciones, y dos ejecuciones con la misma semilla producen datos idénticos.
- La confusión concentra la exposición en los clientes con más intención: con confusión alta, 14,3 % de los usuarios no recibe ningún contacto y el percentil 95 sube de 14 a 27 contactos.
- **Pendiente para completar CE1:** comparar la longitud de los recorridos y la tasa de conversión con Criteo, una vez descargado el conjunto.

### Atribución verdadera del simulador (media de 5 semillas)

| Nivel | Correo | SMS | Notificación | Display | Asesor |
|---|---:|---:|---:|---:|---:|
| Bajo | 0,323 | 0,169 | 0,171 | 0,150 | 0,187 |
| Medio | 0,311 | 0,170 | 0,186 | 0,166 | 0,166 |
| Alto | 0,324 | 0,173 | 0,182 | 0,152 | 0,169 |

Esta es la referencia contra la que se medirá el error de atribución (MAE) de cada modelo en H2.

> Los scripts de demostración imprimen el MAE de los modelos en simulaciones pequeñas. Esas cifras sirven para verificar el código y **no son resultados de la tesis**.

---

## Configuración experimental

| Componente | Configuración |
|---|---|
| Optimizador | Adam, tasa de aprendizaje 0,001 |
| Entrenamiento | Lotes de 256; hasta 50 épocas; parada temprana con paciencia 5 |
| Búsqueda de hiperparámetros | Solo en validación, mismo presupuesto para M2 y M3 |
| Semillas | 5 por condición (110 entrenamientos de redes en total) |
| Replay | 1/2, 1/4, 1/8 y 1/16 del presupuesto original |
| Privacidad | Ventana diaria o semanal · retraso 24 o 72 h · ε ∈ {0,5; 1; 4} |
| Bootstrap | B = 1000 remuestreos a nivel de usuario |
| Software | Python 3.10+, PyTorch 2.x, scikit-learn, SciPy, pandas |

Requisito mínimo: CPU con Python 3.10+ para el simulador, M0, M1 y M3 de referencia. M2 y M3 secuencial con el diseño completo se entrenarán en GPU en la nube (presupuesto en el Capítulo IV de la tesis).

---

## Instalación

```bash
git clone https://github.com/<usuario>/atribucion-mta-causal.git
cd atribucion-mta-causal

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # núcleo + pytest
pip install -e ".[neural]"       # opcional: PyTorch para M2 y M3 secuencial

pytest -q                        # 20 pruebas de reproducibilidad, fuga, métricas y privacidad
```

---

## Uso

### 1. Verificación del simulador (CE1)

```bash
python scripts/verify_simulator.py --n-users 100000 --seeds 1 2 3 4 5
```

Salida: `results/ce1_verificacion.csv`, con la tasa de conversión, los contactos por usuario, la atribución verdadera y la huella de cada ejecución.

### 2. Experimento de H2 en el simulador

```bash
# Prueba rápida: M0, M1 y M3 de referencia
python scripts/run_h2.py --n-users 20000 --seeds 1 --levels bajo alto

# Con M2 y M3 secuencial (requiere PyTorch)
python scripts/run_h2.py --n-users 20000 --seeds 1 --levels alto --neural

# Diseño completo: 100 000 usuarios por nivel, 5 semillas
python scripts/run_h2.py --config configs/h2_simulador.yaml
```

Salida: `results/h2.csv`, una fila por modelo, nivel y semilla, con el commit y la huella de los datos (ficha de registro, Anexo A de la tesis).

### 3. Uso como biblioteca

```python
from mta_causal.simulator import SimConfig, simulate, CHANNELS
from mta_causal.journeys import build_journeys
from mta_causal.models import markov_attribution
from mta_causal.evaluation import attribution_mae

sim = simulate(SimConfig(n_users=20000, confounding="alto", seed=1))
j = build_journeys(sim.contacts)
est = markov_attribution(j, sim.users, CHANNELS)
print(attribution_mae(est, sim.true_attribution))
```

---

## Estructura del repositorio

```
.
├── src/mta_causal/
│   ├── simulator.py           # Escenario bancario de 5 canales con verdad contrafactual
│   ├── journeys.py            # Recorridos, partición sin fuga, submuestreo y corrección
│   ├── models/
│   │   ├── rules.py           # M0: reglas heurísticas
│   │   ├── markov_shapley.py  # M1: efecto de remoción y Shapley
│   │   ├── sequence.py        # M2: LSTM con atención · M3: causal secuencial
│   │   └── causal.py          # M3 de referencia: modelo de resultado con ajuste por propensión
│   ├── privacy.py             # Reportes agregados, retraso y ruido de Laplace
│   └── evaluation.py          # MAE, Spearman, AUC, log-loss, replay, bootstrap, DeLong, Holm
├── configs/                   # Configuración de H2, H3, H4 y H5
├── scripts/
│   ├── verify_simulator.py    # Verificación del simulador (CE1)
│   └── run_h2.py              # Experimento de H2
├── tests/                     # Pruebas automáticas (pytest)
├── results/                   # Resultados versionados (ce1_verificacion.csv)
├── figures/                   # Framework, diseño experimental y grafo causal
├── data/README.md             # Descarga de los conjuntos públicos
├── ATTRIBUTION.md             # Fuentes de datos y referencias
├── CITATION.cff
├── LICENSE                    # MIT (código)
└── README.md
```

---

## Ética y gobierno de datos

- Análisis secundario de conjuntos públicos anonimizados y datos simulados; no se reclutaron participantes ni se usaron datos personales de clientes de ninguna organización.
- El diseño respeta los principios de la Ley N.° 29733, Ley de Protección de Datos Personales, y su reglamento (D. S. N.° 016-2024-JUS).
- La capa de privacidad está pensada para que una organización pueda aplicar el framework con datos agregados, sin acceder al recorrido individual de sus clientes.
- El reporte sigue la lista de verificación REFORMS para ciencia basada en aprendizaje automático (Kapoor et al., 2024).

---

## Licencia

- **Código:** MIT (ver [LICENSE](LICENSE)).
- **Datos:** los conjuntos públicos se rigen por las condiciones de uso de cada fuente y no se redistribuyen aquí (ver [ATTRIBUTION.md](ATTRIBUTION.md)). Los datos simulados pueden regenerarse con el código y las semillas publicados.

---

## Cita

Si usas este framework o el simulador, cita:

```bibtex
@mastersthesis{verastegui2026mtacausal,
  title  = {Atribuci{\'o}n multi-touch causal con aprendizaje profundo para optimizar
            la inversi{\'o}n en marketing multicanal bajo restricciones de privacidad},
  author = {Ver{\'a}stegui Roca, Pedro Paul},
  school = {Universidad Nacional Mayor de San Marcos},
  type   = {Proyecto de tesis de Maestr{\'i}a en Inteligencia Artificial},
  year   = {2026},
  note   = {Asesor: Luis Antonio Bravo Roldan}
}
```

**Contacto:** Pedro Paul Verástegui Roca — pedro.veroca@gmail.com
