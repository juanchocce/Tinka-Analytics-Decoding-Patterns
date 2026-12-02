# Arquitectura del Sistema — Tinka Analytics: Decoding Randomness

## 1. Visión General End-to-End

**Tinka Analytics: Decoding Randomness** sigue una arquitectura modular estrictamente desacoplada entre **ingesta de datos**, **ingeniería causal de variables**, **motores estadísticos / ML / DL / simulación** y **capas de presentación (Streamlit Dual-Theme + FastAPI)**. Ningún módulo dentro de `src/` o `api/` importa `streamlit`.

```mermaid
flowchart LR
    RAW["base_informativa/<br/>(Solo Lectura: CSV + XLSX + Guía)"] --> ETL["src/ingestion/<br/>build_tinka_dataset.py"]
    ETL --> PQ1["data/processed/<br/>fact_sorteos_tinka.parquet<br/>(1,355 filas · 72.88 KB)"]
    ETL --> PQ2["data/processed/<br/>fact_bolillas_sorteo.parquet<br/>(8,130 filas · 44.40 KB)"]

    PQ1 --> REG["src/features/<br/>regime_selector.py"]
    PQ2 --> REG
    REG --> STATS["src/models/<br/>statistical_audit.py<br/>(Auditoría + 12 Pruebas)"]

    PQ1 --> MLF["src/features/<br/>ml_features.py<br/>(62,470 filas causales)"]
    MLF --> MLL["src/models/<br/>ml_laboratory.py<br/>(K-Means/DBSCAN + 5 Tracks)"]
    MLL --> ART["models/<br/>phase3_ml_artifacts.joblib<br/>(81.98 KB)"]

    PQ1 --> SIM["src/simulation/<br/>monte_carlo_risk.py"]
    ART --> SIM

    PED["src/utils/<br/>pedagogy_registry.py<br/>(Academia DS + 19 Lecciones)"] --> APP["app/streamlit_app.py<br/>(9 Secciones · Tema Dual)"]
    STATS --> APP
    ART --> APP
    SIM --> APP

    PQ1 --> API["api/main.py<br/>(FastAPI + Pydantic v2)"]
    ART --> API
    SIM --> API
```

---

## 2. Estructura de Directorios en Producción

```text
.
├── .streamlit/config.toml            # Base Claro Fintech (#008F39 / #F3F5F8 / #FFFFFF)
├── app/
│   ├── streamlit_app.py              # Aplicación principal (9 módulos, interruptor claro/oscuro)
│   └── ui_theme.py                   # Tokens duales La Tinka, bolillas CSS, tablas HTML y Plotly
├── api/
│   └── main.py                       # Microservicio FastAPI (4 endpoints REST)
├── data/
│   └── processed/
│       ├── fact_sorteos_tinka.parquet
│       └── fact_bolillas_sorteo.parquet
├── models/
│   └── phase3_ml_artifacts.joblib    # Artefactos precomputados 5 Tracks ML/DL/Bayes (81.98 KB)
├── src/
│   ├── ingestion/build_tinka_dataset.py
│   ├── features/regime_selector.py
│   ├── features/ml_features.py
│   ├── models/statistical_audit.py   # Auditoría por régimen + batería de 12 pruebas estadísticas
│   ├── models/ml_laboratory.py       # K-Means, DBSCAN, Walk-Forward, MLP, Bayes y 4 curvas HP
│   ├── simulation/monte_carlo_risk.py
│   └── utils/pedagogy_registry.py    # DATA_SCIENCE_ACADEMY + 19 fichas dinámicas
├── tests/                            # Suite Pytest + AppTest Dual-Theme (Fases 1 a 6B)
├── docs/
│   ├── ARCHITECTURE.md               # Este documento
│   └── MODEL_CARDS.md                # Tarjetas técnicas de modelos y límites
└── requirements.txt
```

---

## 3. Contrato de Datos Maestros (`.parquet` · `pyarrow` / `snappy`)

### 3.1 `data/processed/fact_sorteos_tinka.parquet`
- **Grano:** 1 fila por sorteo único (`1,355` filas, `32` columnas, `72.88 KB`).
- **Llave Primaria:** `Sorteo` (`int64`, consecutivo `1..1355`, `0` duplicados, `0` nulos).
- **Ventana Temporal:** `1994-10-16` hasta `2026-11-29` (`datetime64[ns]`, estrictamente creciente).
- **Segmentación en 5 Regímenes Reales:**
  1. `REGIMEN_1_6_36` (`1994-10-16` a `1995-01-29`, `16` sorteos, $K=36$)
  2. `REGIMEN_2_6_45` (`2013-10-09` a `2022-02-16`, `840` sorteos, $K=45$)
  3. `REGIMEN_3_6_48` (`2022-02-20` a `2024-07-24`, `254` sorteos, $K=48$)
  4. `REGIMEN_4_6_50` (`2024-07-28` a `2026-03-08`, `169` sorteos, $K=50$)
  5. `REGIMEN_5_6_53` (`2026-03-11` a `2026-11-29`, `76` sorteos, $K=53$, régimen vigente)
- **Integridad Garantizada por `assert`:** $1 \le b_1 < b_2 < b_3 < b_4 < b_5 < b_6 \le K_t$, `0` traslapes con `yapa`, consistencia 100% `CSV ↔ XLSX`.

### 3.2 `data/processed/fact_bolillas_sorteo.parquet`
- **Grano:** 1 fila por bolilla principal extraída (`1,355 × 6 = 8,130` filas, `11` columnas, `44.40 KB`).
- **Llave Compuesta:** `(Sorteo, bolilla)` y `(Sorteo, posicion_asc)`. `0` nulos.

---

## 4. Portabilidad Cloud, Sistema Visual Dual y Caché Versionado

- **Resolución de rutas:** 100% relativa mediante `pathlib.Path(__file__).resolve().parents[N]` (cero rutas absolutas del SO).
- **Presupuesto de despliegue (`Streamlit Community Cloud`):** `data/processed/` (`117.27 KB`) + `models/` (`81.98 KB`) = **`199.25 KB` (`0.19 MB`)**, >500× por debajo del techo de `100 MB`.
- **Sistema Visual Dual:** Un único botón en el sidebar (`theme_toggle_btn`) alterna entre Modo Claro Fintech (`light`, por defecto) y Modo Oscuro Pizarra (`dark`), sincronizando CSS semántico y layout Plotly (`apply_tinka_plotly_layout(..., theme_mode=theme_mode)`).
- **Caché versionado:** Toda función `@st.cache_data` y `@st.cache_resource` recibe `ASSET_CACHE_VERSION = "v2.2.0-executive-story"`, garantizando invalidación limpia en cada despliegue.
