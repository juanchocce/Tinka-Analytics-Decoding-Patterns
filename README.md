# 🎱 Tinka Analytics: Decoding Randomness

> **Plataforma Analítica, Manual Práctico Interactivo de Data Science & Machine Learning y Microservicio FastAPI aplicados a 32 años de datos reales de La Tinka (1994 – Noviembre 2026).**

[![Python](https://img.shields.io/badge/Python-3.12+-0F2C59.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Executive%20App-E5A93C.svg)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-1E40AF.svg)](https://fastapi.tiangolo.com/)
[![ML](https://img.shields.io/badge/ML-XGBoost%20%7C%20MLP%20%7C%20Bayes-475569.svg)]()
[![Tests](https://img.shields.io/badge/Tests-Pytest%20%2B%20AppTest-10B981.svg)]()

---

## 🎯 Propósito y Filosofía: "Honestidad Brutal"

**Tinka Analytics: Decoding Randomness** no promete "números mágicos". Es un proyecto integral de portafolio diseñado como un **manual práctico interactivo de Data Science, Estadística Inferencial, Machine Learning, Deep Learning y Gestión de Riesgo**, construido sobre **`1,355` sorteos únicos reales** (`1994-10-16` al **`2026-11-29`**, `Sorteo #1` al `#1355`).

Su objetivo dual es demostrar:
1. **Rigor científico y escepticismo sano:** Cómo auditar la aleatoriedad, prevenir el *data leakage*, detectar *overfitting* real en redes neuronales y cuantificar la esperanza matemática negativa de los juegos de azar.
2. **Transferibilidad al mundo corporativo:** Cada una de las **17 lecciones prácticas** integradas en la aplicación explica *qué es la técnica*, *por qué se eligió ese método*, *cómo leer la gráfica* y cómo aplicar ese mismo pipeline a problemas con señal real (riesgo crediticio, churn, inventario, detección de fraude y asignación de capital).

---

## 🔍 Hallazgos Clave del Corte a Noviembre 2026 (`Régimen 6/53`)

- **5 Regímenes Históricos Auditados:** El pipeline ETL deduplica determinísticamente `2,637 → 1,355` sorteos y modela la evolución real del bolillero desde `6/36` (1994–1995), `6/45` (2013–2022), `6/48` (2022–2024) y `6/50` (2024–Mar 2026) hasta el **régimen vigente `6/53`** (Mar–Nov 2026, `76` sorteos, **`22,957,480`** combinaciones posibles).
- **Auditoría de Aleatoriedad Aprobada:**
  - Uniformidad $\chi^2$ en `6/53`: `p = 0.9825`; Combinación de Fisher en el histórico completo (`4` eras $N \ge 30$): `p = 0.1337`.
  - Independencia temporal (Ljung-Box lag 10): `p = 0.9620` (`6/53`) y `p = 0.2165` (`ALL`).
  - Entropía de Shannon: **`99.10%`** (`6/53`) y **`99.71%`** (`ALL`) del máximo teórico $\log_2(K)$.
  - **Refutación empírica de la Falacia del Jugador:** Sobre `62,414` pares causales pre-sorteo → resultado siguiente, la correlación entre rezago y salida inmediata es **`r = +0.00064` (`p = 0.8723`)**.
- **Límites Reales del ML y Deep Learning (0% Data Leakage):**
  - En `5` folds temporales *Walk-Forward* (`62,470` filas causales), **ningún algoritmo** (`LogReg`, `Random Forest`, `XGBoost`) supera al **Modelo Nulo Teórico `6/K`** en `Log-Loss` (`0.37485`) ni `Brier Score` (`0.10868`).
  - Una **Red Neuronal Secuencial real (`MLP 530→128→64→53`, 35 épocas)** colapsa su `Train Loss` a `0.0162` mientras su `Validation Loss` fuera de muestra se dispara a **`1.4348`** (>4× peor que el piso teórico `0.3532`).
  - **Bayes Conjugado Beta-Binomial (`6/53`):** `100%` de intervalos creíbles al 95% cubren `6/53` (`11.32%`), con Factor de Bayes mediano `BF_01 = 1.55` a favor de la equidad.
- **Combinatoria Exacta, Monte Carlo y Criterio de Kelly (`6/53`, Pozo `S/ 4M`, Boleto `S/ 5`):**
  - **Valor Esperado Bruto:** `S/ 0.56` | **Ganancia Neta:** `-S/ 4.44` | **ROI Esperado:** **`-88.86%`** (idéntico en jugadas múltiples de `6` a `15` números).
  - **Criterio de Kelly Multi-Premio:** **`f* = 0.0%`** (*No apostar*); apostar `5%` de la banca durante `500` sorteos produce **`100%` de ruina**.
  - **A/B Testing (`500` sorteos × `200` réplicas):** Empate estadístico total entre *Aleatorio Puro*, *Calientes*, *Rezagadas* y *ML/Bayes* (`p > 0.39`).

---

## 📚 Mapa Pedagógico de la Plataforma (7 Módulos · 17 Lecciones)

1. **🏠 Portada y Ruta de Aprendizaje:** KPIs ejecutivos por régimen, bolillas CSS del último sorteo (`#1355`, `29/11/2026`) y línea de tiempo de los 5 regímenes.
2. **📊 Exploración Histórica (BI y Descriptiva):** Frecuencias ajustadas por exposición exacta, Teorema del Límite Central con FPC, Hipergeométrica sin reemplazo y combinatoria de consecutivos/Boliyapa.
3. **🔬 Auditoría de Aleatoriedad (Inferencia):** $\chi^2$ + Combinación de Fisher, Wald-Wolfowitz, ACF + Ljung-Box, Entropía de Shannon y prueba anti-Falacia del Jugador.
4. **🤖 Laboratorio ML (No Supervisado y Supervisado):** Co-ocurrencia (Lift), PCA + K-Means (`Silhouette = 0.237`), Isolation Forest y benchmark *Walk-Forward* de 5 folds (`Nulo` vs `LR` vs `RF` vs `XGBoost`).
5. **🧠 Deep Learning Real e Inferencia Bayesiana:** Curva de *overfitting* de 35 épocas reales y simulador interactivo Beta-Binomial con deslizador de fuerza de prior ($\kappa$).
6. **🎲 Simulador Monte Carlo, Kelly, A/B y Auditor de Boleto:** Auditor personal de jugadas `6/53` conectado a `Isolation Forest` y al historial de `1,355` sorteos, cascada de jugadas múltiples, Monte Carlo hasta `100,000` sorteos y A/B Testing.
7. **📘 Arquitectura, Model Cards y API REST:** Contratos `.parquet`, presupuesto cloud (`< 0.20 MB`) y documentación de los 4 endpoints FastAPI.

---

## ⚙️ Instalación y Ejecución Local

```bash
# 1. Clonar el repositorio
git clone https://github.com/juanchocce/tinka-analyst.git
cd tinka-analyst

# 2. Crear y activar entorno virtual
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar la aplicación ejecutiva Streamlit
streamlit run app/streamlit_app.py

# 5. (Opcional) Levantar la API REST FastAPI (OpenAPI en /docs)
uvicorn api.main:app --reload

# 6. Ejecutar toda la suite automatizada (Pytest + Streamlit AppTest)
python -m pytest -v
```

---

## 📘 Documentación Técnica Adicional

- [Arquitectura del Sistema y Contrato Parquet](docs/ARCHITECTURE.md)
- [Model Cards, Validación Anti-Leakage y Límites Científicos](docs/MODEL_CARDS.md)

---

## 🙋‍♂️ Autor

**Juan Miguel Chocce Puma** — *Systems Engineer & Data Scientist*  
- [GitHub](https://github.com/juanchocce) | [Portafolio Web](https://juanchocce.github.io/)

> *"La Ciencia de Datos seria no promete predecir el caos: ilumina la incertidumbre con evidencia matemática para tomar decisiones racionales de negocio."*
