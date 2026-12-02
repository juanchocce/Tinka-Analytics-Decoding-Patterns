# 🎱 Tinka Analytics: Decoding Randomness

> **Plataforma Analítica Dual-Theme (Modo Claro Fintech + Modo Oscuro Pizarra), Academia Interactiva de Data Science & Machine Learning y Microservicio FastAPI aplicados a 32 años de datos reales de La Tinka (1994 – Noviembre 2026).**

[![Python](https://img.shields.io/badge/Python-3.12+-008F39.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dual%20Theme%20App-F5B800.svg)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-0F2C59.svg)](https://fastapi.tiangolo.com/)
[![ML](https://img.shields.io/badge/ML-XGBoost%20%7C%20DBSCAN%20%7C%20MLP%20%7C%20Bayes-475569.svg)]()
[![Tests](https://img.shields.io/badge/Tests-Pytest%20%2B%20AppTest%20Dual-009B3A.svg)]()

---

## 🎯 Propósito y Filosofía: "Honestidad Brutal"

**Tinka Analytics: Decoding Randomness** no promete "números mágicos". Es un proyecto integral de portafolio diseñado como un **manual práctico interactivo de Data Science, Estadística Inferencial, Machine Learning, Deep Learning y Gestión de Riesgo**, construido sobre **`1,355` sorteos únicos reales** (`1994-10-16` al **`2026-11-29`**, `Sorteo #1` al `#1355`).

Su objetivo dual es demostrar:
1. **Rigor científico y escepticismo sano:** Cómo auditar la aleatoriedad con **12 pruebas estadísticas**, prevenir el *data leakage*, comparar **K-Means vs DBSCAN**, inspeccionar el compromiso **Sesgo–Varianza** mediante curvas reales de hiperparámetros, exponer *overfitting* real en redes neuronales y cuantificar la esperanza matemática negativa de los juegos de azar.
2. **Transferibilidad al mundo corporativo:** Incluye una **Academia DS** integrada (4 niveles de madurez analítica, 12 conceptos clave, 12 ecuaciones en LaTeX, 12 hiperparámetros, 15 métricas, 9 árboles y 9 técnicas de reducción de dimensionalidad) más **19 lecciones prácticas dinámicas** que explican *qué es cada técnica*, *por qué se eligió ese método*, *cómo leer el gráfico* y cómo aplicarla a problemas reales de negocio (riesgo crediticio, churn, inventario, fraude y asignación de capital).

---

## 🎨 Identidad Visual Oficial de La Tinka (Modo Dual)

La interfaz en Streamlit cuenta con un **único interruptor compacto en la barra lateral** que alterna instantáneamente entre:
- **Modo Claro Fintech (por defecto):** Fondo `#F3F5F8`, tarjetas `#FFFFFF`, Verde Tinka `#008F39`, Oro `#F5B800` y Rojo Carmesí `#D90429`.
- **Modo Oscuro Pizarra:** Fondo `#0F1419`, tarjetas `#19212A`, Verde Esmeralda `#009B3A`, Oro Neón `#FFDE00` y Rojo Carmesí `#E30613`.
- **Estándar UI/UX:** Cero `st.dataframe` crudos (100% tablas HTML centradas + leyenda + descarga `.csv` en `utf-8-sig`), encabezados dedicados fuera del canvas Plotly y caché versionado (`ASSET_CACHE_VERSION = "v2.2.0-executive-story"`).

---

## 🔍 Hallazgos Clave del Corte a Noviembre 2026 (`Régimen 6/53`)

- **5 Regímenes Históricos Auditados:** El pipeline ETL deduplica determinísticamente `2,637 → 1,355` sorteos y modela la evolución real del bolillero desde `6/36` (1994–1995), `6/45` (2013–2022), `6/48` (2022–2024) y `6/50` (2024–Mar 2026) hasta el **régimen vigente `6/53`** (Mar–Nov 2026, `76` sorteos, **`22,957,480`** combinaciones posibles).
- **Auditoría de Aleatoriedad y Batería de las 12 Pruebas Estadísticas:**
  - **Aplicabilidad explícita:** `10` pruebas aplican sobre los sorteos independientes y `2` (`t` pareada y `Wilcoxon`) se documentan como **NO aplicables** por ausencia de muestras emparejadas.
  - **Uniformidad y Entropía:** $\chi^2$ en `6/53` `p = 0.9825`; Combinación de Fisher en el histórico completo (`4` eras $N \ge 30$): `p = 0.1337`; Entropía de Shannon **`99.10%`** (`6/53`) y **`99.71%`** (`ALL`).
  - **Miércoles (`n=663`) vs Domingo (`n=659`):** `t de Student` `p = 0.39370`, `U de Mann–Whitney` `p = 0.35241` → sin sesgo por día de sorteo.
  - **4 Regímenes Principales (`6/45`..`6/53`):** `ANOVA` `p = 0.05893`, `Kruskal–Wallis` `p = 0.03798`, `Levene` `p = 0.52448` (homocedasticidad confirmada).
  - **Refutación empírica de la Falacia del Jugador:** Sobre `62,414` pares causales pre-sorteo → resultado siguiente, la correlación entre rezago y salida inmediata es **`r = +0.00064` (`p = 0.8723`)**, en contraste con la correlación geométrica `amplitud_rango vs std_bolillas` (`r = +0.93236`).
- **Clustering, Familias Extendidas y Curvas de Hiperparámetros (0% Data Leakage):**
  - **K-Means (`k=3`) vs DBSCAN (`eps=1.1, min_samples=10`):** K-Means obtiene `Silhouette = 0.23663`, `Davies-Bouldin = 1.55280` y `Calinski-Harabasz = 394.200` (nube continua). DBSCAN detecta `85.46%` puntos núcleo (`1,158`), `10.48%` frontera (`142`) y `4.06%` ruido (`55`, incluyendo el extremo `Sorteo #602`).
  - **Supervisado Walk-Forward (`5` folds, `62,470` filas causales) + Familias Extendidas OOT `6/53`:** Ningún algoritmo (`LogReg`, `RF`, `XGBoost`, `Decision Tree`, `Extra Trees`, `HistGradientBoosting`, `AdaBoost`, `SVM RBF`, `KNN`) supera al **Modelo Nulo Teórico `6/K`** en `Log-Loss` (`0.37485` Walk-Forward / `0.35317` piso BCE `6/53`).
  - **4 Curvas de Sesgo–Varianza:** En `KNN`, `k=5` exhibe sobreajuste severo (`Train 0.27147` vs `Val 1.19351`) y converge recién en `k=250` (`0.35465`); en `RF (max_depth 1→12)`, `Train` cae mientras `Val` nunca vence el piso teórico `0.35317`.
  - **Red Neuronal Secuencial Real (`MLP 530→128→64→53`, 35 épocas):** `Train Loss` colapsa a `0.0162` mientras `Validation Loss` OOT se dispara a **`1.4348`** (>4× peor que el piso `0.3532`).
  - **Bayes Conjugado Beta-Binomial (`6/53`):** `100%` de intervalos creíbles al 95% cubren `6/53` (`11.32%`), con Factor de Bayes mediano `BF_01 = 1.55`.
- **Combinatoria Exacta, Monte Carlo y Criterio de Kelly (`6/53`, Pozo `S/ 4M`, Boleto `S/ 5`):**
  - **Valor Esperado Bruto:** `S/ 0.56` | **Ganancia Neta:** `-S/ 4.44` | **ROI Esperado:** **`-88.86%`** (invariante en jugadas múltiples de `6` a `15` números).
  - **Criterio de Kelly Multi-Premio:** **`f* = 0.0%`** (*No apostar*); apostar `5%` de la banca durante `500` sorteos produce **`100%` de ruina**.
  - **A/B Testing (`500` sorteos × `200` réplicas):** Empate estadístico total entre *Aleatorio Puro*, *Calientes*, *Rezagadas* y *ML/Bayes* (`p > 0.39`).

---

## 📚 Mapa Pedagógico de la Plataforma (9 Módulos · Pirámide Invertida · 19 Lecciones)

1. **🏠 1. Portada Ejecutiva: Veredicto en 60 Segundos *(Vista Inicial)*:** KPIs ejecutivos por régimen, bolillas CSS del último sorteo (`#1355`, `29/11/2026`), **4 tarjetas ejecutivas de hallazgos** (con explicación cotidiana entre paréntesis de cada término técnico), timeline de los 5 regímenes (`6/36 → 6/53`) y hoja de ruta.
2. **🎓 2. Academia DS: Glosario, Ecuaciones y Métricas:** 5 subcapítulos interactivos (4 niveles de madurez, 12 conceptos, Missing Data/Muestreo/Escalamiento, 12 ecuaciones en LaTeX, 12 hiperparámetros + 15 métricas, 9 árboles y 9 reducción de dimensionalidad).
3. **📊 3. Exploración Histórica (BI y Descriptiva):** Frecuencias ajustadas por exposición exacta, Teorema del Límite Central con FPC, Hipergeométrica sin reemplazo y combinatoria de consecutivos/Boliyapa.
4. **🔬 4. Auditoría de Aleatoriedad y 12 Pruebas Estadísticas:** Matriz de aplicabilidad de las **12 pruebas estadísticas**, boxplots Miércoles vs Domingo y 4 regímenes, $\chi^2$ + Fisher, Wald-Wolfowitz, ACF + Ljung-Box, Entropía de Shannon y prueba anti-Falacia del Jugador.
5. **🤖 5. Laboratorio ML: Clustering (DBSCAN) y Supervisado:** Selector **K-Means vs DBSCAN** sobre PCA 2D con 3 métricas de clustering, Isolation Forest, Lift, benchmark *Walk-Forward* de 5 folds + familias extendidas y explorador interactivo de **4 curvas de hiperparámetros**.
6. **🧠 6. Deep Learning Real e Inferencia Bayesiana:** Curva de *overfitting* de 35 épocas reales y simulador interactivo Beta-Binomial con deslizador de fuerza de prior ($\kappa$).
7. **🎲 7. Simulador Monte Carlo, Kelly y Auditor de Boleto:** Auditor personal de jugadas `6/53` conectado a `Isolation Forest` y al historial de `1,355` sorteos, cascada de jugadas múltiples, Monte Carlo hasta `100,000` sorteos y A/B Testing.
8. **🏆 8. Síntesis Integral: Conclusiones de Todo el Estudio:** Tabla maestra de las **8 capas de evidencia** (de lo descriptivo al Deep Learning), **5 tarjetas Mito vs. Realidad** respaldadas con datos y gráfico comparativo dual (`ROC-AUC` y `Aciertos Top-6` frente al azar teórico `6/53`).
9. **📘 9. Arquitectura, Model Cards y API REST:** Contratos `.parquet`, presupuesto cloud (**`199.25 KB` = `0.19 MB`** << `100 MB`) y documentación de los 4 endpoints FastAPI.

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

# 6. Ejecutar toda la suite automatizada (Pytest + Streamlit AppTest Dual-Theme)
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
