# Model Cards — Tinka Analytics: Decoding Randomness

Este documento resume las especificaciones, validación anti-leakage, métricas reales (corte **29/11/2026**, `Sorteo 1355`) y límites científicos de los modelos implementados bajo la filosofía de **"Honestidad Brutal"**.

---

## 1. Modelo de Auditoría Estadística, 12 Pruebas y Teoría de la Información
- **Módulo:** `src/models/statistical_audit.py` (`run_full_scope_audit` + `run_12_statistical_tests_suite`)
- **Objetivo:** Verificar si el bolillero de La Tinka satisface los axiomas de uniformidad, homocedasticidad e independencia temporal a través de los 5 regímenes históricos ($K \in \{36, 45, 48, 50, 53\}$).
- **Método:** Exposición exacta $E_i = \sum_{t: i \le K_t} \frac{6}{K_t}$, Distribución Hipergeométrica sin reemplazo, Factor de Corrección por Población Finita $\frac{K-6}{K-1}$, $\chi^2$ exacto por régimen + Combinación de Fisher ($N \ge 30$), Wald-Wolfowitz, ACF + Ljung-Box (lag 10), Entropía de Shannon y matriz completa de **12 pruebas estadísticas**.
- **Resultados Clave:**
  - **Régimen Vigente `6/53` (`76` sorteos):** $\chi^2 = 32.86$ (`p = 0.9825`), Ljung-Box `p = 0.9620`, Entropía **`99.10%`**, correlación rezago → siguiente `r = +0.0178` (`p = 0.2858`).
  - **Histórico Completo `ALL` (`1,355` sorteos):** Fisher combinado `4` regímenes `p = 0.1337`, Ljung-Box `p = 0.2165`, Entropía **`99.71%`**, correlación rezago → siguiente en `62,414` pares: **`r = +0.00064`** (`p = 0.8723`).
  - **Batería de las 12 Pruebas Estadísticas (`10` aplican, `2` NO aplican):**
    - *No aplican:* `t pareada` y `Wilcoxon de rangos con signo` (los sorteos son eventos independientes sin unidad experimental emparejada).
    - *Miércoles (`n=663`) vs Domingo (`n=659`) sobre `suma_z`:* `t de Student` `t = -0.8532` (`p = 0.39370`) | `U de Mann–Whitney` `U = 212,004.0` (`p = 0.35241`).
    - *4 Regímenes (`6/45`, `6/48`, `6/50`, `6/53`):* `ANOVA` `F = 2.4884` (`p = 0.05893`) | `Kruskal–Wallis` `H = 8.4262` (`p = 0.03798`) | `Levene` `W = 0.7464` (`p = 0.52448`, homocedasticidad confirmada).
    - *Categorías y Correlaciones:* `χ² independencia` (`Paridad 3P-3I × Consecutivos ≥ 1`) `p = 0.00668` (restricción combinatoria estructural); `Fisher 2×2` en `6/53` `p = 0.36359`; `Shapiro–Wilk` `6/53` `p = 0.99978` y `ALL suma_z` `p = 0.10807`; `Pearson`/`Spearman` `amplitud_rango vs std_bolillas` (`r = +0.93236`, `ρ = +0.92801`) frente a correlación temporal nula (`r = +0.00064`).
- **Conclusión:** El sistema opera como un generador físico aleatorio justo y sin memoria.

---

## 2. Track 1 — Modelos No Supervisados (`PCA + K-Means`, `DBSCAN`, `Isolation Forest`, `Lift`)
- **Módulo:** `src/models/ml_laboratory.py::run_unsupervised_lab`
- **Variables:** 5 métricas geométricas estandarizadas por sorteo (`suma_z`, `std_bolillas`, `amplitud_rango`, `cant_pares`, `consecutivos_adyacentes`) sobre los `1,355` sorteos.
- **Resultados:**
  - **PCA (2D):** `60.49%` de varianza explicada (`PC1 = 40.34%`, `PC2 = 20.14%`).
  - **K-Means (`k=3`):** `Silhouette = 0.23663`, `Davies-Bouldin = 1.55280`, `Calinski-Harabasz = 394.200` → nube continua sin clústeres explotables.
  - **DBSCAN (`eps=1.1, min_samples=10`):** `3` clústeres de densidad; `1,158` puntos núcleo (`85.46%`), `142` frontera (`10.48%`) y **`55` puntos de ruido (`4.06%`)**, coincidiendo en aislar el extremo `Sorteo #602`. Sobre puntos no-ruido: `Silhouette = 0.13981`, `Davies-Bouldin = 2.42879`, `Calinski-Harabasz = 161.464`.
  - **Isolation Forest (`contamination=0.05`):** Detectó `68` sorteos estructuralmente extremos (`5.02%`), liderados por `Sorteo #602` (`2019-05-19`, suma `61`, `3` consecutivos).
- **Uso Recomendado:** Auditoría estructural de rareza en tickets y enseñanza de clustering por partición vs densidad, detección de anomalías y Market Basket Analysis.

---

## 3. Track 2 — Clasificadores Supervisados Tabulares Walk-Forward (`LR`, `RF`, `XGBoost`)
- **Módulos:** `src/features/ml_features.py` + `src/models/ml_laboratory.py::run_supervised_walkforward`
- **Protocolo Anti-Leakage:**
  - Panel causal de `62,470` filas (`Sorteos 17..1355`) con `13` variables estrictamente desplazadas (`<= t - 1`).
  - Test automatizado de invarianza causal (`pytest`): mutar el último sorteo (`Sorteo 1355`) produce **`0.0`** cambio en todas las features.
  - `5` folds temporales expansivos (`max(Sorteo_train) < min(Sorteo_test)`), con Fold 5 evaluado estrictamente fuera de muestra en los `76` sorteos vigentes `6/53`. `StandardScaler` y `scale_pos_weight` ajustados únicamente en train, con recalibración bayesiana exacta de odds.
- **Benchmark Promedio 5 Folds Walk-Forward:**

| Modelo | Log-Loss ↓ | Brier Score ↓ | ROC-AUC | PR-AUC | Top-6 Hits |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Modelo Nulo (Azar Teórico 6/K)** | **`0.37485`** | **`0.10868`** | `0.50188` | `0.12458` | `0.7450` |
| Regresión Logística (L2) | `0.37507` | `0.10873` | `0.49860` | `0.12430` | `0.7339` |
| Random Forest (`max_depth=4`) | `0.37525` | `0.10879` | `0.50734` | `0.12691` | `0.7634` |
| XGBoost Classifier (`depth=3`) | `0.37517` | `0.10877` | `0.50919` | `0.12826` | `0.7862` |

- **Límite Crítico:** Ningún clasificador vence al Modelo Nulo en reglas de puntuación propia (`Log-Loss` / `Brier`). Las probabilidades calibradas para el sorteo hipotético `#1356` oscilan apenas en `[9.58%, 14.07%]` (vs `11.32%` teórico). **Prohibido usar como "predictor de apuestas".**

---

## 4. Track 3 — Red Neuronal Secuencial Real (`MLP 10×53 → 128 → 64 → 53`)
- **Módulo:** `src/models/ml_laboratory.py::run_neural_sequence_lab`
- **Entrenamiento:** `35` épocas reales mediante `partial_fit` sobre `1,253` secuencias históricas (`Sorteo <= 1279`) evaluadas fuera de muestra en los `76` sorteos `6/53`.
- **Resultados:** Piso teórico irreducible BCE = **`0.35317`**. De época `1` a época `35`, `Train Loss` colapsa de `0.39670` a **`0.01620`** mientras `Validation Loss` empeora de `0.37819` a **`1.43481`** (`Val ROC-AUC = 0.52005`, `Val Brier = 0.17645`).
- **Valor Pedagógico:** Demuestra empíricamente el *overfitting* puro de arquitecturas profundas sobre ruido i.i.d.

---

## 5. Track 4 — Inferencia Bayesiana Conjugada Beta-Binomial & Gestión de Riesgo
- **Módulos:** `src/models/ml_laboratory.py::run_bayesian_conjugate_audit` + `src/simulation/monte_carlo_risk.py`
- **Bayes (`6/53`, $\kappa = 50$):** `100%` de intervalos creíbles al 95% cubren `11.32%`; Factor de Bayes mediano Savage-Dickey **`BF_01 = 1.5482`** (`3.3512` en `ALL`), respaldando la hipótesis nula de equidad.
- **Combinatoria y Riesgo (`6/53`, Pozo `S/ 4M`, Boleto `S/ 5`):** Probabilidad Pozo = **`1 en 22,957,480`**, EV bruto = **`S/ 0.56`**, **ROI = `-88.86%`** (invariante en jugadas múltiples de 6 a 15 números), **Criterio de Kelly óptimo = `0.0%`**, y empate estadístico en A/B Testing (`p > 0.39` en todas las estrategias).

---

## 6. Track 5 — Familias Extendidas y Curvas de Hiperparámetros (Sesgo–Varianza OOT `6/53`)
- **Módulo:** `src/models/ml_laboratory.py::run_hyperparameter_and_extended_families_lab`
- **Benchmark Familias Extendidas OOT `6/53` (piso teórico irreducible BCE = `0.35317`):**
  - **Modelo Nulo (`6/53`):** `Log-Loss = 0.35317` (ganador absoluto), `ROC-AUC = 0.50000`.
  - `SVM RBF Calibrado`: `0.35335` (`AUC = 0.47919`) | `HistGradientBoosting`: `0.35354` (`AUC = 0.51289`) | `Extra Trees`: `0.35374` (`AUC = 0.51167`) | `Decision Tree`: `0.35443` (`AUC = 0.49696`) | `AdaBoost`: `0.35577` (`AUC = 0.50201`) | `KNN (k=50)`: `0.36992` (`AUC = 0.49494`).
- **4 Curvas Reales de Sensibilidad de Hiperparámetros:**
  - `KNN n_neighbors (5 → 250)`: `k=5` sobreajusta severamente (`Train 0.27147` vs **`Val 1.19351`**) y solo converge al suavizar hacia `k=250` (`Train 0.38355`, `Val 0.35465`).
  - `Random Forest max_depth (1 → 12)`: `Train` baja de `0.38557` a `0.36880` mientras `Val` oscila en `0.35429 → 0.35387` (memorización sin señal).
  - `XGBoost n_estimators (10 → 200)`: `Train 0.38538 → 0.38268` | `Val 0.35409 → 0.35271`.
  - `Logistic Regression C (0.001 → 50.0)`: `Train 0.38559` constante | `Val 0.35308 → 0.35305` (insensibilidad lineal completa).
