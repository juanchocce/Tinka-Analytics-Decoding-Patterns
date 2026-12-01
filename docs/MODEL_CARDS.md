# Model Cards — Tinka Analytics: Decoding Randomness

Este documento resume las especificaciones, validación anti-leakage, métricas reales (corte **29/11/2026**, `Sorteo 1355`) y límites científicos de los modelos implementados bajo la filosofía de **"Honestidad Brutal"**.

---

## 1. Modelo de Auditoría Estadística y Teoría de la Información
- **Módulo:** `src/models/statistical_audit.py`
- **Objetivo:** Verificar si el bolillero de La Tinka satisface los axiomas de uniformidad e independencia temporal a través de los 5 regímenes históricos ($K \in \{36, 45, 48, 50, 53\}$).
- **Método:** Exposición exacta $E_i = \sum_{t: i \le K_t} \frac{6}{K_t}$, Distribución Hipergeométrica sin reemplazo, Factor de Corrección por Población Finita $\frac{K-6}{K-1}$, $\chi^2$ exacto por régimen + Combinación de Fisher ($N \ge 30$), Wald-Wolfowitz, ACF + Ljung-Box (lag 10) y Entropía de Shannon.
- **Resultados Clave:**
  - **Régimen Vigente `6/53` (`76` sorteos):** $\chi^2 = 32.86$ (`p = 0.9825`), Ljung-Box `p = 0.9620`, Entropía **`99.10%`**, correlación rezago → siguiente `r = +0.0178` (`p = 0.2858`).
  - **Histórico Completo `ALL` (`1,355` sorteos):** Fisher combinado `4` regímenes `p = 0.1337`, Ljung-Box `p = 0.2165`, Entropía **`99.71%`**, correlación rezago → siguiente en `62,414` pares: **`r = +0.00064`** (`p = 0.8723`).
- **Conclusión:** El sistema opera como un generador físico aleatorio justo y sin memoria.

---

## 2. Track 1 — Modelos No Supervisados (`PCA + K-Means`, `Isolation Forest`, `Lift`)
- **Módulo:** `src/models/ml_laboratory.py::run_unsupervised_lab`
- **Variables:** 5 métricas geométricas estandarizadas por sorteo (`suma_z`, `std_bolillas`, `amplitud_rango`, `cant_pares`, `consecutivos_adyacentes`) sobre los `1,355` sorteos.
- **Resultados:**
  - **PCA (2D):** `60.49%` de varianza explicada (`PC1 = 40.34%`, `PC2 = 20.14%`).
  - **K-Means (`k=3`):** `Silhouette Score = 0.2366` → nube continua sin clústeres explotables.
  - **Isolation Forest (`contamination=0.05`):** Detectó `68` sorteos estructuralmente extremos (`5.02%`), liderados por `Sorteo #602` (`2019-05-19`, suma `61`, `3` consecutivos).
- **Uso Recomendado:** Auditoría estructural de rareza en tickets y enseñanza de detección de anomalías / Market Basket Analysis.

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
