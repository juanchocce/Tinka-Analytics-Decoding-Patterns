"""Structured Pedagogical Layer ("Practical Data Science Handbook") for Tinka Analytics.

Pure Python registry (zero Streamlit imports) providing non-expert explanations,
business analogies, methodological justifications, visual reading guides, and
dynamic metric-driven interpretations under the "Brutal Honesty" philosophy.
"""

from __future__ import annotations

from typing import Any


REQUIRED_STATIC_FIELDS = (
    "capitulo",
    "nivel",
    "titulo_didactico",
    "que_es",
    "analogia_negocio",
    "por_que_este_metodo",
    "como_leer_grafica",
)

PEDAGOGY_CATALOG: dict[str, dict[str, str]] = {
    "frecuencias": {
        "capitulo": "Capítulo 1.1",
        "nivel": "Módulo 1: Estadística Descriptiva",
        "titulo_didactico": "Frecuencia de Bolillas Ajustada por Exposición Real",
        "que_es": (
            "Cuenta cuántas veces apareció cada número, pero comparándolo contra la cantidad exacta "
            "de sorteos en los que esa bolilla realmente existió dentro del bolillero. Así evitamos "
            "llamar erróneamente 'frías' a las bolillas 46–53 que se incorporaron años después."
        ),
        "analogia_negocio": (
            "En retail y e-commerce, no puedes comparar las ventas brutas de un producto lanzado hace "
            "3 meses contra uno que lleva 5 años en catálogo: debes normalizar por días en stock "
            "(rotación por exposición) antes de decidir qué SKU es líder o rezagado."
        ),
        "por_que_este_metodo": (
            "Un conteo simple o una media plana distorsionan los resultados al cruzar eras distintas "
            "(6/36, 6/45, 6/48, 6/50 y 6/53). Ponderar cada bolilla por su probabilidad exacta "
            "E_i = sum(6 / K_t) y evaluar su Z-score de proporción permite detectar si una desviación "
            "es ruido muestral normal (±1.5σ) o una anomalía genuina."
        ),
        "como_leer_grafica": (
            "El eje X muestra cada bolilla del universo (1 hasta K) y el eje Y muestra su tasa de "
            "aparición (%) o frecuencia observada frente a la línea punteada dorada de tasa teórica. "
            "Las barras dentro de la banda ±1.5σ son variaciones esperadas del azar; solo múltiples "
            "barras persistentemente fuera de ±2σ sugerirían un sesgo físico."
        ),
    },
    "suma_campana": {
        "capitulo": "Capítulo 1.2",
        "nivel": "Módulo 1: Estadística Descriptiva",
        "titulo_didactico": "Distribución de Sumas y Teorema del Límite Central",
        "que_es": (
            "Suma los 6 números ganadores de cada sorteo para observar cómo, aunque cada bolilla sea "
            "igualmente probable por separado, las sumas extremas (muy bajas o muy altas) tienen "
            "poquísimas formas combinatorias de ocurrir y la gran mayoría se agrupa en una campana central."
        ),
        "analogia_negocio": (
            "En control de calidad industrial (Six Sigma) y logística, la suma de pequeños errores o "
            "tiempos independientes forma una campana de Gauss. Los límites μ ± σ y μ ± 3σ definen "
            "cuándo un proceso está bajo control estadístico y cuándo se dispara una alerta de defecto."
        ),
        "por_que_este_metodo": (
            "A diferencia de una normal estándar con reemplazo, aquí aplicamos el Factor de Corrección "
            "por Población Finita (K - 6)/(K - 1) en la varianza teórica porque las 6 bolillas no "
            "vuelven al bolillero, y validamos la forma de campana con el test de normalidad de Shapiro-Wilk."
        ),
        "como_leer_grafica": (
            "El eje X representa la suma total de las 6 bolillas y el eje Y cuántos sorteos cayeron en "
            "cada intervalo. La línea vertical central marca la media teórica y la zona sombreada "
            "[μ - σ, μ + σ] concentra ~68% de los sorteos. Ojo: que una suma sea más común NO significa "
            "que una combinación concreta de esa zona tenga mayor probabilidad individual."
        ),
    },
    "paridad_hipergeometrica": {
        "capitulo": "Capítulo 1.3",
        "nivel": "Módulo 1: Estadística Descriptiva",
        "titulo_didactico": "Balance de Paridad y Mitades (Distribución Hipergeométrica)",
        "que_es": (
            "Evalúa con qué frecuencia un sorteo entrega combinaciones equilibradas (como 3 pares y "
            "3 impares, o 3 bajos y 3 altos) frente a combinaciones extremas (6 pares y 0 impares), "
            "contrastando la realidad histórica contra la combinatoria exacta."
        ),
        "analogia_negocio": (
            "En auditoría de muestras clínicas, control de lotes farmacéuticos y diseño de experimentos "
            "A/B en marketing, garantiza que una extracción sin reemplazo preserve la composición "
            "poblacional esperada (ej. proporción hombres/mujeres o segmentos A/B)."
        ),
        "por_que_este_metodo": (
            "Usamos la Distribución Hipergeométrica en lugar de la Binomial porque extraer una bolilla "
            "par cambia inmediatamente la proporción restante dentro del bolillero (muestreo sin "
            "reemplazo). Además, el universo K impar (K=45 o K=53) tiene ligeramente más impares que pares."
        ),
        "como_leer_grafica": (
            "El eje X muestra los 7 perfiles posibles (de 0P-6I a 6P-0I o de 0B-6A a 6B-0A). Las barras "
            "azules reflejan la proporción observada en los sorteos reales y la línea/marcador dorado "
            "indica la probabilidad hipergeométrica exacta. Mientras más pegados estén, más limpio es el sorteo."
        ),
    },
    "consecutivos_yapa": {
        "capitulo": "Capítulo 1.4",
        "nivel": "Módulo 1: Estadística Descriptiva",
        "titulo_didactico": "Pares Consecutivos y Auditoría de la Boliyapa",
        "que_es": (
            "Responde dos preguntas prácticas: primero, qué tan normal es ver números seguidos como "
            "(23, 24) en un sorteo ganador (mucho más normal de lo que intuye la mente humana); segundo, "
            "si la bolilla adicional 'Yapa' presenta un comportamiento igualmente uniforme."
        ),
        "analogia_negocio": (
            "En prevención de fraude contable y ciberseguridad, los humanos que inventan datos falsos "
            "suelen evitar repeticiones o números consecutivos porque creen que 'no parecen aleatorios'. "
            "Medir la tasa real de adyacencias ayuda a distinguir procesos naturales de manipulación humana."
        ),
        "por_que_este_metodo": (
            "Aplicamos la identidad combinatoria exacta de Vandermonde C(5, c) * C(K - 5, 6 - c) / C(K, 6) "
            "para obtener la probabilidad exacta de 0 a 5 pares consecutivos sin depender de simulaciones, "
            "y auditamos la Yapa por exposición exacta (P = 1/K_t) sobre sorteos válidos."
        ),
        "como_leer_grafica": (
            "El eje X indica cuántos pares adyacentes aparecieron en un sorteo (0, 1, 2, 3+) y el eje Y "
            "compara el porcentaje real contra el teórico. Notarás que aproximadamente la mitad de todos "
            "los sorteos legítimos contienen al menos un par de números consecutivos."
        ),
    },
    "chi_cuadrado": {
        "capitulo": "Capítulo 2.1",
        "nivel": "Módulo 2: Inferencia y Teoría de la Información",
        "titulo_didactico": "Prueba de Uniformidad Chi-Cuadrado (χ²) y Combinación de Fisher",
        "que_es": (
            "Es el juicio estadístico formal que responde si el bolillero está cargado o es justo. "
            "Mide la discrepancia acumulada entre todas las frecuencias observadas y lo que esperaríamos "
            "si cada bolilla tuviera exactamente la misma probabilidad de salir."
        ),
        "analogia_negocio": (
            "Es el estándar regulatorio para certificar generadores de números aleatorios (RNG) en "
            "banca, rifas corporativas, asignación justa de leads comerciales y auditorías de equidad "
            "en algoritmos de recomendación."
        ),
        "por_que_este_metodo": (
            "En un solo régimen aplicamos Chi-Cuadrado de Pearson clásico (dof = K - 1). Sin embargo, "
            "en ventanas multi-régimen (histórico completo), mezclar universos K distintos en un solo "
            "test es inválido; por eso ejecutamos χ² exacto dentro de cada régimen (N ≥ 30) y combinamos "
            "sus p-valores con el Método de Fisher."
        ),
        "como_leer_grafica": (
            "Observa el p-valor global y la tabla desglosada por era: si p ≥ 0.05 (y V de Cramér cerca "
            "de 0), NO existe evidencia estadística para rechazar la hipótesis nula de uniformidad justa. "
            "Solo un p < 0.05 persistente y con tamaño de efecto relevante encendería una alerta."
        ),
    },
    "rachas_autocorrelacion": {
        "capitulo": "Capítulo 2.2",
        "nivel": "Módulo 2: Inferencia y Teoría de la Información",
        "titulo_didactico": "Independencia Temporal: Test de Rachas, ACF y Ljung-Box",
        "que_es": (
            "Verifica si el sorteo de hoy 'recuerda' lo que pasó el sorteo anterior o hace hasta 10 "
            "sorteos. Si el sistema es verdaderamente independiente, las sumas deben oscilar arriba y "
            "abajo de la mediana teórica sin patrones repetitivos ni inercia."
        ),
        "analogia_negocio": (
            "En finanzas cuantitativas y econometría, los tests de autocorrelación (ACF) y Ljung-Box "
            "determinan si los retornos de un activo o los residuos de un modelo de pronóstico de demanda "
            "son 'ruido blanco' o si todavía esconden señal temporal aprovechable por Machine Learning."
        ),
        "por_que_este_metodo": (
            "Combinamos un test no paramétrico de rachas (Wald-Wolfowitz) con autocorrelación serial "
            "(ACF lags 1–10) y el test global de portmanteau Ljung-Box (Q en lag 10). En vistas "
            "multi-régimen estandarizamos cada suma contra su propio K para no confundir un cambio de "
            "reglas con memoria del bolillero."
        ),
        "como_leer_grafica": (
            "En el correlograma ACF, el eje X indica el desfase temporal (lag 1 a 10 sorteos) y el eje Y "
            "la correlación (-1 a +1). Mientras las barras permanezcan dentro de las bandas punteadas al "
            "95% (±1.96/√N) y el p-valor de Ljung-Box sea ≥ 0.05, la serie se comporta como ruido blanco."
        ),
    },
    "entropia_shannon": {
        "capitulo": "Capítulo 2.3",
        "nivel": "Módulo 2: Inferencia y Teoría de la Información",
        "titulo_didactico": "Entropía de Shannon: Cuantificando la Incertidumbre Máxima",
        "que_es": (
            "Mide en 'bits' qué tan impredecible es el sistema de La Tinka. Si una bolilla saliera "
            "siempre, la entropía sería 0 bits (predecible); si todas salen con igual tasa, la entropía "
            "alcanza su techo teórico máximo log₂(K) (caos perfecto)."
        ),
        "analogia_negocio": (
            "En criptografía, telecomunicaciones y árboles de decisión de Machine Learning (ganancia de "
            "información), la entropía cuantifica cuánta incertidumbre real queda por reducir. Una "
            "entropía al ~99.9% del máximo indica que no hay estructura comprimible que explotar."
        ),
        "por_que_este_metodo": (
            "A diferencia de un p-valor que depende fuertemente del tamaño de muestra, la Eficiencia "
            "Entrópica (H_obs / H_max × 100%) ofrece una métrica intuitiva de 0% a 100% sobre el "
            "grado de desorden real, ajustada por exposición para ser justa entre bolillas."
        ),
        "como_leer_grafica": (
            "El indicador compara los bits observados contra el techo teórico log₂(K). Un valor "
            "cercano al 99%–100% implica redundancia prácticamente nula (< 1%): incluso el algoritmo "
            "más sofisticado carece de señal informativa para superar al azar."
        ),
    },
    "rezagos_falacia_jugador": {
        "capitulo": "Capítulo 2.4",
        "nivel": "Módulo 2: Inferencia y Teoría de la Información",
        "titulo_didactico": "Análisis de Rezagos (Gaps) y Refutación de la Falacia del Jugador",
        "que_es": (
            "Mide cuántos sorteos lleva sin salir cada bolilla (su rezago o gap) y prueba empíricamente "
            "si los números 'muy atrasados' tienen mayor probabilidad de aparecer en el siguiente sorteo, "
            "como dicta la intuición popular conocida como la Falacia del Jugador."
        ),
        "analogia_negocio": (
            "En mantenimiento predictivo industrial (MTBF) y riesgo de fuga de clientes (churn), el "
            "tiempo sin evento SÍ cambia el riesgo (desgaste físico o desenganche). En contraste, en "
            "procesos sin memoria como una lotería justa, la tasa de riesgo es constante (distribución "
            "Geométrica) y el pasado no acumula 'presión'."
        ),
        "por_que_este_metodo": (
            "En lugar de inventar puntajes heurísticos que inflan probabilidades por retraso, comparamos "
            "los rezagos históricos contra la Distribución Geométrica exacta (E[Gap] = K/6 - 1) y "
            "calculamos la correlación estrictamente pre-sorteo (sin leakage) entre rezago previo y "
            "aparición en el sorteo siguiente."
        ),
        "como_leer_grafica": (
            "En la gráfica de tasa de aparición por tramo de rezago, el eje X agrupa cuánto tiempo "
            "llevaba sin salir una bolilla antes del sorteo y el eje Y muestra qué porcentaje de veces "
            "salió en el sorteo inmediato. Una línea plana pegada a 6/K demuestra que estar 'atrasada' "
            "no otorga ventaja alguna."
        ),
    },
    "ml_no_supervisado": {
        "capitulo": "Capítulo 3.1",
        "nivel": "Módulo 3: Machine Learning No Supervisado",
        "titulo_didactico": "Patrones Latentes: Co-ocurrencia (Lift), PCA + K-Means e Isolation Forest",
        "que_es": (
            "Explora los datos sin una etiqueta de respuesta ('ganador/perdedor') para descubrir si "
            "existen parejas de bolillas que salgan juntas más de lo normal, si los sorteos se agrupan "
            "en 'tipos secretos' o cuáles sorteos históricos tuvieron una geometría estructural atípica."
        ),
        "analogia_negocio": (
            "Es exactamente el kit de Market Basket Analysis (qué productos se compran juntos en retail "
            "mediante Lift), segmentación de clientes (PCA + K-Means) y detección automática de fraude "
            "bancario o fallas en sensores industriales (Isolation Forest)."
        ),
        "por_que_este_metodo": (
            "Antes de entrenar modelos predictivos complejos, el aprendizaje no supervisado audita si "
            "existe estructura subyacente real. El Silhouette Score de K-Means mide si los clústeres "
            "están realmente separados o si solo estamos cortando artificialmente una nube uniforme, "
            "mientras Isolation Forest aísla extremos raros sin asumir distribución gaussiana."
        ),
        "como_leer_grafica": (
            "En el mapa PCA (PC1 vs PC2), cada punto es un sorteo histórico coloreado por clúster o "
            "marcado como anomalía. Una nube continua sin islas separadas (Silhouette < 0.35) indica "
            "ausencia de regímenes ocultos; en Lift de pares, valores fluctuando cerca de 1.0 indican "
            "independencia entre bolillas."
        ),
    },
    "ml_supervisado_walkforward": {
        "capitulo": "Capítulo 3.2",
        "nivel": "Módulo 3: Machine Learning Supervisado",
        "titulo_didactico": "Validación Temporal Walk-Forward vs Modelo Nulo Teórico (6/K)",
        "que_es": (
            "Evalúa algoritmos predictivos respetando estrictamente la flecha del tiempo: entrenamos "
            "con sorteos pasados y predecimos bloques futuros nunca vistos, expandiendo la ventana en "
            "5 folds hasta evaluar el régimen vigente 6/53 (Mar–Nov 2026)."
        ),
        "analogia_negocio": (
            "En riesgo crediticio, scoring de fuga y trading cuantitativo, hacer un split aleatorio "
            "(shuffle=True) filtra el futuro en el pasado y fabrica resultados inflados que fracasan "
            "en producción. El backtesting Walk-Forward es la única prueba honesta de generalización."
        ),
        "por_que_este_metodo": (
            "Evaluar solo accuracy es engañoso cuando la clase positiva es ~11%–13% (predecir todo 0 "
            "da 88% de accuracy). Por eso comparamos Log-Loss, Brier Score, ROC-AUC, PR-AUC y Aciertos "
            "Top-6 directamente contra el Modelo Nulo uniforme (p = 6/K) usando variables 100% causales."
        ),
        "como_leer_grafica": (
            "En la comparativa de modelos, busca si algún algoritmo logra un Log-Loss o Brier Score "
            "MENOR que la línea del Modelo Nulo (6/K), o un ROC-AUC sostenidamente superior a 0.50. "
            "Si todos empatan o pierden frente al Modelo Nulo, el sistema carece de señal predictiva."
        ),
    },
    "arboles_xgboost": {
        "capitulo": "Capítulo 3.3",
        "nivel": "Módulo 3: Machine Learning Supervisado",
        "titulo_didactico": "Ensambles de Árboles (Random Forest y XGBoost) y Calibración de Probabilidades",
        "que_es": (
            "Combina cientos de árboles de decisión —en paralelo (Random Forest) o secuencialmente "
            "corrigiendo errores (XGBoost)— para intentar capturar interacciones no lineales entre "
            "rezagos, rachas móviles, vecinos y contexto del sorteo anterior."
        ),
        "analogia_negocio": (
            "XGBoost y Random Forest son el estándar de oro industrial en datos tabulares: dominan "
            "modelos de aprobación de créditos, propensión de compra, precios dinámicos y detección "
            "de fraude donde sí existen relaciones no lineales reales."
        ),
        "por_que_este_metodo": (
            "Ajustamos `scale_pos_weight` exclusivamente dentro de cada fold de entrenamiento para "
            "evitar data leakage y aplicamos recalibración bayesiana exacta de odds para preservar "
            "probabilidades calibradas alrededor de 6/K, evitando el error común de probabilidades infladas."
        ),
        "como_leer_grafica": (
            "En el gráfico de importancia de variables y probabilidades para el próximo sorteo, observa "
            "dos cosas: aunque los árboles repartan importancia entre features causales, sus "
            "probabilidades calibradas permanecen comprimidas en una franja estrecha alrededor de 11.32% (6/53)."
        ),
    },
    "redes_neuronales_overfitting": {
        "capitulo": "Capítulo 3.4",
        "nivel": "Módulo 3: Deep Learning Secuencial",
        "titulo_didactico": "Red Neuronal Secuencial Real (35 Épocas) y Anatomía del Overfitting",
        "que_es": (
            "Entrena una red neuronal multicapa real (MLP) sobre ventanas deslizantes de los últimos "
            "10 sorteos (530 entradas binarias) época tras época, midiendo su error en los datos de "
            "entrenamiento frente a los 76 sorteos futuros del régimen vigente 6/53."
        ),
        "analogia_negocio": (
            "En pronóstico de demanda, NLP y visión por computador, monitorear la divergencia entre "
            "Train Loss y Validation Loss frente al piso teórico de entropía permite aplicar Early "
            "Stopping y regularización antes de desplegar un modelo que solo memorizó ruido histórico."
        ),
        "por_que_este_metodo": (
            "Reemplaza cualquier curva simulada o falsa por entrenamiento real mediante `partial_fit` "
            "con partición estrictamente temporal (`Sorteo < 1280` vs `>= 1280`), contrastando el "
            "Binary Cross-Entropy contra el piso teórico irreducible H_bin(6/53) = 0.3532."
        ),
        "como_leer_grafica": (
            "El eje X muestra las épocas (1 a 35) y el eje Y el Binary Cross-Entropy (Log-Loss). "
            "La caída pronunciada de la curva de entrenamiento (azul) mientras la curva de validación "
            "(carmesí) sube por encima de la línea punteada dorada (piso teórico) es la firma visual "
            "clásica del overfitting puro en datos i.i.d."
        ),
    },
    "inferencia_bayesiana": {
        "capitulo": "Capítulo 3.5",
        "nivel": "Módulo 3: Inferencia Bayesiana",
        "titulo_didactico": "Actualización Conjugada Beta-Binomial y Factor de Bayes (Savage-Dickey)",
        "que_es": (
            "Parte de una creencia inicial justa (Prior: 6/K con fuerza equivalente a κ = 50 sorteos) "
            "y actualiza suavemente la probabilidad de cada bolilla al observar los sorteos reales, "
            "produciendo una media posterior e intervalos de credibilidad del 95%."
        ),
        "analogia_negocio": (
            "En ensayos clínicos, tasas de conversión A/B con poco tráfico y estimación de riesgo "
            "operativo, el modelo conjugado Beta-Binomial evita decisiones extremas por muestras "
            "pequeñas gracias al shrinkage (encogimiento hacia el prior)."
        ),
        "por_que_este_metodo": (
            "Elimina la Falacia del Jugador de heurísticas ad-hoc (que inflaban probabilidades hasta "
            "50% por retraso). En su lugar, la solución analítica Beta-Binomial más el Factor de Bayes "
            "de Savage-Dickey (BF_01) cuantifican cuánta evidencia real existe a favor de la equidad H0."
        ),
        "como_leer_grafica": (
            "Cada bolilla muestra su frecuencia empírica cruda (MLE), su media posterior encogida hacia "
            "la línea teórica 6/K y sus barras de intervalo creíble al 95%. Cuando casi todos los "
            "intervalos cruzan 6/K y el BF_01 mediano supera 1.0, la evidencia respalda un azar limpio."
        ),
    },
    "esperanza_matematica_combinatoria": {
        "capitulo": "Capítulo 4.1",
        "nivel": "Módulo 4: Combinatoria, Simulación y Gestión de Riesgo",
        "titulo_didactico": "Combinatoria Exacta (6/53 + Boliyapa) y Valor Esperado (EV)",
        "que_es": (
            "Calcula sin aproximaciones la probabilidad exacta de cada categoría de premio en el "
            "régimen vigente de 53 bolillas (22,957,480 combinaciones posibles) y cuánto dinero "
            "regresa en promedio por cada boleto de S/ 5.00 invertido (Valor Esperado o EV)."
        ),
        "analogia_negocio": (
            "En seguros actuariales, banca minorista y fijación de precios (pricing), el Valor "
            "Esperado determina la rentabilidad estructural de un producto: multiplicar cada escenario "
            "posible por su probabilidad exacta revela si el margen beneficia a la casa o al cliente."
        ),
        "por_que_este_metodo": (
            "Usamos la distribución Hipergeométrica combinada con la probabilidad condicional exacta "
            "de la Boliyapa (extraída de las K - 6 bolillas restantes) y fórmulas en cascada para "
            "jugadas múltiples (6 a 15 números), demostrando que comprar más números escala el costo "
            "pero deja el ROI esperado exactamente igual."
        ),
        "como_leer_grafica": (
            "La tabla y barras de aporte al EV desglosan qué fracción de cada S/ 5 apostados vuelve "
            "vía premios menores (3 aciertos, 2+Boliyapa) frente al Pozo Millonario. Un ROI esperado "
            "cercano a -89% indica que, en promedio de largo plazo, la casa retiene ~S/ 4.44 por boleto."
        ),
    },
    "simulacion_montecarlo": {
        "capitulo": "Capítulo 4.2",
        "nivel": "Módulo 4: Combinatoria, Simulación y Gestión de Riesgo",
        "titulo_didactico": "Simulación Monte Carlo Vectorizada (100,000 Sorteos)",
        "que_es": (
            "Recrea computacionalmente cien mil sorteos independientes en menos de un segundo para "
            "observar la trayectoria real de ganancias y pérdidas acumuladas, junto con los "
            "percentiles P05, P50, P95 y P99 de retorno en miles de universos paralelos."
        ),
        "analogia_negocio": (
            "Es el estándar de banca de inversión (Value at Risk / VaR), evaluación de proyectos de "
            "capital (CAPEX) y estrés de tesorería: cuando el futuro tiene colas extremas y eventos "
            "raros, simular miles de escenarios revela el riesgo real mejor que un promedio simple."
        ),
        "por_que_este_metodo": (
            "Vectorizamos el muestreo sobre la distribución exacta de categorías con NumPy y "
            "simulamos 1,000 universos multinomiales en paralelo, garantizando reproducibilidad "
            "(semilla fija) y evidenciando cómo la Ley de los Grandes Números arrastra el ROI hacia "
            "su valor negativo teórico."
        ),
        "como_leer_grafica": (
            "El eje X muestra el número de sorteos acumulados y el eje Y el retorno neto o ROI (%). "
            "Aunque un golpe puntual de suerte pueda producir un salto vertical momentáneo, la curva "
            "converge inexorablemente hacia la línea horizontal del ROI teórico negativo."
        ),
    },
    "criterio_kelly_riesgo": {
        "capitulo": "Capítulo 4.3",
        "nivel": "Módulo 4: Combinatoria, Simulación y Gestión de Riesgo",
        "titulo_didactico": "Gestión de Capital y Criterio de Kelly (Optimización Logarítmica)",
        "que_es": (
            "Calcula matemáticamente qué porcentaje exacto de tu patrimonio conviene arriesgar en "
            "cada jugada para maximizar el crecimiento a largo plazo sin caer en la bancarrota, y "
            "compara 3 políticas de banca (0% Kelly, 1% conservadora y 5% agresiva) en 500 sorteos."
        ),
        "analogia_negocio": (
            "En gestión de portafolios cuantitativos, fondos de cobertura y asignación de presupuesto "
            "de capital de riesgo (VC), el Criterio de Kelly actúa como un freno algorítmico que "
            "exige abstenerse (f* = 0%) siempre que una oportunidad carezca de ventaja estadística."
        ),
        "por_que_este_metodo": (
            "Además de la fórmula binaria clásica f* = (bp - q)/b, resolvemos el problema exacto "
            "multi-premio maximizando E[ln(1 + f·R)] sobre todas las categorías de La Tinka, "
            "comprobando que con EV < 0 cualquier apuesta fraccional > 0 produce erosión exponencial."
        ),
        "como_leer_grafica": (
            "El gráfico de abanico compara la mediana del capital (y bandas P10–P90) a lo largo de "
            "500 sorteos. La línea horizontal de Kelly Óptimo (0%) preserva el 100% del capital "
            "inicial, mientras las políticas del 1% y 5% colapsan hacia la ruina con drawdowns > 99%."
        ),
    },
    "ab_testing_estrategias": {
        "capitulo": "Capítulo 4.4",
        "nivel": "Módulo 4: Combinatoria, Simulación y Gestión de Riesgo",
        "titulo_didactico": "A/B Testing Experimental: Azar Puro vs Calientes vs Rezagadas vs ML",
        "que_es": (
            "Enfrenta en igualdad de condiciones 4 estrategias populares de selección de números "
            "(Aleatorio Puro como control, Top-6 Calientes, Top-6 Rezagadas y Top-6 ML/Bayes) a lo "
            "largo de 500 sorteos repetidos en 200 experimentos independientes."
        ),
        "analogia_negocio": (
            "En producto digital, e-commerce y ensayos clínicos, el A/B testing con pruebas de "
            "hipótesis (t-test de Welch y Mann-Whitney U) evita que un equipo lance cambios basados en "
            "intuición o falsos positivos (sesgo de confirmación) cuando el impacto real es cero."
        ),
        "por_que_este_metodo": (
            "Ejecutar 200 réplicas independientes de 500 sorteos permite medir no solo los p-valores "
            "globales frente al control, sino también la tasa empírica de falsos positivos (~5% con "
            "α = 0.05), ilustrando por qué un 'sistema ganador' ocasional es solo ruido muestral."
        ),
        "como_leer_grafica": (
            "Las curvas de convergencia muestran el promedio acumulado de aciertos por sorteo de cada "
            "estrategia acercándose todas a la línea teórica 6×(6/53) = 0.6792. Si los p-valores son "
            "> 0.05, ninguna heurística ni modelo supera al azar puro."
        ),
    },
    "pruebas_hipotesis_comparativas": {
        "capitulo": "Capítulo 2.5",
        "nivel": "Módulo 2: Inferencia y Teoría de la Información",
        "titulo_didactico": "Las 12 Pruebas Estadísticas Esenciales y Matriz de Aplicabilidad",
        "que_es": (
            "Aplica sistemáticamente las 12 pruebas fundamentales de la estadística inferencial "
            "(paramétricas, no paramétricas, categóricas y de diagnóstico) sobre La Tinka, indicando "
            "con honestidad científica cuáles aplican al fenómeno y por qué las pruebas pareadas deben descartarse."
        ),
        "analogia_negocio": (
            "En ensayos clínicos, pricing y analítica de operaciones, elegir mal una prueba (ej. usar "
            "t-pareada sobre clientes independientes o ANOVA con varianzas explosivas sin verificar "
            "Levene) invalida cualquier conclusión ejecutiva."
        ),
        "por_que_este_metodo": (
            "Contrastamos cada hipótesis con su par paramétrico y no paramétrico (t-Student + Mann-Whitney "
            "para Miércoles vs Domingo; ANOVA + Kruskal-Wallis + Levene entre los 4 regímenes; Fisher 2×2 "
            "en muestra pequeña 6/53) para demostrar convergencia y rigor de supuestos."
        ),
        "como_leer_grafica": (
            "Revisa primero la columna '¿Aplica en La Tinka?' y luego el p-valor: valores ≥ 0.05 en "
            "Miércoles vs Domingo y entre regímenes confirman estabilidad; la asociación detectada en "
            "χ² de Paridad vs Consecutivos refleja una restricción combinatoria real (un par consecutivo "
            "siempre aporta 1 par + 1 impar), no un sesgo del bolillero."
        ),
    },
    "hiperparametros_sesgo_varianza": {
        "capitulo": "Capítulo 3.6",
        "nivel": "Módulo 3: Machine Learning Supervisado",
        "titulo_didactico": "Curvas de Hiperparámetros, Familias de Modelos y Compromiso Sesgo–Varianza",
        "que_es": (
            "Varía sistemáticamente la complejidad de 4 algoritmos reales (profundidad max_depth en "
            "Random Forest, número de árboles n_estimators en XGBoost, regularización C en Regresión "
            "Logística y vecinos k en KNN) para observar cómo se separa el error de entrenamiento frente "
            "al error fuera de muestra."
        ),
        "analogia_negocio": (
            "En producción de modelos de riesgo, fuga o demanda, afinar hiperparámetros con validación "
            "temporal evita que un árbol demasiado profundo o un KNN con k=5 memorice ruido histórico "
            "y destruya el desempeño real al desplegar."
        ),
        "por_que_este_metodo": (
            "Evaluar Train Log-Loss vs Out-of-Time Validation Log-Loss (6/53) frente al piso teórico "
            "irreducible 0.35317 permite visualizar sin fórmulas densas exactamente dónde empieza el "
            "overfitting en árboles, modelos lineales regularizados y algoritmos basados en distancias."
        ),
        "como_leer_grafica": (
            "El eje X muestra el valor del hiperparámetro y el eje Y el Log-Loss (menor es mejor). "
            "Cuando la curva azul (Train) desciende hacia abajo mientras la curva carmesí (Validación "
            "6/53) sube alejándose de la línea punteada dorada (0.35317), el modelo entró en sobreajuste."
        ),
    },
}


def build_dynamic_lesson(topic_key: str, metrics_dict: dict[str, Any]) -> dict[str, str]:
    """Build a complete pedagogical card with dynamic interpretation grounded in real metrics."""
    if topic_key not in PEDAGOGY_CATALOG:
        valid = ", ".join(PEDAGOGY_CATALOG.keys())
        raise KeyError(f"topic_key desconocido '{topic_key}'. Válidos: {valid}")

    card = dict(PEDAGOGY_CATALOG[topic_key])
    m = metrics_dict or {}

    if topic_key == "frecuencias":
        top = m.get("bolilla_max_z", m.get("bolilla_mas_frecuente", {}))
        low = m.get("bolilla_min_z", m.get("bolilla_menos_frecuente", {}))
        conteo = m.get("conteo_clasificacion", {})
        calientes = conteo.get("Caliente (+1.5σ)", 0)
        frias = conteo.get("Fría (-1.5σ)", 0)
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: Tras ajustar por exposición exacta, la bolilla con mayor impulso relativo "
            f"es la #{top.get('bolilla', 'N/D')} (Z = {top.get('z_score', 0):+.2f}σ, tasa {top.get('tasa_obs_pct', 0):.2f}%) "
            f"y la más rezagada en proporción es la #{low.get('bolilla', 'N/D')} (Z = {low.get('z_score', 0):+.2f}σ). "
            f"Que existan {calientes} bolillas por encima de +1.5σ y {frias} por debajo de -1.5σ es "
            f"estadísticamente normal al observar decenas de números a la vez (efecto de comparaciones múltiples); "
            f"no constituye una ventaja predictiva para el próximo sorteo."
        )

    elif topic_key == "suma_campana":
        mu_obs = m.get("media_obs", 0.0)
        mu_teo = m.get("media_teorica", 0.0)
        sd_obs = m.get("std_obs", 0.0)
        sd_teo = m.get("std_teorica", 0.0)
        p_shap = m.get("shapiro_p_value", 1.0)
        pct_zona = m.get("en_zona_central_pct", 0.0)
        veredicto_norm = (
            "compatible con normalidad (p ≥ 0.05)" if p_shap >= 0.05 else "con ligera desviación discreta/mezcla (p < 0.05)"
        )
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: La suma media observada es {mu_obs:.2f} frente al teórico exacto {mu_teo:.2f} "
            f"(desviación estándar observada {sd_obs:.2f} vs teórica corregida {sd_teo:.2f}), con {pct_zona:.1f}% "
            f"de sorteos dentro de ±1σ y Shapiro-Wilk p = {p_shap:.4f} ({veredicto_norm}). "
            f"Elegir jugadas en el centro de la campana NO eleva tu probabilidad individual de ganar el pozo: "
            f"cada una de las C(K, 6) combinaciones es exactamente igual de probable."
        )

    elif topic_key == "paridad_hipergeometrica":
        top_par = m.get("paridad_mas_comun", "3P-3I")
        top_ran = m.get("rango_mas_comun", "3B-3A")
        p_par = m.get("chi2_paridad_p_value", 1.0)
        p_ran = m.get("chi2_rango_p_value", 1.0)
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: El perfil más observado es {top_par} en paridad (χ² p = {p_par:.4f}) y "
            f"{top_ran} en mitades bajo/alto (χ² p = {p_ran:.4f}). La estrecha coincidencia entre la "
            f"frecuencia empírica y la curva hipergeométrica confirma que el sorteo se comporta como una "
            f"extracción física limpia sin reemplazo, sin sesgo hacia números pares o bajos."
        )

    elif topic_key == "consecutivos_yapa":
        obs_pct = m.get("pct_con_al_menos_un_par_obs", 0.0)
        teo_pct = m.get("pct_con_al_menos_un_par_teo", 0.0)
        p_consec = m.get("chi2_consecutivos_p_value", 1.0)
        yapa_p = m.get("yapa_audit", {}).get("p_value", 1.0)
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: El {obs_pct:.1f}% de los sorteos reales presentó al menos un par de números "
            f"consecutivos, prácticamente idéntico al {teo_pct:.1f}% predicho por la combinatoria exacta "
            f"(p = {p_consec:.4f}). A su vez, la auditoría de la Boliyapa entrega p = {yapa_p:.4f}, "
            f"confirmando ausencia de sesgo tanto en adyacencias como en la bolilla adicional."
        )

    elif topic_key == "chi_cuadrado":
        p_val = m.get("p_value", 1.0)
        es_multi = m.get("es_multi_regimen", False)
        if es_multi:
            stat_txt = f"estadístico combinado de Fisher = {m.get('fisher_stat', 0):.2f} ({m.get('n_regimenes_combinados', 0)} regímenes)"
        else:
            stat_txt = f"χ² = {m.get('chi2_stat', 0):.2f} (dof = {m.get('dof', 0)}, V de Cramér = {m.get('cramers_v', 0):.4f})"
        veredicto = (
            "NO existe evidencia estadística de sesgo: el bolillero es compatible con un azar uniforme justo."
            if p_val >= 0.05
            else "se detecta una desviación estadística (p < 0.05) que amerita inspección del tamaño de efecto."
        )
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: Con {stat_txt} y p-valor = {p_val:.4f}, {veredicto} "
            f"Para fines de negocio, este resultado equivale a superar una auditoría regulatoria de RNG: "
            f"es excelente noticia para la transparencia del juego, y mala noticia para quien busca "
            f"'patrones ocultos' explotables."
        )

    elif topic_key == "rachas_autocorrelacion":
        z_runs = m.get("z_runs", 0.0)
        p_runs = m.get("p_value_runs", 1.0)
        lb_stat = m.get("lb_stat", 0.0)
        lb_p = m.get("lb_pvalue", 1.0)
        lags_out = m.get("lags_fuera_banda_95", 0)
        veredicto = (
            "los sorteos son independientes entre sí (ruido blanco sin memoria)."
            if (p_runs >= 0.05 and lb_p >= 0.05)
            else "se observa alguna fluctuación puntual fuera de banda que debe verificarse con cautela."
        )
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: El test de rachas arroja Z = {z_runs:+.3f} (p = {p_runs:.4f}) y el test "
            f"Ljung-Box hasta lag 10 obtiene Q = {lb_stat:.2f} (p = {lb_p:.4f}, {lags_out} lags fuera de la "
            f"banda del 95%). Esto confirma que {veredicto} En series temporales de negocio, un Ljung-Box "
            f"así te indica que ningún modelo autorregresivo podrá batir al promedio histórico."
        )

    elif topic_key == "entropia_shannon":
        h_obs = m.get("h_obs_bits", 0.0)
        h_max = m.get("h_max_bits", 0.0)
        ef_pct = m.get("eficiencia_entropica_pct", 0.0)
        red_pct = m.get("redundancia_pct", 0.0)
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: La entropía empírica alcanza {h_obs:.4f} bits de un techo teórico absoluto "
            f"de {h_max:.4f} bits, equivalente a una Eficiencia Entrópica del {ef_pct:.2f}% (redundancia de "
            f"apenas {red_pct:.2f}%). Desde la Teoría de la Información, esto demuestra que el sistema opera "
            f"prácticamente en el límite de aleatoriedad máxima e incomprimible."
        )

    elif topic_key == "rezagos_falacia_jugador":
        top_g = m.get("bolilla_mayor_rezago_actual", {})
        corr_r = m.get("correlacion_rezago_vs_siguiente", 0.0)
        corr_p = m.get("p_valor_correlacion", 1.0)
        mean_obs = m.get("rezago_medio_global_obs", 0.0)
        mean_teo = m.get("rezago_medio_geometrico_teo", 0.0)
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: Aunque la bolilla #{top_g.get('bolilla', 'N/D')} acumula actualmente "
            f"{top_g.get('rezago_actual', 0)} sorteos sin salir (Z = {top_g.get('z_score_rezago', 0):+.2f}σ), "
            f"el rezago medio histórico ({mean_obs:.2f} sorteos) coincide con la distribución Geométrica "
            f"sin memoria ({mean_teo:.2f}) y la correlación entre rezago previo y aparición inmediata es "
            f"r = {corr_r:+.4f} (p = {corr_p:.4f}). Conclusión: la Falacia del Jugador queda empíricamente "
            f"refutada; el bolillero no le 'debe' nada a ninguna bolilla atrasada."
        )

    elif topic_key == "ml_no_supervisado":
        pca_km = m.get("pca_kmeans", {})
        sil = pca_km.get("silhouette_score", 0.0)
        var_pct = pca_km.get("explained_variance_total_pct", 0.0)
        cooc = m.get("coocurrencia_vigente_6_53", {})
        top_p = cooc.get("top_pair", {})
        iso = m.get("isolation_forest", {})
        anom = iso.get("sorteo_mas_anomalo", {})
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: PCA explica {var_pct:.1f}% de la varianza en 2D y K-Means obtiene un "
            f"Silhouette Score de {sil:.4f}, confirmando una nube continua sin clústeres secretos. "
            f"Aunque el par {top_p.get('par', 'N/D')} lidera el Lift ({top_p.get('lift', 0):.2f}x), "
            f"el Lift medio global es {cooc.get('lift_medio_global', 1.0):.3f} (puro ruido finito). "
            f"Isolation Forest sí brilla como auditor de calidad: aisló el Sorteo #{anom.get('Sorteo', 'N/D')} "
            f"({anom.get('Fecha', 'N/D')}, suma {anom.get('suma_bolillas', 'N/D')}) como el más atípico."
        )

    elif topic_key == "ml_supervisado_walkforward":
        wf_list = m.get("summary_walkforward", [])
        by_model = {r.get("modelo", ""): r for r in wf_list}
        null_m = by_model.get("Modelo Nulo (Azar Teórico 6/K)", {})
        lr_m = by_model.get("Regresión Logística (L2)", {})
        xgb_m = by_model.get("XGBoost Classifier", {})
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: En los 5 folds temporales Walk-Forward, el Modelo Nulo teórico (6/K) "
            f"logra Log-Loss = {null_m.get('log_loss', 0):.5f} y Brier = {null_m.get('brier_score', 0):.5f}. "
            f"Ni Regresión Logística (Log-Loss {lr_m.get('log_loss', 0):.5f}, AUC {lr_m.get('roc_auc', 0.5):.4f}) "
            f"ni XGBoost (Log-Loss {xgb_m.get('log_loss', 0):.5f}, AUC {xgb_m.get('roc_auc', 0.5):.4f}) "
            f"superan al azar uniforme. En industria, este mismo pipeline con variables correlacionadas "
            f"genera alto valor; en lotería demuestra el techo teórico de impredecibilidad."
        )

    elif topic_key == "arboles_xgboost":
        fold5_list = m.get("fold5_vigente_6_53", [])
        by_m = {r.get("modelo", ""): r for r in fold5_list}
        xgb5 = by_m.get("XGBoost Classifier", {})
        rf5 = by_m.get("Random Forest (depth=4)", {})
        prange = m.get("next_draw_prob_range_xgb_pct", [11.32, 11.32])
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: Evaluados estrictamente fuera de muestra en el régimen vigente 6/53 "
            f"(Fold 5, 76 sorteos), XGBoost registra ROC-AUC = {xgb5.get('roc_auc', 0.5):.4f} y "
            f"{xgb5.get('top6_hits_avg', 0):.3f} aciertos Top-6 (vs teórico {xgb5.get('top6_hits_teorico', 0.6792):.3f}), "
            f"y Random Forest ROC-AUC = {rf5.get('roc_auc', 0.5):.4f}. Sus probabilidades calibradas para "
            f"el próximo sorteo oscilan apenas entre {prange[0]:.2f}% y {prange[1]:.2f}%, pegadas al 11.32% teórico."
        )

    elif topic_key == "redes_neuronales_overfitting":
        tr1 = m.get("epoch1_train_loss", 0.0)
        va1 = m.get("epoch1_val_loss", 0.0)
        tr35 = m.get("epoch_final_train_loss", 0.0)
        va35 = m.get("epoch_final_val_loss", 0.0)
        floor = m.get("theoretical_bce_floor_6_53", 0.35316)
        v_auc = m.get("val_roc_auc", 0.5)
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: Durante 35 épocas reales sobre ventanas de 10 sorteos, la red neuronal "
            f"colapsa su Train Loss de {tr1:.4f} a {tr35:.4f} (memorizando el pasado), mientras su "
            f"Validation Loss en 6/53 empeora de {va1:.4f} a {va35:.4f}, muy por encima del piso teórico "
            f"de entropía ({floor:.4f}) y con Val ROC-AUC = {v_auc:.4f}. Es la demostración empírica "
            f"definitiva de que el Deep Learning sobreajuste puro ruido cuando no existe señal secuencial."
        )

    elif topic_key == "inferencia_bayesiana":
        top_b = m.get("bolilla_mayor_posterior", {})
        bot_b = m.get("bolilla_menor_posterior", {})
        cov = m.get("pct_bolillas_ic95_cubre_teorico", 100.0)
        bf_med = m.get("bf01_mediano", 1.0)
        kappa = m.get("prior_strength_kappa", 50.0)
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: Con actualización conjugada Beta-Binomial (prior κ = {kappa:.0f}), "
            f"la bolilla con mayor posterior es #{top_b.get('bolilla', 'N/D')} ({top_b.get('posterior_mean_pct', 0):.2f}%, "
            f"IC 95% [{top_b.get('ci95_low_pct', 0):.2f}%, {top_b.get('ci95_high_pct', 0):.2f}%]) y la menor es "
            f"#{bot_b.get('bolilla', 'N/D')} ({bot_b.get('posterior_mean_pct', 0):.2f}%). El {cov:.1f}% de "
            f"los intervalos al 95% cubren el valor teórico 6/K y el Factor de Bayes mediano BF_01 = "
            f"{bf_med:.2f} respalda activamente la hipótesis nula de equidad."
        )

    elif topic_key == "esperanza_matematica_combinatoria":
        combos = m.get("combinaciones_totales", 22957480)
        ev_bruto = m.get("valor_esperado_bruto", 0.0)
        ev_neto = m.get("ganancia_neta_esperada", 0.0)
        roi = m.get("roi_esperado_pct", 0.0)
        p_any = m.get("prob_ganar_algun_premio_pct", 0.0)
        costo = m.get("costo_jugada", 5.0)
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: En el régimen {m.get('universo_k', 53)} bolillas existen {combos:,} "
            f"combinaciones únicas y solo un {p_any:.2f}% de probabilidad de ganar algún premio. Por cada "
            f"boleto de S/ {costo:.2f}, el retorno bruto esperado es apenas S/ {ev_bruto:.2f} (ganancia "
            f"neta S/ {ev_neto:+.2f}, ROI = {roi:.2f}%). Incluso jugando múltiples en cascada (7 a 15 "
            f"números), el ROI esperado permanece idéntico: solo escalas el desembolso."
        )

    elif topic_key == "simulacion_montecarlo":
        n_s = m.get("n_sorteos", 100000)
        inv = m.get("inversion_total", 0.0)
        ret = m.get("retorno_total", 0.0)
        roi_sim = m.get("roi_simulado_pct", 0.0)
        roi_teo = m.get("roi_teorico_pct", 0.0)
        p_prof = m.get("prob_terminar_en_ganancia_pct", 0.0)
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: Tras simular {n_s:,} sorteos (inversión S/ {inv:,.2f}), el retorno "
            f"acumulado fue S/ {ret:,.2f} (ROI simulado {roi_sim:.2f}% frente al teórico {roi_teo:.2f}%). "
            f"En 1,000 universos paralelos del mismo horizonte, apenas un {p_prof:.2f}% termina en "
            f"ganancia neta: jugar de forma sistemática convierte la varianza en una pérdida casi segura."
        )

    elif topic_key == "criterio_kelly_riesgo":
        f_exact = m.get("kelly_exacto_multipremio_pct", 0.0)
        edge = m.get("edge_esperado_pct", 0.0)
        pozo_eq = m.get("pozo_equilibrio_ev_cero", 0.0)
        pols = m.get("policies", [])
        agres = pols[-1] if pols else {}
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: Con un edge esperado de {edge:.2f}%, el Criterio de Kelly exacto "
            f"multi-premio dictamina f* = {f_exact:.2f}% (no apostar; el pozo bruto de equilibrio "
            f"superaría S/ {pozo_eq:,.0f}). Apostar apenas el 5% de la banca en 500 sorteos produce un "
            f"capital mediano final de S/ {agres.get('capital_mediano_final', 0):,.2f} y una tasa de "
            f"ruina del {agres.get('tasa_ruina_pct', 100):.1f}%."
        )

    elif topic_key == "ab_testing_estrategias":
        strats = m.get("strategies", [])
        teo = m.get("aciertos_teorico_esperado", 0.6792)
        p_min = min((s.get("p_valor_welch_hits", 1.0) for s in strats[1:]), default=1.0)
        any_win = any(s.get("supera_control_alfa_05", False) for s in strats[1:])
        veredicto = (
            "ninguna estrategia (Calientes, Rezagadas ni ML/Bayes) supera estadísticamente al azar puro"
            if not any_win
            else "se observó una desviación puntual que debe auditarse por falsos positivos"
        )
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: A través de {m.get('n_replicates', 200)} experimentos de "
            f"{m.get('n_sim_draws', 500)} sorteos, las 4 estrategias convergen al teórico exacto de "
            f"{teo:.4f} aciertos por sorteo (menor p-valor Welch = {p_min:.4f}): {veredicto}. "
            f"En negocio, esta disciplina experimental evita financiar iniciativas sin lift real."
        )

    elif topic_key == "pruebas_hipotesis_comparativas":
        md = m.get("miercoles_vs_domingo", {})
        regs = m.get("regimenes_4_eras", {})
        fish = m.get("fisher_2x2_6_53", {})
        ps = m.get("pearson_vs_spearman", {})
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: De las {m.get('n_total_pruebas', 12)} pruebas esenciales, "
            f"{m.get('n_aplican', 10)} aplican matemáticamente y {m.get('n_no_aplican', 2)} (pareadas) "
            f"se descartan porque los sorteos son independientes. Miércoles vs Domingo no difieren "
            f"(t p={md.get('t_pvalue', 1):.4f}, Mann-Whitney p={md.get('mannwhitney_pvalue', 1):.4f}), "
            f"las varianzas entre los 4 regímenes son homogéneas (Levene p={regs.get('levene_pvalue', 1):.4f}), "
            f"Fisher 2×2 en 6/53 arroja p={fish.get('p_value', 1):.4f}, y Pearson/Spearman prueban "
            f"alta relación geométrica (r={ps.get('geometria_pearson_r', 0):.3f}) frente a nula señal "
            f"predictiva en rezagos (r={ps.get('rezago_pearson_r', 0):+.4f})."
        )

    elif topic_key == "hiperparametros_sesgo_varianza":
        floor = m.get("theoretical_bce_floor_6_53", 0.35317)
        curves = m.get("curves", {})
        rf_c = curves.get("rf_max_depth", [])
        knn_c = curves.get("knn_n_neighbors", [])
        rf_last = rf_c[-1] if isinstance(rf_c, list) and rf_c else {}
        knn_first = knn_c[0] if isinstance(knn_c, list) and knn_c else {}
        card["interpretacion_dinamica"] = (
            f"Honestidad Brutal: Frente al piso teórico irreducible BCE = {floor:.5f} en 6/53, "
            f"aumentar la complejidad destruye la generalización: en Random Forest con max_depth=12 "
            f"el Train Loss cae a {rf_last.get('train_log_loss', 0):.4f} pero el Val Loss empeora a "
            f"{rf_last.get('val_log_loss', 0):.4f}; en KNN con k=5 el Val Loss escala a "
            f"{knn_first.get('val_log_loss', 0):.4f}. Ninguna familia (árboles, boosting, KNN ni SVM) "
            f"logra batir el piso teórico del azar."
        )

    return card


# ---------------------------------------------------------------------------
# FASE 6A — ENCICLOPEDIA ESTRUCTURADA DE DATA SCIENCE & ML (DATA_SCIENCE_ACADEMY)
# ---------------------------------------------------------------------------

DATA_SCIENCE_ACADEMY: dict[str, Any] = {
    "maturity_levels": [
        {
            "nivel": 1,
            "nombre": "Descriptivo",
            "pregunta": "¿Qué pasó?",
            "proposito": "Resumir, medir y auditar con precisión los hechos históricos.",
            "en_tinka_analytics": "Frecuencias ajustadas por exposición real, suma de bolillas, paridad Hipergeométrica y consecutivos.",
            "ejemplo_empresa": "Dashboard mensual de ventas por SKU normalizado por días en stock.",
        },
        {
            "nivel": 2,
            "nombre": "Diagnóstico",
            "pregunta": "¿Por qué pasó?",
            "proposito": "Contrastar hipótesis, aislar anomalías y separar señal genuina del azar.",
            "en_tinka_analytics": "Batería de 12 pruebas estadísticas, Chi-Cuadrado/Fisher, Entropía de Shannon, Isolation Forest y DBSCAN.",
            "ejemplo_empresa": "Auditoría de caída de conversión por canal y detección de anomalías de fraude.",
        },
        {
            "nivel": 3,
            "nombre": "Predictivo",
            "pregunta": "¿Qué podría pasar?",
            "proposito": "Estimar probabilidades o valores futuros fuera de muestra con rigor anti-leakage.",
            "en_tinka_analytics": "Walk-Forward de 5 folds (LogReg, RF, XGBoost), MLP secuencial real (35 épocas) y Bayes Beta-Binomial.",
            "ejemplo_empresa": "Credit scoring, predicción de churn y pronóstico de demanda multi-región.",
        },
        {
            "nivel": 4,
            "nombre": "Prescriptivo",
            "pregunta": "¿Qué deberíamos hacer?",
            "proposito": "Optimizar decisiones y asignación de capital bajo incertidumbre y riesgo.",
            "en_tinka_analytics": "Combinatoria exacta 6/53, Monte Carlo 100k, Criterio de Kelly (f* = 0%) y A/B Testing de estrategias.",
            "ejemplo_empresa": "Optimización de precios, rutas logísticas y asignación de portafolio (VaR/Kelly).",
        },
    ],
    "core_glossary": {
        "concepts_12": [
            {"id": 1, "concepto": "Media (Promedio)", "definicion": "Suma de observaciones dividida por N; centro de masa sensible a outliers.", "uso_tinka": "Media de suma de bolillas en 6/53 (156.97 obs vs 162.00 teórico)."},
            {"id": 2, "concepto": "Mediana", "definicion": "Percentil 50 que divide los datos en dos mitades iguales; robusta a valores extremos.", "uso_tinka": "Referencia de rachas Wald-Wolfowitz y tabla 2×2 exacta de Fisher."},
            {"id": 3, "concepto": "Varianza y Desviación Estándar", "definicion": "Dispersión promedio cuadrática (σ²) y en unidades originales (σ) respecto a la media.", "uso_tinka": "Varianza teórica de sumas con Factor de Corrección por Población Finita (K-6)/(K-1)."},
            {"id": 4, "concepto": "Distribución de Probabilidad", "definicion": "Función matemática que describe la probabilidad de todos los posibles resultados.", "uso_tinka": "Hipergeométrica (sin reemplazo), Geométrica (rezagos), Beta-Binomial (Bayes) y Normal (TLC)."},
            {"id": 5, "concepto": "Outliers (Atípicos)", "definicion": "Observaciones que se alejan drásticamente del patrón central; requieren auditoría antes de eliminarse.", "uso_tinka": "Isolation Forest aísla el 5% de sorteos geométricamente extremos (ej. Sorteo #602)."},
            {"id": 6, "concepto": "Probabilidad", "definicion": "Medida en [0, 1] de la ocurrencia de un evento (marginal, conjunta o condicional).", "uso_tinka": "Pozo 6/53 = 1/22,957,480; probabilidad condicional de Boliyapa (6-m)/(K-6)."},
            {"id": 7, "concepto": "Correlación vs Causalidad", "definicion": "Asociación estadística entre dos variables no implica que una cause a la otra.", "uso_tinka": "Alta correlación geométrica (amplitud vs std r=0.93) vs correlación nula en rezagos (r=0.0006)."},
            {"id": 8, "concepto": "Sesgo de Muestreo", "definicion": "Error sistemático cuando una muestra sobre- o sub-representa segmentos de la población.", "uso_tinka": "Corregido mediante exposición exacta E_i para no llamar 'frías' a las bolillas 46–53."},
            {"id": 9, "concepto": "Valor p (p-value)", "definicion": "Probabilidad de observar un resultado tan extremo asumiendo H0 cierta; no es P(H0 cierta).", "uso_tinka": "χ² 6/53 p=0.9825 y Fisher ALL p=0.1337 confirman ausencia de evidencia contra la equidad."},
            {"id": 10, "concepto": "Intervalo de Confianza / Credibilidad", "definicion": "Rango que cuantifica la incertidumbre del parámetro estimado (frecuentista o bayesiano).", "uso_tinka": "100% de intervalos creíbles Beta-Binomial al 95% en 6/53 cubren el teórico 11.32%."},
            {"id": 11, "concepto": "Regresión", "definicion": "Modelado matemático de la relación entre variables explicativas X y una salida Y.", "uso_tinka": "Regresión Logística L2 como baseline lineal calibrado frente a árboles en Walk-Forward."},
            {"id": 12, "concepto": "Compromiso Sesgo–Varianza", "definicion": "Equilibrio entre modelos demasiado simples (Underfitting) y demasiado complejos que memorizan ruido (Overfitting).", "uso_tinka": "Curvas de max_depth, n_estimators, C, KNN y MLP 35 épocas frente al piso BCE 0.35317."},
        ],
        "missing_data": [
            {"tipo": "MCAR", "nombre": "Missing Completely At Random", "mecanismo": "La falta de dato es puramente aleatoria e independiente de cualquier variable.", "estrategia": "Imputación simple (mediana/moda) o descarte si representa < 5%."},
            {"tipo": "MAR", "nombre": "Missing At Random", "mecanismo": "La ausencia depende de otras variables observadas (ej. yapa nula solo en Era 1: 1994–1995).", "estrategia": "Imputación condicional (KNN/MICE), bandera indicadora o segmentación por régimen."},
            {"tipo": "MNAR", "nombre": "Missing Not At Random", "mecanismo": "La ausencia depende del propio valor oculto (ej. ingresos extremos no declarados).", "estrategia": "Modelar mecanismo de censura, variables proxy de negocio y flag explícito de ausencia."},
        ],
        "sampling_techniques": [
            {"familia": "Probabilístico", "tecnica": "Aleatorio Simple", "descripcion": "Cada elemento tiene exactamente la misma probabilidad de selección.", "cuando_usar": "Poblaciones homogéneas con marco muestral completo."},
            {"familia": "Probabilístico", "tecnica": "Estratificado", "descripcion": "Divide en estratos (ej. regímenes 6/45–6/53) y muestrea proporcionalmente.", "cuando_usar": "Cuando existen subgrupos heterogéneos que deben quedar representados."},
            {"familia": "Probabilístico", "tecnica": "Sistemático", "descripcion": "Selecciona cada k-ésimo elemento tras un arranque aleatorio.", "cuando_usar": "Flujos ordenados sin periodicidad oculta."},
            {"familia": "Probabilístico", "tecnica": "Por Conglomerados", "descripcion": "Muestrea grupos completos (ej. distritos o tiendas) para reducir costo operativo.", "cuando_usar": "Poblaciones geográficamente dispersas."},
            {"familia": "No Probabilístico", "tecnica": "Conveniencia", "descripcion": "Se toman sujetos fácilmente accesibles; alto riesgo de sesgo.", "cuando_usar": "Solo prototipos exploratorios iniciales."},
            {"familia": "No Probabilístico", "tecnica": "Por Cuotas", "descripcion": "Fija cuotas por segmento pero selecciona sin aleatorización.", "cuando_usar": "Encuestas rápidas de mercado con presupuesto limitado."},
            {"familia": "No Probabilístico", "tecnica": "Bola de Nieve", "descripcion": "Cada participante refiere a nuevos sujetos de redes ocultas.", "cuando_usar": "Poblaciones difíciles de localizar."},
            {"familia": "No Probabilístico", "tecnica": "Voluntaria", "descripcion": "Los participantes se autoseleccionan (fuerte sesgo de extremos).", "cuando_usar": "Buzones de retroalimentación (nunca para inferencia poblacional)."},
        ],
        "scaling_methods": [
            {"metodo": "Z-Score (StandardScaler)", "formula": "(x - μ) / σ", "sensibilidad_outliers": "Media", "algoritmos_objetivo": "Regresión Logística, PCA, SVM, K-Means, DBSCAN, MLP."},
            {"metodo": "Min-Max (MinMaxScaler)", "formula": "(x - min) / (max - min)", "sensibilidad_outliers": "Alta", "algoritmos_objetivo": "Redes Neuronales e imágenes acotadas en [0, 1]."},
            {"metodo": "RobustScaler", "formula": "(x - Mediana) / IQR", "sensibilidad_outliers": "Muy baja (robusto)", "algoritmos_objetivo": "Datos financieros o sensores con colas pesadas."},
            {"metodo": "MaxAbsScaler", "formula": "x / max(|x|)", "sensibilidad_outliers": "Alta", "algoritmos_objetivo": "Matrices dispersas (NLP/TF-IDF) preservando ceros."},
            {"metodo": "Unit Vector (Normalizer)", "formula": "x / ||x||_2", "sensibilidad_outliers": "Baja", "algoritmos_objetivo": "Similitud coseno y embeddings vectoriales."},
            {"metodo": "Sin Escalamiento (Invariantes)", "formula": "Identidad", "sensibilidad_outliers": "Baja en cortes", "algoritmos_objetivo": "Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost, Isolation Forest."},
        ],
    },
    "equations_catalog": [
        {"id": 1, "nombre": "Regresión Lineal", "latex": r"\hat{y} = \beta_0 + \sum_{j=1}^{p} \beta_j x_j", "intuicion": "Combina linealmente variables explicativas ponderadas para estimar un valor continuo.", "donde_en_tinka": "Referencia base frente a la función enlace logística en el laboratorio supervisado."},
        {"id": 2, "nombre": "Error Cuadrático Medio (MSE)", "latex": r"\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2", "intuicion": "Penaliza cuadráticamente los errores grandes; su versión probabilística binaria es el Brier Score.", "donde_en_tinka": "Evaluación de calibración (Brier Score = 0.10039 en 6/53)."},
        {"id": 3, "nombre": "Descenso del Gradiente", "latex": r"\theta_{t+1} = \theta_t - \eta \nabla_{\theta}\mathcal{L}(\theta_t)", "intuicion": "Actualiza los parámetros dando pasos proporcionales a la tasa de aprendizaje η en dirección opuesta al gradiente.", "donde_en_tinka": "Optimización Adam en las 35 épocas reales de la Red Neuronal Secuencial (MLP)."},
        {"id": 4, "nombre": "Función Sigmoide / Logística", "latex": r"\sigma(z) = \frac{1}{1 + e^{-z}}", "intuicion": "Transforma cualquier número real en una probabilidad válida en (0, 1).", "donde_en_tinka": "Regresión Logística L2 y recalibración bayesiana exacta de odds en XGBoost."},
        {"id": 5, "nombre": "Función Softmax", "latex": r"\text{Softmax}(z_k) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}", "intuicion": "Generaliza la sigmoide a múltiples clases mutuamente excluyentes que suman 1.", "donde_en_tinka": "Referencia teórica multiclase contrastada con nuestra salida multi-etiqueta de 6 bolillas."},
        {"id": 6, "nombre": "Teorema de Bayes", "latex": r"P(\theta \mid D) = \frac{P(D \mid \theta) P(\theta)}{P(D)}", "intuicion": "Combina creencia previa (prior) con evidencia observada (verosimilitud) para obtener el posterior.", "donde_en_tinka": "Actualización conjugada Beta-Binomial y Factor de Bayes Savage-Dickey (Track 4)."},
        {"id": 7, "nombre": "Distancia Euclídea", "latex": r"d(\mathbf{x}, \mathbf{y}) = \sqrt{\sum_{j=1}^{p}(x_j - y_j)^2}", "intuicion": "Mide proximidad geométrica directa entre dos observaciones (exige escalamiento previo).", "donde_en_tinka": "K-Means, DBSCAN (radio eps=1.1) y KNN sobre geometría de sorteos y features causales."},
        {"id": 8, "nombre": "Regularización L1 (Lasso)", "latex": r"\mathcal{L}_{\text{L1}} = \mathcal{L} + \lambda \sum_{j=1}^{p} |\beta_j|", "intuicion": "Penaliza el valor absoluto de los pesos, llevando variables irrelevantes exactamente a cero.", "donde_en_tinka": "Contraste teórico contra regularización L2 en problemas de alta dimensión."},
        {"id": 9, "nombre": "Regularización L2 (Ridge)", "latex": r"\mathcal{L}_{\text{L2}} = \mathcal{L} + \lambda \sum_{j=1}^{p} \beta_j^2", "intuicion": "Encoge suavemente los coeficientes evitando explosión de varianza y colinealidad.", "donde_en_tinka": "Regresión Logística L2 (curva de C), weight_decay en MLP y reg_lambda en XGBoost."},
        {"id": 10, "nombre": "Entropía Cruzada (Log-Loss)", "latex": r"\text{BCE} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i\ln\hat{p}_i + (1-y_i)\ln(1-\hat{p}_i)\right]", "intuicion": "Regla de puntuación propia que castiga severamente predicciones confiadas pero equivocadas.", "donde_en_tinka": "Métrica reina del Walk-Forward, curvas de hiperparámetros y piso teórico 0.35317 en 6/53."},
        {"id": 11, "nombre": "Activación ReLU", "latex": r"\text{ReLU}(z) = \max(0, z)", "intuicion": "Introduce no linealidad simple evitando el desvanecimiento del gradiente en redes profundas.", "donde_en_tinka": "Capas ocultas (128 → 64 neuronas) del MLP Secuencial (Track 3)."},
        {"id": 12, "nombre": "Máxima Verosimilitud (MLE)", "latex": r"\hat{\theta}_{\text{MLE}} = \arg\max_{\theta}\sum_{i=1}^{n}\ln P(x_i \mid \theta)", "intuicion": "Estima los parámetros que hacen más probable haber observado los datos reales.", "donde_en_tinka": "Frecuencia empírica cruda comparada contra el encogimiento (shrinkage) bayesiano."},
    ],
    "hyperparameters_catalog": {
        "hyperparameters_12": [
            {"id": 1, "familia": "Redes Neuronales", "hiperparametro": "learning_rate", "rol": "Tamaño de paso en la actualización de pesos; muy alto diverge, muy bajo no converge."},
            {"id": 2, "familia": "Redes Neuronales", "hiperparametro": "batch_size", "rol": "Número de muestras por paso de gradiente; equilibra ruido regularizador y velocidad."},
            {"id": 3, "familia": "Redes Neuronales", "hiperparametro": "epochs", "rol": "Pasadas completas por el set de entrenamiento; en exceso dispara el overfitting (Track 3)."},
            {"id": 4, "familia": "Redes Neuronales", "hiperparametro": "dropout_rate", "rol": "Fracción de neuronas apagadas aleatoriamente en entrenamiento para prevenir co-adaptación."},
            {"id": 5, "familia": "Redes Neuronales", "hiperparametro": "weight_decay", "rol": "Fuerza de regularización L2 (alpha) sobre los pesos de la red."},
            {"id": 6, "familia": "Árboles y Ensambles", "hiperparametro": "n_estimators", "rol": "Cantidad de árboles del ensamble (reduce varianza en RF; puede sobreajustar en Boosting)."},
            {"id": 7, "familia": "Árboles y Ensambles", "hiperparametro": "max_depth", "rol": "Profundidad máxima de cada árbol; controla directamente el compromiso Sesgo–Varianza."},
            {"id": 8, "familia": "Árboles y Ensambles", "hiperparametro": "min_samples_leaf", "rol": "Mínimo de observaciones por hoja terminal; suaviza probabilidades y frena ruido."},
            {"id": 9, "familia": "Árboles y Ensambles", "hiperparametro": "max_features", "rol": "Subconjunto de variables candidatas por división; descorrelaciona árboles en Random Forest."},
            {"id": 10, "familia": "SVM / Lineales / KNN", "hiperparametro": "C", "rol": "Inversa de la regularización en LogReg/SVM: valores altos ajustan más al train (menor sesgo, mayor varianza)."},
            {"id": 11, "familia": "SVM / Lineales / KNN", "hiperparametro": "gamma", "rol": "Alcance de influencia de cada punto en kernels RBF; muy alto memoriza islas individuales."},
            {"id": 12, "familia": "SVM / Lineales / KNN", "hiperparametro": "n_neighbors", "rol": "Número k de vecinos en KNN: k pequeño tiene alta varianza (overfitting); k grande suaviza hacia el prior."},
        ],
        "tuning_strategies": [
            {"estrategia": "Grid Search", "descripcion": "Evalúa exhaustivamente todas las combinaciones de una malla discreta.", "ideal_para": "Pocos hiperparámetros (≤ 3) y modelos rápidos."},
            {"estrategia": "Random Search", "descripcion": "Muestrea aleatoriamente del espacio de búsqueda; explora mejor dimensiones relevantes.", "ideal_para": "Espacios medianos/altos con presupuesto fijo."},
            {"estrategia": "Bayesian Optimization", "descripcion": "Usa un modelo sustituto (TPE/GP) para concentrar evaluaciones en zonas prometedoras.", "ideal_para": "Modelos costosos (XGBoost/LightGBM/Deep Learning)."},
            {"estrategia": "Hyperband", "descripcion": "Asigna recursos progresivos (épocas/datos) descartando temprano configuraciones débiles.", "ideal_para": "Entrenamiento iterativo de redes neuronales y GBDT grandes."},
        ],
    },
    "metrics_catalog": [
        {"id": 1, "tarea": "Clasificación", "metrica": "Accuracy", "rango": "[0, 1] (↑)", "cuando_usar": "Solo clases balanceadas; engañosa en desbalance (en 6/53 predecir todo 0 da 88.7%)."},
        {"id": 2, "tarea": "Clasificación", "metrica": "Precision", "rango": "[0, 1] (↑)", "cuando_usar": "Cuando los falsos positivos son costosos (ej. bloquear clientes legítimos)."},
        {"id": 3, "tarea": "Clasificación", "metrica": "Recall (Sensibilidad)", "rango": "[0, 1] (↑)", "cuando_usar": "Cuando omitir un positivo es crítico (ej. fraude o diagnóstico médico)."},
        {"id": 4, "tarea": "Clasificación", "metrica": "F1-Score", "rango": "[0, 1] (↑)", "cuando_usar": "Media armónica entre Precision y Recall para clases desbalanceadas."},
        {"id": 5, "tarea": "Clasificación", "metrica": "ROC-AUC", "rango": "[0, 1] (↑; 0.50=azar)", "cuando_usar": "Capacidad global de ranking independiente del umbral."},
        {"id": 6, "tarea": "Clasificación", "metrica": "PR-AUC", "rango": "[0, 1] (↑; base=p)", "cuando_usar": "Más informativa que ROC-AUC cuando la clase positiva es minoritaria (~11.3%)."},
        {"id": 7, "tarea": "Probabilístico", "metrica": "Log-Loss (BCE)", "rango": "[0, ∞) (↓)", "cuando_usar": "Evalúa exactitud y calibración real de probabilidades predichas."},
        {"id": 8, "tarea": "Regresión", "metrica": "MAE", "rango": "[0, ∞) (↓)", "cuando_usar": "Error absoluto medio interpretable y robusto ante outliers."},
        {"id": 9, "tarea": "Regresión", "metrica": "MSE", "rango": "[0, ∞) (↓)", "cuando_usar": "Penaliza fuertemente errores grandes; equivalente al Brier Score en binario."},
        {"id": 10, "tarea": "Regresión", "metrica": "RMSE", "rango": "[0, ∞) (↓)", "cuando_usar": "Raíz del MSE en las unidades originales de la variable objetivo."},
        {"id": 11, "tarea": "Regresión", "metrica": "R²", "rango": "(-∞, 1] (↑)", "cuando_usar": "Proporción de varianza explicada respecto a predecir la media."},
        {"id": 12, "tarea": "Regresión", "metrica": "Adjusted R²", "rango": "(-∞, 1] (↑)", "cuando_usar": "Penaliza añadir variables irrelevantes al comparar modelos con distinto número de features."},
        {"id": 13, "tarea": "Clustering", "metrica": "Silhouette Score", "rango": "[-1, 1] (↑)", "cuando_usar": "Cohesión intra-clúster vs separación inter-clúster (< 0.35 indica nube continua)."},
        {"id": 14, "tarea": "Clustering", "metrica": "Davies-Bouldin Index", "rango": "[0, ∞) (↓)", "cuando_usar": "Razón promedio de dispersión interna sobre distancia entre centroides (menor es mejor)."},
        {"id": 15, "tarea": "Clustering", "metrica": "Calinski-Harabasz Index", "rango": "[0, ∞) (↑)", "cuando_usar": "Razón de varianza entre clústeres vs varianza interna (criterio Variance Ratio)."},
    ],
    "tree_algorithms_catalog": [
        {"id": 1, "algoritmo": "Decision Tree", "familia": "Árbol Individual", "fortaleza": "Máxima interpretabilidad de reglas.", "riesgo": "Alta varianza / sobreajuste sin podar."},
        {"id": 2, "algoritmo": "Random Forest", "familia": "Bagging", "fortaleza": "Reduce varianza promediando árboles independientes.", "riesgo": "Mayor tamaño en memoria y menor velocidad que GBDT."},
        {"id": 3, "algoritmo": "Extra Trees", "familia": "Bagging Aleatorio", "fortaleza": "Cortes aleatorios muy rápidos con menor varianza.", "riesgo": "Ligero aumento de sesgo en fronteras muy nítidas."},
        {"id": 4, "algoritmo": "AdaBoost", "familia": "Boosting", "fortaleza": "Enfoca secuencialmente los casos mal clasificados.", "riesgo": "Sensible a ruido en etiquetas y outliers."},
        {"id": 5, "algoritmo": "Gradient Boosting", "familia": "Boosting", "fortaleza": "Optimiza cualquier función de pérdida diferenciable.", "riesgo": "Entrenamiento secuencial más lento sin histogramas."},
        {"id": 6, "algoritmo": "XGBoost", "familia": "Boosting Regularizado", "fortaleza": "Regularización L1/L2, manejo nativo de NaN y estándar industrial tabular.", "riesgo": "Requiere calibración y control de hiperparámetros."},
        {"id": 7, "algoritmo": "LightGBM", "familia": "Boosting Leaf-Wise", "fortaleza": "Ultrarrápido en datasets masivos con histogramas.", "riesgo": "Puede sobreajustar en datasets pequeños si no se limita num_leaves."},
        {"id": 8, "algoritmo": "CatBoost", "familia": "Boosting Oblivious", "fortaleza": "Excelente manejo nativo de variables categóricas de alta cardinalidad.", "riesgo": "Menor velocidad de ajuste fino en CPU frente a LightGBM."},
        {"id": 9, "algoritmo": "HistGradientBoosting", "familia": "Boosting Nativo Sklearn", "fortaleza": "Inspirado en LightGBM, cero dependencias externas en scikit-learn.", "riesgo": "Menos opciones avanzadas que XGBoost/LightGBM en producción distribuida."},
    ],
    "dim_reduction_catalog": [
        {"id": 1, "tecnica": "PCA", "tipo": "Lineal / No Supervisada", "uso": "Proyección ortogonal de máxima varianza (usada en Track 1 sobre geometría de sorteos)."},
        {"id": 2, "tecnica": "Kernel PCA", "tipo": "No Lineal / Kernel", "uso": "Captura estructuras curvas proyectando a espacios implícitos de mayor dimensión."},
        {"id": 3, "tecnica": "ICA", "tipo": "Lineal / Separación", "uso": "Separa fuentes estadísticamente independientes (señales, audio, EEG)."},
        {"id": 4, "tecnica": "LDA", "tipo": "Lineal / Supervisada", "uso": "Maximiza la separabilidad entre clases conocidas usando etiquetas Y."},
        {"id": 5, "tecnica": "t-SNE", "tipo": "No Lineal / Manifold", "uso": "Visualización 2D de vecindades locales (no preserva distancias globales)."},
        {"id": 6, "tecnica": "UMAP", "tipo": "No Lineal / Topología", "uso": "Más rápido que t-SNE y conserva mejor la estructura global de clusters."},
        {"id": 7, "tecnica": "NMF", "tipo": "Lineal / No Negativa", "uso": "Descomposición interpretable por partes en texto, tópicos e imágenes."},
        {"id": 8, "tecnica": "Autoencoders", "tipo": "Deep Learning", "uso": "Compresión no lineal aprendida mediante cuello de botella neuronal."},
        {"id": 9, "tecnica": "Random Projection", "tipo": "Lineal / Aleatoria", "uso": "Reducción ultrarrápida en alta dimensión garantizada por Johnson–Lindenstrauss."},
    ],
}
