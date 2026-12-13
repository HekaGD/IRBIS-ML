# Plan de estudios completo

**72 semanas lectivas · 720 horas · 10 horas semanales · 6 módulos · 35 unidades.** Aproximadamente 18 meses en bloques de cuatro semanas. Las fechas son flexibles.

Cada semana: 3 h de teoría, 2 h de ejercicios matemáticos, 3 h de programación, 1 h de aplicación física y 1 h de evaluación. Evaluación sugerida: ejercicios 25 %, laboratorios 25 %, exámenes 20 %, proyectos 30 %. Meta 14/20. Los capítulos son lecturas selectivas orientativas; se precisarán al preparar cada clase.

## I. Fundamentos matemáticos y computacionales

120 horas · 12 semanas.

| Unidad | Semanas | Tema | Contenidos | Lectura orientativa | Práctica |
|---|---|---|---|---|---|
| 1 | 1–2 | Introducción a la IA y Python | IA, ML, DL, Python, entornos, funciones, estructuras y clases | Bhatia 1–2; Prince 1; Deisenroth 1 | Simular un proyectil |
| 2 | 3–4 | Computación científica y datos | NumPy, SciPy, Pandas, Matplotlib, tensores, broadcasting, datos faltantes, normalización, métodos numéricos | Zhang 2; Bhatia 3–4 | Analizar mediciones con ruido |
| 3 | 5–6 | Álgebra lineal | Espacios vectoriales, bases, proyecciones, autovalores, SVD | Deisenroth 2–4 | Modos normales de osciladores acoplados |
| 4 | 7–8 | Cálculo y optimización | Gradientes, Jacobiano, Hessiano, Taylor, Lagrange, convexidad, descenso del gradiente | Deisenroth 5, 7; Welch Labs | Implementar descenso del gradiente |
| 5 | 9–12 | Probabilidad e inferencia | Distribuciones, Bayes, esperanza, covarianza, TCL, MLE, MAP, intervalos, contrastes, entropía y KL | Deisenroth 6; Casella y Berger 1–5, 7–9; Ahn; Murphy | Ajuste e incertidumbre de un experimento |


## II. Machine Learning clásico

120 horas · 12 semanas.

| Unidad | Semanas | Tema | Contenidos | Lectura orientativa | Práctica |
|---|---|---|---|---|---|
| 6 | 13–14 | Regresión | Mínimos cuadrados, regresión simple, múltiple, polinomial | Bhatia; Bishop PRML 3; Deisenroth 9 | Estimar una constante elástica |
| 7 | 15–16 | Clasificación | Logística, Naive Bayes, KNN, LDA, QDA | Bhatia; Bishop PRML 4; ESL 4 | Clasificar señales |
| 8 | 17–18 | SVM y kernels | Hiperplanos, márgenes, SVM, funciones kernel | Schölkopf y Smola; Bishop PRML 6–7; Deisenroth 12 | Clasificar estados físicos |
| 9 | 19–20 | Árboles y ensambles | Árboles, bagging, random forest, boosting | Bhatia; ESL 9–10, 15–16 | Predicción no lineal |
| 10 | 21–22 | Aprendizaje no supervisado | K-means, DBSCAN, jerárquico, GMM, EM, PCA | Bishop PRML 9, 12; Deisenroth 10–11 | Explorar fases de Ising |
| 11 | 23–24 | Evaluación y selección | Separación de datos, métricas, L1/L2, validación cruzada, hiperparámetros | ESL 7; Bhatia; Bishop PRML | Comparar cuatro algoritmos |


## III. Deep Learning

120 horas · 12 semanas.

| Unidad | Semanas | Tema | Contenidos | Lectura orientativa | Práctica |
|---|---|---|---|---|---|
| 12 | 25–26 | Perceptrón y MLP | Activaciones, propagación hacia adelante, aproximación universal | Prince 2–4; Zhang 4–5; Welch Labs | Red multicapa |
| 13 | 27–28 | Entrenamiento y backpropagation | Pérdidas, SGD, Momentum, Adam, diferenciación automática | Prince 5–7; Zhang 2, 3, 12 | Red desde cero con NumPy |
| 14 | 29–30 | Generalización y optimización | Dropout, normalización, inicialización, early stopping, gradientes | Prince 8–9; Bishop DL | Experimentos de regularización |
| 15 | 31–32 | CNN | Convolución, padding, stride, pooling, arquitecturas, transferencia | Prince 10–11; Zhang 7–8 | Clasificar patrones de difracción |
| 16 | 33–34 | RNN y series temporales | RNN, LSTM, GRU, predicción temporal | Zhang 9–10; Bishop DL | Predicción de sistema dinámico |
| 17 | 35–36 | ResNet y GNN | Conexiones residuales, grafos, agregación, moléculas | Prince 11, 13; Zhang | Modelo de interacciones |


## IV. IA avanzada y generativa

120 horas · 12 semanas.

| Unidad | Semanas | Tema | Contenidos | Lectura orientativa | Práctica |
|---|---|---|---|---|---|
| 18 | 37–38 | Atención y Transformers | Embeddings, posición, Q/K/V, self-attention, multi-head, encoder-decoder | Prince 12; Zhang 11; Welch Labs | Implementar atención |
| 19 | 39–40 | LLM y aplicaciones | Tokenización, GPT/BERT, preentrenamiento, fine-tuning, RAG, agentes, modelos locales | Prince; Bishop DL; documentación complementaria | Asistente de documentos científicos |
| 20 | 41–42 | Autoencoders y modelos generativos | Latentes, VAE, GAN, flows, ELBO | Prince 14–17; Murphy | Reconstruir señales |
| 21 | 43–44 | Difusión | Procesos estocásticos, ruido, difusión inversa, score | Prince 18; Murphy; Welch Labs | Denoising |
| 22 | 45–46 | Aprendizaje por refuerzo | MDP, Bellman, Q-learning, DQN, políticas, introducción a algoritmos genéticos | Prince; Murphy; Zhang | Control de péndulo |
| 23 | 47–48 | ML probabilístico avanzado | Modelos gráficos, MCMC, Metropolis-Hastings, inferencia variacional, GP, incertidumbre, causalidad | Murphy; Bishop PRML 8, 10–11, 13 | Inferencia probabilística |


## V. Scientific Machine Learning

120 horas · 12 semanas.

| Unidad | Semanas | Tema | Contenidos | Lectura orientativa | Práctica |
|---|---|---|---|---|---|
| 24 | 49–50 | Física estadística y ML | Boltzmann, partición, modelos energéticos, máxima entropía, Ising, Monte Carlo | Rauf; Murphy | Transiciones de fase |
| 25 | 51–52 | PINNs | EDO, EDP, condiciones, autodiferenciación, residuo físico | Calin 1–3, 9 (selecciones) | PINN para oscilador |
| 26 | 53–54 | Sistemas dinámicos | Neural ODEs, redes lagrangianas y hamiltonianas, conservación | Calin 3–6, 15 (selecciones) | Integración y conservación |
| 27 | 55–56 | Ecuaciones de física matemática | Poisson, Laplace, calor, onda, Schrödinger, Hamilton-Jacobi | Calin 2, 7–9 (selecciones) | Comparar PINN con método numérico |
| 28 | 57–58 | Problemas inversos | Identificación, reconstrucción de campos, regularización, leyes físicas | Calin 10–14 (selecciones) | Inferir parámetros físicos |
| 29 | 59–60 | Aplicaciones científicas avanzadas | Anomalías, GP, optimización bayesiana, gemelos digitales, materiales, cuántica | Calin; Rauf; Murphy | Cuantificar incertidumbre |


## VI. Ingeniería de IA e investigación

120 horas · 12 semanas.

| Unidad | Semanas | Tema | Contenidos | Lectura orientativa | Práctica |
|---|---|---|---|---|---|
| 30 | 61–62 | Arquitectura de ML Systems | Datos, ciclo de vida, CPU/GPU, memoria y aceleradores | Reddi I–II | Perfil de recursos |
| 31 | 63–64 | Optimización computacional | CUDA, precisión mixta, cuantización, poda, destilación, benchmarking | Reddi I–II | Medir rendimiento |
| 32 | 65–66 | Despliegue | APIs, Docker, Edge AI, TinyML, inferencia local | Reddi I–II; documentación | Desplegar modelo |
| 33 | 67–68 | MLOps e IA responsable | Versiones, tracking, monitoreo, seguridad, reproducibilidad | Reddi I–II | Pipeline reproducible |
| 34 | 69–70 | Metodología de investigación | Literatura, hipótesis, diseño experimental, validación | Rauf; bibliografía metodológica | Protocolo científico |
| 35 | 71–72 | Proyecto científico final | Integración, comparación, incertidumbre, informe y presentación | Bibliografía según problema | Proyecto de investigación |

