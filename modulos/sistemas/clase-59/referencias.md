# Clase 59 — Referencias y reproducibilidad

## Lecturas directas de la biblioteca

- Ovidiu Calin, *Deep Learning Methods of Mathematical Physics, Volume I: Direct and Inverse Problems*, §12.1, pp. impresas 371–373 (PDF 390–392). Introduce la ley de enfriamiento de Newton, la estimación del coeficiente por solución cerrada y alternativas neuronales con restricciones suaves y duras. El modelo cuadrático, las redes residuales y el protocolo completo de esta clase son ampliaciones propias, no reproducciones del libro.
- Ijaz A. Rauf, *Physics of Data Science and Machine Learning* (2021), §5.1, pp. 90–93 (PDF 107–110), incertidumbre, exactitud y precisión instrumental; §5.4, pp. 102–103 (PDF 119–120), motivación del diseño experimental multivariable. Se consultaron directamente los pasajes indicados.
- Vijay Janapa Reddi, *Introduction to Machine Learning Systems*, vol. I, prefacio, pp. xx–xxii (PDF 21–23): diseño cuantitativo de sistemas, benchmarking, despliegue y operaciones como etapas relacionadas. Lectura de integración, no fuente de las cifras medidas.

Las demostraciones de la EDO cuadrática, sensibilidad, conformal por rangos, bootstrap por grupos, contrato de inferencia y CUSUM son desarrollos didácticos propios. Se recuperan además las clases 35, 49, 50, 52, 53, 54–58 del curso. No se realizó una revisión sistemática de literatura ni se utilizaron datos físicos reales. No se presenta la banda conformal como resultado tomado de las fuentes anteriores.

## Reproducibilidad

Python 3, NumPy, SciPy, Matplotlib, scikit-learn y threadpoolctl. Semillas 59 (datos y una red), 60 y 61 (inicializaciones), 590 (bootstrap), 591 (monitoreo). El entrenamiento usa L-BFGS en CPU, con un hilo BLAS; los tiempos son dependientes del entorno. Los grupos de calibración y prueba son independientes del ajuste, y el conjunto OOD es un diagnóstico separado. Los resultados de referencia están guardados en el cuaderno. No se requiere descargar datos ni usar servicios externos. La ejecución de las soluciones utiliza cálculos separados, no altera los resultados del laboratorio.
