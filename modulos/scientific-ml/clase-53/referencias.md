# Clase 53 — Referencias

## Biblioteca de IRBIS ML: lecturas verificadas

Kevin P. Murphy, *Probabilistic Machine Learning: Advanced Topics* (MIT Press, 2023). En esta versión, página PDF = página impresa + 33.

| Sección | Impresas | PDF | Uso |
|---|---|---|---|
| §§18.1–18.2 (selección) | 673–675 | 706–708 | GP, covarianza, incertidumbre |
| §18.3 (selección) | 686–688 | 719–721 | Condicionamiento y regresión con ruido |
| §§6.6.1, 6.6.3 (selección) | 292, 295–297 | 325, 328–330 | Optimización secuencial y adquisición |
| §§8.2.2–8.2.2.5 (selección) | 359–363 | 392–396 | Filtrado gaussiano, ganancia y condicionamiento |

Ijaz A. Rauf, *Physics of Data Science and Machine Learning* (CRC Press, 2022 según portada legal del PDF; el nombre del archivo contiene 2021). Página PDF = impresa + 17.

| Sección | Impresas | PDF | Uso |
|---|---|---|---|
| §5.1 | 90–93 | 107–110 | Análisis de mediciones y errores |
| §3.1.3 | 45–47 | 62–64 | Operadores, estados y energía cuántica |
| §5.4 (inicio) | 101–102 | 118–119 | Diseño experimental y optimización de condiciones |

Ovidiu Calin, *Deep Learning Methods of Mathematical Physics, Volume I: Direct and Inverse Problems* (World Scientific, 2026). Página PDF = impresa + 19. §16.4, pp. 507–509 (PDF 526–528): fusión GPS–INS, ruido y regularidad de trayectorias. Se utiliza la motivación de fusión; el laboratorio D es una adaptación original térmica, no una reproducción de la red del libro.

## Ampliaciones didácticas propias

La propagación por Jacobiano, prueba de calibración, detector de Mahalanobis, diagnóstico NIS, prototipo de gemelo digital, potencial Lennard–Jones, simetrías de fuerzas y Rayleigh–Ritz se desarrollan aquí a partir de fundamentos físicos y matemáticos. No se atribuyen los ejemplos o códigos a los libros. La mención de GNN equivariantes y variational Monte Carlo es una introducción conceptual, no una implementación de un modelo interatómico real o de una red cuántica. No se afirma haber consultado literatura reciente fuera de la biblioteca.

## Reproducibilidad

Laboratorios A–F ejecutados con NumPy, SciPy, scikit-learn y Matplotlib, CPU, semilla 53, sin datos externos. A incluye 1500 ensayos independientes bajo un GP correctamente especificado; B usa 20 inicializaciones compartidas; C separa ajuste, calibración y prueba; D usa una sola serie temporal sintética; E aprende coeficientes de una base física conocida; F optimiza una base finita (no red neuronal). Las bandas GP y Kalman son puntuales y dependen de las hipótesis del modelo. Las figuras se exportan por el propio cuaderno.
