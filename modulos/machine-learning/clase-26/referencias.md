# Referencias — Clase 26

## Fuentes principales del proyecto consultadas

- Deisenroth, M. P., Faisal, A. A. y Ong, C. S. (2020; versión PDF del proyecto con copyright 2024). *Mathematics for Machine Learning*. Cambridge University Press. Capítulo 12, §§12.1–12.3 (pp. impresas 372–387; páginas PDF 378–393): hiperplanos, concepto de margen, formulación primal, pérdida hinge, dual y envolventes convexas. La sección 12.4 se reserva para la clase siguiente.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. §7.1, pp. 326–331 (PDF 344–349), y §7.1.1 a partir de p. 331: clasificadores de margen máximo y clases superpuestas. Secciones 7.1.2–7.1.3 para la continuación sobre comparación con logística y multiclase.

## Lecturas complementarias orientativas

- Schölkopf, B. y Smola, A. J. (2002). *Learning with Kernels*. MIT Press. Capítulo 7, §§7.1–7.3 (pp. 189–199) y §7.5 (pp. 204–210), localizados mediante el índice del PDF del proyecto. Lectura complementaria para ampliar los hiperplanos óptimos y margen suave.
- Repaso de las clases 6, 11, 12, 15, 20, 23 y 25 del curso: proyecciones, convexidad, dualidad, incertidumbre, funciones de pérdida, clasificación y geometría de distancias.

## Alcance y reproducibilidad

La exposición, los ejemplos numéricos, el certificado computacional, las simulaciones de instrumentación y la validación por grupos son desarrollos didácticos originales. El método SMO se introduce conceptualmente, no se implementa un solver de producción ni se prueba su convergencia general. Los experimentos usan NumPy, SciPy, Matplotlib y Scikit-learn; se ejecutan sin datos externos con semillas fijas. El laboratorio E compara una línea base sin escalar con C fijo pequeño y un pipeline escalado con C seleccionado; no aísla exclusivamente el efecto del escalado. Las cifras de prueba no se usan para seleccionar C. No hay datos experimentales reales.
