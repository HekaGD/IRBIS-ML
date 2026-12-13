# Clase 11 · Referencias y lecturas

## Lecturas principales (ejemplares del proyecto)

1. Deisenroth, M. P., Faisal, A. A. y Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Ejemplar del proyecto: borrador del 15-01-2024. Capítulo 7, *Continuous Optimization* (pp. 225–247 aproximadamente).
   - §7.1, pp. 227–232: descenso del gradiente, elección del paso, Momentum y gradiente estocástico.
   - §§7.3, pp. 236–238: conjuntos y funciones convexas, criterio de primer y segundo orden.
   - §7.4: panorama de métodos de optimización y métodos de segundo orden.
   - Lectura previa: capítulo 5 (derivadas) y capítulo 4 (espectro de matrices).
   - Sitio del libro: https://mml-book.com/
2. Zhang, A., Lipton, Z. C., Li, M. y Smola, A. J. (2023). *Dive into Deep Learning*. Cambridge University Press. Ejemplar del proyecto con fecha de creación 2024-02-12.
   - §12.2, pp. 474–481: convexidad y propiedades.
   - §12.3, pp. 482–492: descenso unidimensional y multivariable, método de Newton y precondicionamiento.
   - §12.4, pp. 493–499: SGD y tasas de aprendizaje.
   - §12.5, pp. 500–509: descenso estocástico por minilotes.
   - §12.6, pp. 510 en adelante: Momentum y promedios de gradientes.
   - Sitio del libro: https://d2l.ai/
3. Prince, S. J. D. (2023). *Understanding Deep Learning*. MIT Press. Ejemplar del proyecto: borrador del 23-10-2023.
   - §§6.1–6.3, pp. 77–88: descenso del gradiente, ejemplos de pérdidas, SGD, Momentum y breve introducción a Nesterov (esta última se retomará en Clase 12).
   - Sitio del libro: https://udlbook.github.io/udlbook/

Las páginas son las impresas en los libros, no los índices de página del visor PDF. Se consultaron directamente los capítulos relevantes. El curso emplea gradientes columna, pérdida media y Momentum no normalizado; algunas fuentes emplean gradientes fila, pérdidas sumadas o Momentum normalizado. Las diferencias se explican en teoría.

## Alcance de las ampliaciones didácticas

Las pruebas del lema de descenso y las cotas de convergencia, la demostración espectral de heavy-ball, la derivación de la varianza estacionaria en el modelo aditivo, los ejemplos numéricos y las aplicaciones mecánicas y térmicas son desarrollos originales para este curso. No se atribuyen literalmente a las secciones citadas. La regularización, restricciones y métodos adaptativos se desarrollarán en Clase 12. Los datos de los notebooks son sintéticos; no son resultados de experimentos reales ni se han tomado de los libros.

Regresa a [Teoría](teoria.md), [Laboratorio](laboratorio.ipynb), [Ejercicios](ejercicios.ipynb), [Soluciones](soluciones.ipynb) o [Evaluación](evaluacion.md).
