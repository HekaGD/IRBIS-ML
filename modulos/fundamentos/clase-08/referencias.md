# Referencias y lecturas · Clase 08

Las páginas corresponden a los ejemplares del Proyecto IRBIS ML. El material didáctico es una exposición original, no una reproducción de los libros.

## Fuente principal

Deisenroth, M. P., Faisal, A. A., y Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Ejemplar del proyecto: borrador fechado 2024-01-15. [Sitio del libro](https://mml-book.com/).

| Sección | Páginas impresas | Páginas PDF (base 1) | Contenido |
|---|---:|---:|---|
| 4.3 Cholesky Decomposition | 114–115 | 120–121 | Factor triangular SPD y recurrencias |
| 4.5 Singular Value Decomposition | 119–128 | 125–134 | SVD, geometría, relación con espectro, construcción |
| 4.6 Matrix Approximation | 129–132 | 135–138 | Rango bajo, normas y teorema de Eckart–Young |
| 4.7 Matrix Phylogeny (inicio) | 133 | 139 | Relaciones entre factorizaciones |
| 10.4 Eigenvector Computation and Low-Rank Approximations | 333–334 | 339–340 | PCA a través de SVD |

Las demostraciones de Cholesky por complemento de Schur, existencia de SVD, pseudoinversa y versión Frobenius de Eckart–Young–Mirsky se reconstruyen como ampliaciones originales. Para PCA el libro emplea observaciones centradas por columnas en una matriz D×N y normalización 1/N; en esta clase las observaciones son filas y se usa la covarianza muestral 1/(N−1). Los ejes principales y fracciones de varianza no cambian por esa elección del denominador.

## Complemento de física matemática

Calin, O. (2026). *Deep Learning Methods of Mathematical Physics. Volume I: Direct and Inverse Problems*. World Scientific. Introducción, descripción de la Parte III, p. viii (PDF p. 9). Presenta la motivación de problemas inversos, falta de unicidad y sensibilidad ante perturbaciones. El libro se utilizará en profundidad en Scientific ML.

La pseudoinversa de Moore–Penrose, el filtro de Tikhonov, las fórmulas de propagación de ruido, la imagen térmica simulada y el modelo de sensor discreto se desarrollan aquí como extensiones matemáticas y físicas propias. No se afirma que estos experimentos aparezcan en Calin. No se usan datos reales ni se incluyen copias de libros en el ZIP.

## Lectura activa

1. Lee §4.3 y deriva las recurrencias de Cholesky sin mirar el ejemplo.
2. Lee §4.5 y dibuja las tres etapas de SVD para una matriz rectangular. Comprueba las dimensiones de cada factor.
3. Tras §4.6, reconstruye el argumento por intersección de subespacios de la norma espectral y el argumento por proyecciones de Frobenius.
4. Compara §10.4 con la convención de filas y el denominador N−1 de nuestra clase.
5. Lee la motivación de Calin y explica qué hipótesis adicionales introduce cada regularizador.

Consulta [teoría](teoria.md), [laboratorio](laboratorio.ipynb) y [ejercicios](ejercicios.ipynb).
