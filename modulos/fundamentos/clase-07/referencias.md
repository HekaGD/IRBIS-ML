# Referencias y lecturas · Clase 07

Las páginas de esta guía corresponden a los ejemplares del Proyecto IRBIS ML. No se incluyen copias de los libros en el repositorio. La exposición, ejemplos, demostraciones reconstruidas y programas de los cuadernos son material didáctico original.

## Fuente principal

Deisenroth, M. P., Faisal, A. A., y Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Ejemplar suministrado: borrador fechado 2024-01-15. [Sitio del libro](https://mml-book.com/).

| Sección | Páginas impresas | Páginas PDF (base 1) | Uso en esta clase |
|---|---:|---:|---|
| 4.1 Determinant and Trace | 99–105 | 105–111 | Determinante, traza, polinomio característico |
| 4.2 Eigenvalues and Eigenvectors | 105–112 | 111–118 | Autoespacios, multiplicidades, independencia, simetría, teorema espectral |
| 4.4 Eigendecomposition and Diagonalization | 115–119 | 121–125 | Cambio de base y potencias |
| 10.1–10.2 (inicio) | 318–324 | 324–330 | Covarianza y máxima varianza en PCA |

Lectura recomendada: comienza por 4.1 y 4.2; después del teorema espectral lee 4.4; revisa 10.2 tras el laboratorio F. Convenciones: aquí se usa el polinomio mónico det(tI−A) en vez de det(A−tI), y la covarianza muestral divide por N−1 en vez de N. Se distinguen autovalores sobre los reales y los complejos. La prueba variacional del teorema espectral y la del problema generalizado se reconstruyen para el curso.

## Complemento de física matemática

Calin, O. (2026). *Deep Learning Methods of Mathematical Physics. Volume I: Direct and Inverse Problems*. World Scientific. ISBN 978-981-98-2723-7.

| Sección | Páginas impresas | Páginas PDF | Uso |
|---|---:|---:|---|
| 2.10 Dirichlet Eigenvalue Problem | 91–94 | 110–113 | Problema diferencial propio, valores analíticos y condiciones de frontera |
| 4.1 The Harmonic Oscillator | 154–155 | 173–174 | Lagrangiano y oscilador de un grado de libertad |

Calin utiliza redes neuronales para aproximar soluciones de problemas físicos. En esta clase no reproducimos ese entrenamiento: establecemos referencias analíticas y discretas mediante álgebra lineal. La cadena de masas, el problema generalizado de masas desiguales, la evolución cuántica de dos niveles, la iteración de potencia y la sensibilidad de autovectores son ampliaciones didácticas propias. El desarrollo de PCA es introductorio; SVD y el tratamiento completo de reducción dimensional se reservan para clases posteriores.

## Trabajo de lectura

1. Reconstruye el argumento de independencia de autovectores de distintos autovalores sin consultar notas.
2. Compara la convención del polinomio de MML con la de esta clase.
3. Escribe cómo las condiciones de frontera de Calin eliminan el modo constante de Dirichlet.
4. Explica por qué la métrica de masa debe aparecer en el problema generalizado, utilizando las demostraciones de la [teoría](teoria.md).

Vuelve a [laboratorio](laboratorio.ipynb) y [ejercicios](ejercicios.ipynb) para comprobar tus resultados.
