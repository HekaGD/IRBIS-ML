# Referencias · Clase 05

Las páginas siguientes corresponden a los números impresos de los ejemplares de la biblioteca del proyecto, no al número de página del visor PDF. Los apuntes, demostraciones y ejemplos son una elaboración didáctica original. Los libros completos no se incluyen en el repositorio.

## Fuente principal

Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Ejemplar del proyecto: borrador del 15 de enero de 2024 (como indica el pie de página). [Página del libro](https://mml-book.com/).

| Sección | Páginas impresas | Correspondencia en la clase |
|---|---|---|
| 2.1 Systems of Linear Equations | 19–21 | Sistemas lineales, interpretación de restricciones y matriz aumentada |
| 2.2 Matrices | 22–26 | Productos, inversa, transpuesta, notación Ax=b |
| 2.3 Solving Systems of Linear Equations | 27–35 | Solución particular y general; operaciones elementales; pivotes y eliminación |
| 2.4 Vector Spaces | 35–40 | Grupos, axiomas, subespacios |
| 2.5 Linear Independence | 40–44 | Combinaciones, independencia y redundancia |
| 2.6 Basis and Rank | 44–48 | Bases, dimensión, espacio fila/columna, rango y nulidad |
| 2.7 Linear Mappings; 2.7.3 Image and Kernel | 48–49, 58 y siguientes | Introducción a la aplicación matricial, imagen y núcleo; resto de 2.7 para Clase 06 |

En §2.3.4 el texto parte del supuesto de existencia de solución. Para columnas independientes y observaciones incompatibles, la fórmula de ecuaciones normales es una solución de mínimos cuadrados, no una solución exacta de Ax=b. La clase hace explícita esa distinción, y reserva el tratamiento geométrico completo para la unidad correspondiente. La prueba de rango–nulidad por variables libres y la prueba por extensión de base son desarrollos didácticos apoyados en las definiciones y propiedades de §§2.6–2.7.

## Fuente complementaria

Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*. Cambridge University Press. [Libro digital](https://d2l.ai/).

- §2.3, pp. 41–53: escalares, vectores y matrices, productos escalar, matriz-vector y matriz-matriz, normas. Especialmente §§2.3.8–2.3.11 (pp. 48–52). El libro emplea tensores de bibliotecas de DL; aquí se adapta la notación al NumPy y SymPy ya estudiados.
- La derivación de los sistemas de equilibrio de fuerzas, circuito de mallas, rigidez, observabilidad de parámetros y sensibilidad numérica, así como las actividades de evaluación, son ejemplos originales de esta clase. No se presentan como citas de los textos.

## Referencia técnica de consulta

- [NumPy: álgebra lineal](https://numpy.org/doc/stable/reference/routines.linalg.html): `solve`, `matrix_rank`, `lstsq`, `cond`.
- [SciPy: null_space](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.null_space.html): base numérica del núcleo.
- [SymPy: matrices](https://docs.sympy.org/latest/modules/matrices/matrices.html): `rref`, `rank`, `nullspace` y aritmética exacta.

Estos enlaces son documentación complementaria para consulta del estudiante; los ejercicios se verificaron ejecutando las bibliotecas instaladas. No requieren descargar nuevos libros ni instalar herramientas diferentes de las previstas en `requirements.txt` de IRBIS ML.

## Lectura activa

Después de leer §§2.3 y 2.6 de Deisenroth, reproduce un ejemplo de eliminación y escribe, sin mirar la teoría, qué permanece invariante bajo operaciones por filas. Al terminar §2.4, construye un contraejemplo de un conjunto que contenga cero pero no sea subespacio. Relaciona las columnas de una matriz de diseño con los conceptos de independencia y combinación lineal. Para la Clase 06 continúa con §2.7 y el capítulo 3.
