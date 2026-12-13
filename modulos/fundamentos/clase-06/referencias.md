# Referencias · Clase 06

## Fuente principal

Deisenroth, M. P., Faisal, A. A., y Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. El ejemplar del proyecto es el borrador fechado 2024-01-15; las páginas de la tabla son las impresas en el libro (en el archivo del proyecto, sumar 6 para obtener la página física del PDF, contando desde 1). [Sitio del libro](https://mml-book.com/).

| Lectura | Páginas impresas | Relación con la clase |
|---|---:|---|
| §2.7 Linear Mappings | 48–60 | Linealidad, inyectividad, representación y cambios de base |
| §2.8 Affine Spaces | 61–63 | Espacios y aplicaciones afines |
| §3.1 Norms | 71–72 | Propiedades de normas |
| §3.2 Inner Products | 72–75 | Producto interno y matrices definidas positivas |
| §3.3 Lengths and Distances | 75–76 | Norma inducida y distancias |
| §3.4 Angles and Orthogonality | 76–78 | Ángulos, ortogonalidad y matrices ortogonales |
| §§3.5–3.6 | 78–80 | Bases ortonormales y complemento ortogonal |
| §3.7 Inner Product of Functions | 80–81 | Geometría funcional |
| §3.8 Orthogonal Projections | 81–91 | Proyección sobre rectas, subespacios, Gram–Schmidt y espacios afines |
| §3.9 Rotations | 91–94 | Rotaciones en dos y tres dimensiones |

Lee los ejercicios de los capítulos 2 y 3 del libro como práctica adicional, no como sustituto de la evaluación de IRBIS ML. El capítulo 4 se reservará principalmente para las clases 07–08.

## Fuente complementaria

Zhang, A., Lipton, Z. C., Li, M., y Smola, A. J. (2023). *Dive into Deep Learning*. Cambridge University Press. §§2.3.8–2.3.11, pp. 48–52 impresas (PDF del proyecto: pp. 89–93). Productos escalares, matriz-vector, matriz-matriz y normas. [Libro en línea](https://d2l.ai/). El texto usa tensores de bibliotecas de deep learning; las implementaciones de esta clase usan NumPy y son adaptaciones propias.

## Ampliaciones didácticas

Las demostraciones reconstruidas de Cauchy–Schwarz, la norma inducida y Gram–Schmidt se apoyan en las definiciones de MML. Los ejemplos de energía cinética, trabajo, marco de referencia, señal sintética, métrica de masas, caída libre, el algoritmo MGS, el análisis de estabilidad y la evaluación son desarrollos originales para IRBIS ML. QR y mínimos cuadrados se introducen aquí desde la proyección geométrica; el tratamiento espectral y de inferencia se desarrollará más adelante. La afirmación sobre el condicionamiento de la matriz de Gram queda anticipada, con demostración mediante valores singulares en la clase de SVD. Las mediciones no representan experimentos reales.

Documentación técnica complementaria para consultar al ejecutar (no se requiere internet para los notebooks): [NumPy linear algebra](https://numpy.org/doc/stable/reference/routines.linalg.html), [SciPy solve_triangular](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_triangular.html), [Matplotlib](https://matplotlib.org/stable/). Los PDFs de los libros permanecen en el proyecto privado y no se distribuyen en el paquete.
