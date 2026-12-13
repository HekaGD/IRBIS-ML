# Referencias · Clase 03

Las páginas indicadas son las impresas en los textos, excepto cuando se indica explícitamente la página del archivo PDF. Se consultaron las copias disponibles en IRBIS ML.

| Fuente | Lectura | Aporte |
|---|---|---|
| Zhang, A., Lipton, Z. C., Li, M., y Smola, A. J. (2023). *Dive into Deep Learning*. Cambridge University Press. | Cap. 2, §2.1, pp. 30–38 (PDF 71–79); §2.3, pp. 41–53 (PDF 82–94). | Manipulación de datos, indexing, slicing, broadcasting, memoria, aritmética tensorial, reducciones y normas. |
| Deisenroth, M. P., Faisal, A. A., y Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. | §2.2, pp. 22–24 (PDF 28–30), §§3.1–3.3, pp. 71–75 (PDF 77–81, selección). | Multiplicación y transposición de matrices, definición de norma, productos internos y distancias. |
| Ananthaswamy, A. (2024). *Why Machines Learn: The Elegant Math Behind Modern AI*. | Cap. 2, *We Are All Just Numbers Here…*, PDF pp. 35–48 (selección). | Interpretación geométrica de escalares, vectores, proyecciones y producto escalar; conexión con el perceptrón. |

Lectura opcional: Zhang §2.6 (probabilidad) para anticipar el tratamiento de la aleatoriedad, que se desarrollará formalmente en Unidad 5. Repasa Bhatia cap. 2 de la clase anterior.

## Documentación de implementación

- [NumPy: fundamentos](https://numpy.org/doc/stable/user/basics.html)
- [NumPy: broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [NumPy: copias y vistas](https://numpy.org/doc/stable/user/basics.copies.html)
- [NumPy: random Generator](https://numpy.org/doc/stable/reference/random/generator.html)
- [NumPy: álgebra lineal](https://numpy.org/doc/stable/reference/routines.linalg.html)

El capítulo de Zhang de la edición consultada utiliza PyTorch; esta lección adapta las operaciones al API de NumPy. Las derivaciones de energía y gravedad, los ejercicios, benchmarks y conjuntos sintéticos son elaboraciones didácticas originales. Las referencias de API se ofrecen como consulta adicional; no se reproducen capítulos de los libros ni se adjuntan PDF protegidos. Los datos sintéticos no deben presentarse como resultados experimentales.

## Ruta de lectura de la edición extendida

1. Zhang §§2.1.1–2.1.6: creación, slicing, operaciones, broadcasting y memoria. Contrasta el código PyTorch del texto con la implementación NumPy de la clase.
2. Zhang §§2.3.1–2.3.11: escalares, vectores, matrices, arreglos, reducciones, productos y normas. Haz los cálculos de forma antes de ejecutar las celdas.
3. Deisenroth §2.2 y §§3.1–3.3: convenciones matriciales, normas, producto interno y distancia.
4. Ananthaswamy cap. 2, PDF pp. 35–48: intuición del producto escalar y conexión con el perceptrón.

Las ampliaciones sobre IEEE 754, strides, estabilidad de la resta de raíces, proyección, centro de masa, Monte Carlo, forma cuadrática de la pérdida y cómputo por bloques son desarrollos originales del curso. La deducción estadística presupone ruido independiente, media cero y varianza constante; no sustituye la inferencia formal de la Unidad 5.
