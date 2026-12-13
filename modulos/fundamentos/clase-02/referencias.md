# Referencias de la Clase 02

Edición universitaria extendida. Las lecturas se refieren a los PDF que forman la biblioteca privada de IRBIS ML. No se incluyen copias de los libros en este repositorio.

## Texto principal

Bhatia, P. (2025). *Machine Learning with Python: Principles and Practical Techniques*. Cambridge University Press. Capítulo 2, Introduction to Python, pp. impresas 53–124 (páginas 116–187 del PDF, contando desde 1).

| Sección | Contenido de Bhatia | Aplicación en esta clase |
|---|---|---|
| §§2.1–2.4 | Características, historia, instalación y primer programa | Entorno científico existente, modo script e interactivo |
| §§2.5–2.9 | Identificadores, palabras reservadas, indentación, comentarios, variables | Sintaxis y actualización de parámetros |
| §§2.10–2.12 | Tipos, números y cadenas | Constantes, complejos, conversiones y formato |
| §§2.13–2.17 | Listas, tuplas, diccionarios, conjuntos | Datos y metadatos de experimentos |
| §§2.18–2.19 | Condicionales y bucles | Clasificación física y evaluación repetida |
| §2.20, pp. 110–114 | Funciones, argumentos, retorno, pass y recursión | Funciones físicas y factorial |
| pp. 115–124 | Repaso y preguntas | Consolidación de conceptos |

## Fuentes complementarias

- Zhang, A., Lipton, Z. C., Li, M. y Smola, A. J. (2023). *Dive into Deep Learning*. Cambridge University Press. §2.1, pp. 30–38 (PDF 71–79); §2.3, pp. 41–53 (PDF 82–94); §2.4.2, pp. 56–58 (PDF 97–99). Arreglos, indexación, operaciones, productos y visualización. Los ejemplos del libro utilizan tensores de PyTorch; aquí se adaptan los conceptos a NumPy.
- Deisenroth, M. P., Faisal, A. A. y Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Cap. 1, pp. 11–16; §2.2, pp. 22–24. Relación datos–modelo–aprendizaje y matrices. [Sitio del libro](https://mml-book.com/).
- Ahn, H. (2019). *Probability and Statistics for Science and Engineering with Examples in R*, 2.ª ed. Cognella. Cap. 1, §§2–3, pp. 11–27: media, varianza y desviación estándar. Las fórmulas se implementan en Python, no R; el ejemplo de péndulo es original.
- Ananthaswamy, A. (2024). *Why Machines Learn: The Elegant Math Behind Modern AI*. Dutton. Cap. 2, We Are All Just Numbers Here…, selección de páginas 35–48 del PDF. Motivación geométrica para escalares y vectores.

## Documentación de apoyo

La configuración conserva el entorno elegido para IRBIS ML, no depende de que sea la versión más reciente del software. Consulta la [guía del curso](../../../guia.md) y la documentación oficial si necesitas diagnosticar una instalación:

- [Python en Windows](https://docs.python.org/3/using/windows.html), [venv](https://docs.python.org/3/library/venv.html), [tutorial de Python](https://docs.python.org/3/tutorial/).
- [VS Code para Python](https://code.visualstudio.com/docs/python/python-tutorial) y [Jupyter](https://jupyter.org/).
- [NumPy](https://numpy.org/doc/stable/), [Matplotlib](https://matplotlib.org/stable/) y [scikit-learn](https://scikit-learn.org/stable/).

## Alcance y autoría

La secuencia de sintaxis y estructuras está fundamentada en Bhatia. Los problemas físicos, deducciones, comparaciones, código, pruebas, excepciones, orientación a objetos, discusión de redondeo y laboratorios son ampliaciones didácticas originales. Las observaciones de Hooke y péndulo son sintéticas, no mediciones reales. Los modelos de proyectil, oscilador y pozo infinito son idealizaciones con los supuestos indicados. No se reproducen figuras ni ejercicios literales de los libros. Las salidas de los notebooks ejecutados proceden de los códigos incluidos; los ejercicios se dejaron sin ejecutar para permitir el trabajo del estudiante.
