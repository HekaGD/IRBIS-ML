# Clase 04 · Referencias y guía de lectura

Las lecturas principales proceden de los PDF del proyecto IRBIS ML. Las páginas impresas se distinguen de las páginas físicas del PDF (numeración desde 1). Los PDF originales no forman parte de este repositorio.

## Lecturas obligatorias

| Fuente | Apartado | Páginas impresas | PDF | Uso |
|---|---|---:|---:|---|
| Parteek Bhatia, *Machine Learning with Python: Principles and Practical Techniques*, Cambridge University Press (2025) | Cap. 3, §§3.1, 3.2.1–3.2.4, 3.3 | 125–151 | 188–214 | Calidad, limpieza, integración, transformación, reducción y categorías |
| Bhatia | Cap. 4, §§4.1–4.6 | 155–182 | 218–245 | Implementación, importación, faltantes, one-hot, división y escalamiento |
| Aston Zhang, Zachary C. Lipton, Mu Li y Alexander J. Smola, *Dive into Deep Learning*, Cambridge University Press (2023) | §2.2, especialmente §§2.2.2–2.2.4 | 38–41 | 79–82 | CSV, entradas y objetivos, imputación, dummies y tensores |
| Zhang et al. | §2.4.2 | 56–58 | 97–99 | Funciones de visualización con Matplotlib |

Los capítulos 3 y 4 de Bhatia fueron consultados en las páginas PDF 188–217 y 218–249, respectivamente. Los pasajes de Zhang sobre preparación y visualización se consultaron directamente. El capítulo 3 introduce PCA; aquí solo se ubica conceptualmente y se deja su derivación para álgebra lineal. El capítulo 4 presenta el preprocesamiento paso a paso; para evitar fuga, en esta clase los estadísticos de imputación, vocabulario y escalamiento se ajustan **después** de dividir por grupo, en lugar de calcularlos sobre toda la tabla. No se presupone que la estandarización elimine el efecto de los atípicos ni que eliminar filas garantice un modelo robusto. Los ejemplos tabulares y físicos, el criterio IQR/MAD, la discusión de causalidad e incertidumbre, los pipelines por grupo y los métodos numéricos SciPy se desarrollan como ampliaciones propias.

## Referencias técnicas complementarias

Documentación de uso de las interfaces (enlaces de consulta, no fuentes de las deducciones):

- [Pandas: guía de usuario](https://pandas.pydata.org/docs/user_guide/index.html)
- [Matplotlib: tutoriales](https://matplotlib.org/stable/tutorials/index.html)
- [SciPy: guía de usuario](https://docs.scipy.org/doc/scipy/tutorial/index.html)
- [Scikit-learn: preprocesamiento](https://scikit-learn.org/stable/modules/preprocessing.html)
- [Scikit-learn: errores frecuentes y fuga de información](https://scikit-learn.org/stable/common_pitfalls.html)

Los ejemplos usan APIs de las bibliotecas instaladas en el proyecto. Los notebooks resueltos fueron ejecutados en Python 3.13, NumPy 2.3.5, Pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 y Matplotlib 3.10.8. El entorno Windows del curso utiliza Python 3.12; sus versiones concretas pueden diferir. No se verificó el sitio HTML completo en esa máquina.

## Orden sugerido

1. Bhatia cap. 3: identifica las cuatro fases y explica el costo informativo de cada una.
2. Zhang §2.2: reproduce una lectura y preparación de datos con NumPy/Pandas.
3. Bhatia cap. 4: compara imputación, codificación y escalamiento con nuestro pipeline.
4. Zhang §2.4.2: interpreta las gráficas, ejes y leyendas.
5. Vuelve a [teoría](teoria.md) §§15–20 para métodos numéricos y realiza el [laboratorio](laboratorio.ipynb).
