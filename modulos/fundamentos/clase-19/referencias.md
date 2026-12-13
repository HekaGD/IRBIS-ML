# Referencias — Clase 19

Lecturas de los ejemplares PDF disponibles en el proyecto. Páginas impresas (no necesariamente coincidentes con el visor). Las derivaciones y ejemplos físicos se han reconstruido para esta clase.

## Lecturas principales

- Casella, G. y Berger, R. L. *Statistical Inference*, 2.ª edición. §7.2.3, pp. 262–264: estimadores de Bayes, distribución posterior y conjugación; §9.2.4, pp. 352–355: intervalos bayesianos y distinción con confianza frecuentista.
- Deisenroth, M. P., Faisal, A. A. y Ong, C. S. *Mathematics for Machine Learning*. Cambridge University Press, 2020 (PDF del proyecto: borrador actualizado 2024). §6.6.1, pp. 208–210: conjugación; §9.3, pp. 303 y siguientes: regresión lineal bayesiana, posterior y predictiva.
- Bishop, C. M. *Pattern Recognition and Machine Learning*. Springer, 2006. §2.1, pp. 68–74: Bernoulli y Beta; §2.3.6, pp. 97 y siguientes: inferencia gaussiana; §3.3, pp. 152–159: distribución de parámetros y predicción; §§11.2–11.3, pp. 537–545: cadenas de Markov, Metropolis–Hastings y Gibbs.
- Murphy, K. P. *Probabilistic Machine Learning: Advanced Topics*. MIT Press, 2023 (borrador del 1 de abril de 2023 en el proyecto). §3.2.1.8: posterior predictiva; §3.4: conjugación; §3.9.1: comprobaciones predictivas posteriores; §12.2: Metropolis–Hastings. La versión del borrador puede tener paginación distinta de la edición impresa.

## Orientación de lectura

Casella y Berger aporta la definición de posterior y credibilidad. Deisenroth y Bishop desarrollan el cálculo conjugado y la regresión. Bishop y Murphy aportan fundamentos de muestreo e inferencia computacional. La clase adopta Gamma con tasa, no con escala, y gradientes/vectores columna como en las clases anteriores. La comparación entre cobertura integrada y puntual, los ejemplos de sensores, la jerarquía con tasas conocidas, los diagnósticos básicos y la aplicación térmica se elaboran como complementos didácticos. Las garantías generales de ergodicidad, el R-hat moderno y los métodos HMC/NUTS quedan para estudio posterior.

## Reproducibilidad

NumPy, SciPy, Matplotlib, IPython y Jupyter ya pertenecen al entorno del curso. Los notebooks contienen semillas y resultados de ejecución; las ocho imágenes de la teoría se extraen de las salidas del laboratorio. No se utilizan datos experimentales reales, PyMC ni nuevas dependencias.
