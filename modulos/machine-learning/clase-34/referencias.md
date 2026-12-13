# Referencias — Clase 34

## Fuentes del proyecto consultadas directamente

- Marc Peter Deisenroth, A. Aldo Faisal y Cheng Soon Ong, *Mathematics for Machine Learning*, archivo `Mathematics for Machine Learning.pdf`, borrador del 15 de enero de 2024. Capítulo 10, §§10.1–10.4: planteamiento, maximización de varianza, proyección, SVD y cálculo espectral (pp. impresas 317–334 consultadas; PDF 323–340).
- Christopher M. Bishop (2006), *Pattern Recognition and Machine Learning*, Springer, archivo `Pattern_Recognition_and_Machine_Learning__Information_Science_and_Statistics_.pdf`. §12.1, pp. impresas 561–570 consultadas: máxima varianza, error de proyección, aplicaciones, blanqueamiento y alta dimensión. §§12.2–12.2.1, pp. 570–576: modelo latente, marginal, posterior y solución de máxima verosimilitud. Páginas PDF 578–593.

## Ampliaciones originales y convenciones

Los libros utilizan covarianza con divisor n en las deducciones centrales. Esta clase emplea n−1 para PCA empírico de acuerdo con sklearn y n para PPCA ML. La simulación de señales, la demostración de varianza frente a utilidad predictiva, la evaluación por unidades, las deducciones complementarias y ejercicios son desarrollos didácticos propios. La solución ML general de PPCA y Eckart–Young se enuncian con explicación, no se presenta su prueba general completa. No se han utilizado mediciones experimentales reales.

## Conexiones

Clases 5–8: álgebra lineal, proyecciones y SVD. Clase 15: covarianza. Clase 19: gaussianas y posterior. Clase 25: dimensionalidad. Clase 27: kernels. Clase 33: variables latentes y EM. Clase 35: evaluación y selección de modelos.
