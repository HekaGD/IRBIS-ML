# Referencias — Clase 30

## Fuente principal consultada directamente

Hastie, T., Tibshirani, R. y Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, segunda edición, Springer. Archivo de la biblioteca del proyecto `ESLII_print12_toc.pdf`. Las páginas impresas se corresponden con páginas PDF desplazadas +19. Se consultó el capítulo 10 (páginas impresas 337–370, PDF 356–389).

| Apartados de la clase | Lectura impresa | Alcance |
|---|---|---|
| 1–5 | §§10.1–10.4, pp. 337–345 | Boosting binario, expansión aditiva y pérdida exponencial |
| 6 | §10.5, pp. 345–346 | Minimización poblacional y log-odds |
| 7–8, 10–11 | §§10.9–10.10, pp. 353–361 | Árboles aditivos, gradientes funcionales y pseudorresiduos |
| 12 | §10.6, pp. 346–349, y tabla 10.2, p. 360 | Pérdidas robustas y gradientes |
| 9, 15–16 | §§10.11–10.12, pp. 361–365 | Tamaño de árboles, shrinkage y regularización |

## Convenciones y ampliaciones didácticas

La clase usa etiquetas ±1 y medio log-odds para AdaBoost; la convención de voto de ESL puede expresarse con el doble del coeficiente. Para Gradient Boosting logístico se usa el logit completo, como en la clase 23. Los desarrollos de las sumas de gradientes y Hessianos y la ganancia regularizada de segundo orden (introducción conceptual a XGBoost) son deducciones complementarias a partir de Taylor y optimización cuadrática; no se atribuyen al capítulo de ESL. No se utiliza ni se implementa la biblioteca XGBoost completa. Se emplean NumPy, SciPy, Matplotlib y Scikit-learn, ya presentes en el curso.

Los ejemplos numéricos, simulaciones de oscilaciones y calibración, prueba de contaminación, diseño agrupado, ejercicios, soluciones y evaluación son originales de esta clase. No se han utilizado datos de medición reales. Las comparaciones experimentales no establecen superioridad universal de ningún algoritmo.
