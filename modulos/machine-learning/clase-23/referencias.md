# Referencias — Clase 23

## Fuente principal consultada

Christopher M. Bishop (2006). *Pattern Recognition and Machine Learning*. Springer. PDF del proyecto, desfase de 18 páginas entre numeración impresa y páginas físicas del archivo.

- §4.2, modelos generativos probabilísticos, páginas impresas 196–203 (PDF 214–221): obtención de posteriores y enlace logístico con hipótesis gaussianas.
- §4.3.1, funciones de base fijas, páginas 204–205 (PDF 222–223).
- §4.3.2, regresión logística, páginas 205–206 (PDF 223–224): verosimilitud, entropía cruzada, gradiente y separación completa.
- §4.3.3, mínimos cuadrados reponderados iterativamente, páginas 207–209 (PDF 225–227): Newton e IRLS. La pérdida negativa de log-verosimilitud es convexa; la existencia y unicidad del mínimo requieren las condiciones explicitadas en la teoría.
- §4.3.4, regresión logística multiclase, páginas 209–210 (PDF 227–228): softmax, gradiente y redundancia de parametrización.

## Conexiones y alcance

- Las clases 13, 17, 20–22 de IRBIS ML constituyen los antecedentes internos de Bayes, máxima verosimilitud, entropía cruzada, bases y regularización.
- Deisenroth, Faisal y Ong, *Mathematics for Machine Learning*, capítulo 12: se verificó que se centra en SVM, no en una exposición de regresión logística. Se reserva para la Unidad 8.
- Las demostraciones de estabilidad, cotas espectrales, elección del umbral, corrección por prevalencia y los experimentos sintéticos son ampliaciones didácticas. Las implementaciones se contrastan numéricamente con SciPy y Scikit-learn del entorno utilizado; no se presupone que todas las versiones de las APIs sean idénticas.
- Próxima lectura: Bishop §§2.4 y 4.2 (modelos generativos; independencia condicional y gaussianas).
