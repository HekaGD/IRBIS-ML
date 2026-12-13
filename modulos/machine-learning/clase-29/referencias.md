# Referencias — Clase 29

Fuentes del proyecto consultadas directamente. Las páginas indicadas corresponden a la numeración impresa.

- Hastie, T., Tibshirani, R. y Friedman, J. *The Elements of Statistical Learning*, 2.ª ed. Archivo `ESLII_print12_toc.pdf`. §8.7, pp. 282–288 consultadas: bootstrap aggregation, promedio de salidas, votos y estabilidad; §15.1–15.2, pp. 587–591: algoritmo, aleatorización de características y varianza; §15.3.1–15.3.4, pp. 592–596: OOB, importancia, proximidades y sobreajuste; §15.4.1, pp. 597–599: variabilidad condicional e incondicional, correlación entre árboles a entrada fija. La página impresa 587 corresponde a la 606 del visor.
- Bhatia, P. (2025). *Machine Learning with Python: Principles and Practical Techniques*. Cambridge University Press. §9.8, pp. 445–447: descripción de ensambles de árboles, selección de muestras bootstrap, aleatorización y agregación. La página impresa 445 corresponde a la 508 del visor. Para precisar que el subconjunto de características se selecciona por nodo se usa el algoritmo de ESL §15.2.

Ampliaciones didácticas propias: derivación de la exclusión bootstrap y distribución binomial del conteo OOB, identidad de varianza total, comparación entre correlación de perfiles y correlación a entrada fija, ejemplos numéricos, importancia conjunta, límites de extrapolación, validación agrupada y laboratorios sintéticos. Las figuras se generan a partir del laboratorio, no se reproducen imágenes de los libros. La implementación propia utiliza CART de Scikit-learn como componente y no pretende reproducir exactamente la implementación interna del bosque de la biblioteca.

Próxima lectura: ESL cap. 10 (Boosting y árboles aditivos), §§10.1, 10.9–10.11. 
