# Referencias — Clase 32

## Lecturas principales de la biblioteca IRBIS ML

- Hastie, T., Tibshirani, R., Friedman, J. *The Elements of Statistical Learning*, 2.ª edición. Archivo `ESLII_print12_toc.pdf`. §14.3.12, Hierarchical Clustering, pp. impresas 520–525. Se consultaron directamente pp. 521–525 (PDF 540–544) y el índice para localizar la sección. Enlaces simple, completo y promedio, dendrogramas y encadenamiento.
- Bhatia, P. *Machine Learning with Python: Principles and Practical Techniques* (Cambridge University Press, 2025). §12.7.1, Agglomerative Clustering, pp. 649–674 (se consultaron las páginas con texto extraíble entre 649 y 672); §12.7.3, Density-based Clustering, pp. 681–692 (PDF 744–755). Núcleos, frontera, ruido, alcanzabilidad, algoritmo y limitaciones de DBSCAN. Algunas páginas del PDF sobre jerarquías no produjeron texto en la extracción; las definiciones de enlace se corroboraron directamente en ESL.

## Desarrollo complementario propio

La formulación mediante grafo de núcleos, la interpretación como estimador local de densidad, la demostración de Ward y la convención de altura SciPy, los vínculos con árboles generadores mínimos, la regla de núcleos congelados, los ejemplos físicos, las simulaciones y el proyecto son ampliaciones didácticas. No se atribuyen a los libros resultados numéricos obtenidos en estos notebooks. Los métodos OPTICS y HDBSCAN se mencionan sin desarrollar ni implementar sus algoritmos.

## Entorno computacional

NumPy para álgebra y simulación; SciPy para distancias y jerarquías (`linkage`, `fcluster`, `dendrogram`); Scikit-learn para DBSCAN, escalado, vecinos y métricas. Matplotlib para las ocho figuras. No se añaden dependencias. Las simulaciones tienen semillas explícitas; pequeñas diferencias de biblioteca o desempate pueden modificar etiquetas sin modificar la partición. Los valores publicados corresponden a la ejecución incluida.
