# Referencias — Clase 31

## Fuentes principales consultadas directamente

- Christopher M. Bishop, *Pattern Recognition and Machine Learning* (2006), §9.1, pp. 424–427 impresas (PDF pp. 441–444). Función de distorsión, asignaciones duras, actualización de medias y óptimos locales. §9.1.1, pp. 428–429 (PDF pp. 445–446), cuantización vectorial y compresión. Archivo de la biblioteca del proyecto: `Pattern_Recognition_and_Machine_Learning__Information_Science_and_Statistics_.pdf`.
- Trevor Hastie, Robert Tibshirani y Jerome Friedman, *The Elements of Statistical Learning*, 2.ª ed., §14.3.6, pp. 509–510 impresas (PDF pp. 528–529); algoritmo 14.1 y criterio de dispersión. §14.3.7, pp. 510–513 (PDF pp. 529–532), relación con mezclas gaussianas. Archivo: `ESLII_print12_toc.pdf`.

## Ampliaciones didácticas

Las demostraciones complementarias sobre Voronoi, métricas, descomposición de dispersión, evaluación, ARI, silueta, K-means++ y las simulaciones originales se elaboraron para esta clase. No se atribuyen literalmente a los libros anteriores. Lecturas clásicas adicionales (referencias bibliográficas, no consultadas directamente en esta preparación): Arthur y Vassilvitskii (2007), *k-means++: The Advantages of Careful Seeding*; Rousseeuw (1987), *Silhouettes: A graphical aid to the interpretation and validation of cluster analysis*; Hubert y Arabie (1985), *Comparing partitions*. Se enuncia la garantía esperada de D² sin demostrarla. No se consultó el capítulo 10 de Deisenroth para esta clase: se reserva para métodos de reducción dimensional.

## Implementación

NumPy, Matplotlib y Scikit-learn (KMeans, StandardScaler, adjusted_rand_score, silhouette_score). No requiere nuevas dependencias. Los datos de sensores y configuraciones de Ising son simulados; el análisis de Ising se restringe a una red finita y no certifica equilibrio ni temperatura crítica. Las gráficas se exportan desde el notebook ejecutado.
