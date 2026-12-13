# Evaluación — Clase 29

**Duración sugerida: 90 minutos. Total: 20 puntos.** Resuelve antes de consultar la clave; justifica supuestos, operaciones e interpretación física. Para programación se permiten NumPy y Scikit-learn. Meta orientativa: 14/20.

## Preguntas

1. (4 puntos) Deduce la probabilidad de que una fila no aparezca en un bootstrap de tamaño n y la esperanza de índices distintos. Para n=100 calcula ambas cantidades y la probabilidad de que una fila no reciba predicción OOB con 10 árboles.
2. (4 puntos) Deduce la varianza de un promedio de B estimadores de varianza común 2 y correlación común 0.3. Calcula el resultado para B=20 y B infinito. Distingue esta correlación de la correlación de perfiles de dos árboles de un bosque fijo.
3. (3 puntos) Para p=12 características, tres informativas y m=4 candidatas, deduce la probabilidad de tener al menos una informativa. Explica por qué disminuir m puede ayudar o perjudicar.
4. (3 puntos) Una fila de clase 1 tiene probabilidades de cuatro árboles (0.1,0.9,0.7,0.3) y multiplicidades (0,2,0,0). Obtén su probabilidad OOB, Brier y pérdida logarítmica. Explica por qué el promedio completo no es OOB.
5. (3 puntos) Implementa una función que recibe una matriz B por n de multiplicidades y una matriz de probabilidades positivas de igual dimensión; devuelve las predicciones OOB y los conteos válidos por fila, usando NaN si no hay contribuciones. Comprueba el caso anterior y una columna sin árboles OOB.
6. (3 puntos) Una investigación acústica dispone de 40 plantas con veinte ventanas por planta. Propón una comparación de CART, Bagging y Random Forest para generalizar a plantas nuevas. Justifica cómo seleccionar hiperparámetros, interpretar importancia de variables y evitar que OOB por filas sobreestime el rendimiento.

## Clave y rúbrica

1. Producto de probabilidades por extracción y límite exponencial (2 puntos). $q=.99^{100}=.366032$, $E(U)=63.396766$ (1 punto). $(1-q)^{10}=.0104875$ aproximadamente (1 punto).
2. Expandir la doble suma de covarianzas y obtener $2[.3+.7/B]$ (2 puntos). Para B=20 resulta .67 y el límite .6 (1 punto). Explicar variación entre conjuntos a x fijo frente a variación de la entrada en un bosque fijo (1 punto).
3. Complemento $1-\binom94/\binom{12}4=1-126/495=.745455$ (2 puntos). Menor m puede diversificar pero ocultar variables informativas (1 punto).
4. Excluir segundo árbol: $p=(.1+.7+.3)/3=.366667$ (1 punto); Brier $(1-p)^2=.401111$ y log-loss $-\ln p=1.003302$ (1 punto); incluir segundo árbol usa una fila ya vista (1 punto).
5. Construir máscara `ok = M == 0` y contar `count = ok.sum(axis=0)` (1 punto). Acumular `np.where(ok,P,0).sum(axis=0)` y usar `np.divide` con `out=np.full(count.shape,np.nan,dtype=float), where=count>0` (1 punto). Comprobar .366667 y NaN en columna sin OOB (1 punto).
6. Reserva plantas completas para prueba y usa folds agrupados en desarrollo, idénticos para los modelos (1.5 puntos). OOB por fila no excluye plantas completas, explica pseudorreplicación (1 punto). Importancia predictiva no causal; permutar respetando diseño y elegir métrica principal de antemano (0.5 puntos).

## Proyecto adicional (20 puntos, independiente)

Simulador y mecanismo físico (4); separación de grupos y validación sin fuga (5); comparación justa y elección de hiperparámetros (4); matriz de confusión, calibración e importancia (4); reproducibilidad y limitaciones (3). Los datos simulados no prueban eficacia experimental real.
