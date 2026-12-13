# Evaluación — Clase 34

**20 puntos · 90 minutos sugeridos.** Resolver sin consultar la clave; se permiten calculadora y Python para verificar después de deducir. Justificar unidades y convenciones.

## Preguntas

1. (4 puntos) Para $S=\begin{pmatrix}5&3\\3&5\end{pmatrix}$, deduce mediante Lagrange el problema de máxima varianza, encuentra las dos direcciones y la fracción explicada por la primera.
2. (4 puntos) Con media $(1,1)$, dirección $(1,1)/\sqrt2$, y punto $(4,2)$, calcula código, reconstrucción, residuo y demuestra su ortogonalidad. Explica por qué minimizar error equivale a maximizar varianza para toda la muestra centrada.
3. (4 puntos) Una matriz centrada de 31 observaciones y 4 características tiene valores singulares 12, 6, 2, 1. Calcula autovalores, mínimo k para 95 %, y error de reconstrucción normalizado por n−1. Indica qué error se obtiene dividiendo por número de entradas.
4. (4 puntos) Para PPCA con $W=(2,0)^T$, $\sigma^2=1$, y observación centrada $(5,1)$, obtiene covarianza marginal y media/varianza posterior del latente. Explica por qué el residuo PCA no es una puntuación completa de rareza.
5. (4 puntos) Diseña la evaluación de PCA para señales de 30 plantas (20 ventanas por planta), incluyendo escalado, selección del número de componentes, prueba independiente y un caso en que 99 % de varianza no garantiza utilidad predictiva. Distingue reconstrucción y clasificación.

---

## Clave y rúbrica (consultar después)

1. Lagrangiana y estacionariedad $Sv=\lambda v$ (1); autovalores 8 y 2 (1); direcciones $(1,1)/\sqrt2$ y $(1,-1)/\sqrt2$ salvo signo (1); 80 % (1).
2. Código $2\sqrt2$ (1); reconstrucción $(3,3)$ y residuo $(1,-1)$ (1); producto interno cero (1); identidad de Pitágoras y suma de varianzas descartadas (1).
3. Autovalores 4.8, 1.2, 4/30, 1/30 (1); dos componentes, 180/185 (1); 5/30 (1); MSE por entrada 5/(31×4) (1).
4. $C=\operatorname{diag}(5,1)$ (1); $M=5$ (1); media 2 y varianza 1/5 (1); un punto lejano dentro del subespacio tiene residuo cero pero baja densidad (1).
5. Separar por planta (1); preprocesamiento dentro del entrenamiento/fold (1); selección interna con objetivo y prueba reservada (1); ejemplo de señal débil, distinción de métricas y limitación (1).

Meta orientativa: 14/20. No se registra automáticamente ninguna nota.

## Proyecto adicional (20 puntos, independiente de la evaluación)

- Modelo físico, unidades y generador reproducible: 4.
- Partición independiente y ausencia de fuga: 4.
- Comparación de tres dimensiones y dos escalados, espectro y reconstrucciones: 5.
- Estabilidad de subespacios, error fuera de muestra y discusión de señal/ruido: 4.
- Informe, código, semillas y limitaciones: 3.

Si empleas datos reales, declara la ausencia de señal limpia de referencia y no presentes componentes como causas físicas sin corroboración.
