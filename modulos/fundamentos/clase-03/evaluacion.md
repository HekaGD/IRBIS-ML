# Evaluación · Clase 03

**20 puntos.** Resuelve sin consultar el cuaderno de soluciones. Tiempo sugerido: 60 minutos. Meta: 14/20. Usa el entorno del curso, documenta unidades, conserva los datos originales y comprueba las formas de los arreglos.

## Parte A · Conceptos (10 puntos)

Una respuesta por pregunta, 1 punto cada una.

1. Un arreglo con forma `(2,3,4)` tiene: A) ndim=24; B) ndim=3, size=24; C) ndim=2, size=12; D) ndim=4, size=3.
2. `A[:,1:2]` para una matriz `(4,3)` devuelve: A) `(4,)`; B) `(1,4)`; C) `(4,1)`; D) `(3,)`.
3. `np.linspace(0,2,5)` tiene paso: A) 0.4; B) 2; C) 1; D) 0.5.
4. Broadcasting de `(4,1)` y `(3,)`: A) `(4,3)`; B) `(3,4)`; C) `(4,)`; D) error.
5. Para X de forma `(100,3)`, `X.mean(axis=0)` da: A) `(100,)`; B) `(3,)`; C) `(1,100)`; D) escalar.
6. Si A es `(2,3)` y B es `(3,4)`, `A@B` es: A) `(3,3)`; B) `(4,2)`; C) `(2,4)`; D) `(2,3,4)`.
7. `np.array([3.,4.]).T` tiene forma: A) `(2,1)`; B) `(1,2)`; C) `()`; D) `(2,)`.
8. La norma euclídea de (−3,4) es: A) 5; B) 7; C) 1; D) 25.
9. Al modificar una vista de un arreglo, ¿qué ocurre? A) siempre crea copia; B) puede modificarse el arreglo original porque comparte memoria; C) cambia su dtype necesariamente; D) no cambia ningún dato.
10. Para estimar un parámetro y evaluar generalización, la semilla y los datos de prueba: A) permiten ajustar repetidamente con prueba; B) garantizan que el modelo físico es verdadero; C) permiten reproducir la simulación y reservar prueba para evaluar el modelo ya ajustado; D) sustituyen al análisis experimental.

## Parte B · Resolución y laboratorio (10 puntos)

Resuelve los cuatro problemas del [cuaderno de ejercicios](ejercicios.ipynb). Incluye la derivación y el código, además de verificar los resultados.

| Problema | Puntaje | Criterio |
|---|---:|---|
| 1. Forma, slicing, vistas y reducciones | 2 | Formas correctas, selección y copia verificadas. |
| 2. Energía y momento de partículas | 2 | Fórmula, ejes, unidades y resultados correctos. |
| 3. Ensamble de osciladores | 3 | Broadcasting, gráficas y verificación energética. |
| 4. Estimación de gravedad | 3 | Pérdida, ajuste continuo/discreto, prueba independiente e interpretación. |

Registra por separado la nota conceptual y práctica. [Soluciones y clave justificada](soluciones.ipynb). El material publicado no implica que la evaluación haya sido aprobada.

## Profundización (sin modificar los 20 puntos)

Resuelve además los problemas 5–8 del cuaderno: precisión y strides; proyección y modelos lineales; centro de masa; y pérdida cuadrática sin matriz completa. Consulta las soluciones solamente al finalizar.

## Proyecto integrador

Sigue el proyecto de cinco partículas descrito en [teoría](teoria.md). Entrega supuestos, unidades, tabla de formas, derivaciones, código, aserciones, gráficas con ejes etiquetados e interpretación. Usa los resultados del proyecto como retroalimentación formativa; la nota de esta evaluación mantiene 10 puntos conceptuales y 10 prácticos.
