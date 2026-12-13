# Evaluación — Clase 28

**Duración sugerida: 90 minutos. Total: 20 puntos.** Resuelve sin consultar la clave. Explica supuestos y unidades. Para el ejercicio de programación se permite NumPy y Scikit-learn. Una nota de 14/20 es la meta orientativa del curso, no una aprobación automática.

## Preguntas

1. (4 puntos) Un nodo tiene 8 positivos y 8 negativos. Un corte produce un hijo con 6 positivos y 2 negativos y otro con 2 positivos y 6 negativos. Calcula Gini y entropía del padre, las impurezas ponderadas y ambas ganancias. Demuestra la identidad general de reducción de Gini.
2. (4 puntos) Para cuatro mediciones de fuerza $(1,3,9,11)$ N ordenadas por elongación, compara SSE sin corte y con el corte central. Deduce la constante óptima de cada hoja y la reducción general de SSE. Explica las unidades del resultado.
3. (3 puntos) Un subárbol de cinco hojas tiene riesgo normalizado 0.06 y su colapso a una hoja tiene riesgo 0.22. Deduce el alfa crítico. Decide para alfa 0.02 y 0.05; interpreta.
4. (3 puntos) Construye un árbol de profundidad dos para XOR y demuestra por qué exigir estrictamente ganancia positiva en cada nodo bloquea el primer corte. ¿Implica que CART siempre falla con XOR?
5. (3 puntos) Implementa un barrido de umbrales en una característica continua, calculando la ganancia de Gini ponderada y descartando hijos con menos de dos muestras. Comprueba con x=(0,1,2,3,4,5), y=(0,0,1,0,1,1). Reporta todos los cortes óptimos.
6. (3 puntos) Un experimento tiene 40 plantas con 20 ventanas por planta. Explica cómo seleccionarías profundidad y alfa para predecir plantas nuevas. Justifica por qué no usarías identificadores como predictores, qué métrica utilizarías con clases desbalanceadas y cómo verificarías disjunción de grupos.

## Clave y rúbrica (consultar después)

1. Padre: G=.5, H=1 bit (1 punto). Hijos: G=.375, H=.811278 bits; ganancias .125 y .188722 bits (1 punto). Expansión de $\|ap_L+(1-a)p_R\|^2$ y resultado $a(1-a)\|p_L-p_R\|^2$ (2 puntos).
2. Media 6 N, SSE=68 N²; medias 2 y 10 N, SSE de hijos=4 N², reducción 64 N² (2 puntos). Deducción de la media por derivación y de la reducción mediante la cancelación del término cruzado, $N_LN_R(\bar y_L-\bar y_R)^2/N_t$ (2 puntos).
3. Igualar .06+5α=.22+α, α=.04 (1 punto). A .02 se conserva (.16 frente a .24), a .05 se poda (.31 frente a .27) (1 punto). Interpretación de escala y selección por validación (1 punto).
4. Ambos cortes iniciales conservan Gini .5 (1 punto). Cuatro hojas con etiquetas 0,1,1,0 (1 punto). Un algoritmo que permite ganancia cero puede aprender XOR; no es un fallo universal de CART (1 punto).
5. Ordenar valores únicos y proponer puntos medios (1 punto), filtrar por mínimo y ponderar impurezas (1 punto), máximos 1.5 y 3.5 con ganancia .25 (1 punto). Se acepta código diferente y una regla explícita de desempate.
6. Prueba por plantas reservada, selección agrupada únicamente dentro del entrenamiento y comprobación de conjuntos disjuntos (1.5 puntos). No usar identidad como señal física (0.5 puntos). Exactitud balanceada o métricas justificadas según el objetivo, con agregación por planta si corresponde (1 punto).

## Proyecto adicional (20 puntos, independiente de esta evaluación)

Usa el diseño descrito en teoría §18. Rúbrica: simulador y supuestos físicos (4), validación agrupada y ausencia de fugas (5), comparación de árbol con modelo de referencia y selección justificada (4), tres gráficas y diagnóstico de importancia e incertidumbre (4), reproducibilidad e interpretación crítica (3). Los datos simulados no permiten afirmar eficacia real de un sensor.
