# Evaluación — Clase 41

90 minutos · 20 puntos · se recomienda resolver sin consultar las soluciones. Meta orientativa 14/20. Explica hipótesis, dimensiones y unidades. Los puntos parciales reconocen razonamientos correctos.

| Problema | Puntos | Consigna |
|---|---:|---|
| 1 | 4 | Deriva el adjunto de y=x+tanh(Wx) con pérdida de medio cuadrado. Explica el caso F=-x y cómo una proyección cambia el gradiente. |
| 2 | 4 | Construye A y L para una cadena de cuatro nodos. Demuestra positividad semidefinida y conservación de suma en la difusión. Da una condición espectral de estabilidad de Euler. |
| 3 | 4 | Define B con autoenlaces. Demuestra equivariancia ante permutación y la invariancia de una suma global. Calcula B para dos nodos conectados. |
| 4 | 4 | Explica el límite de B elevado a muchas potencias para un grafo conectado con autoenlaces; distingue sobrealisado y sobrecompresión. Propón una intervención y cómo medir su efecto. |
| 5 | 4 | Deriva la fuerza de una interacción central con coeficiente dependiente de distancia, prueba suma nula y equivariancia rígida, y propone una evaluación por configuraciones independientes. |

## Rúbrica y clave orientativa

1. 1 punto diferencial, 1 adjunto correcto con identidad, 1 contraejemplo, 1 proyección. El adjunto es u+Wᵀ[(1−tanh²(Wx))⊙u]; F=-x anula todo el Jacobiano; proyección cambia identidad por P.
2. 1 punto matrices, 1 forma cuadrática, 1 suma conservada, 1 intervalo de paso (0,2/λmáx) para modos no nulos.
3. 1 normalización, 1 transformación de B, 1 salida permutada y readout, 1 cálculo: B es una matriz 2×2 de entradas 1/2.
4. 1 hipótesis de conectividad y aperiodicidad, 1 proyección sobre raíz del grado, 1 distinción de los fenómenos, 1 experimento válido con control.
5. 1 expresión de mensaje, 1 antisimetría, 1 transformación rígida, 1 partición por configuración y métrica coherente.

## Proyecto adicional (20 puntos independientes)

Red de fuerzas de partículas: 4 diseño y procedencia de datos; 4 deducciones y unidades; 4 implementación reproducible; 4 evaluación independiente y baselines; 4 análisis de simetrías, límites y resultados. Incluye código, semilla, tabla de parámetros y curvas. No se presume que el material disponible esté aprobado.
