# Evaluación — Clase 16

**20 puntos · 60 minutos · sin consultar soluciones durante la prueba.**

## Parte A — Selección y justificación (10 puntos)

Cada pregunta vale 2 puntos: 1 por la opción correcta y 1 por justificarla. Una selección sin justificación recibe como máximo 1 punto.

1. Si las observaciones iid tienen varianza 9, el error estándar de su media para n=100 es:
   - A. 0.09
   - B. 0.3
   - C. 3
   - D. 0.9
2. La LGN débil con varianza finita garantiza:
   - A. Convergencia monótona de cada trayectoria.
   - B. Que los datos individuales se vuelven normales.
   - C. Convergencia de la media en probabilidad.
   - D. Desaparición de sesgos instrumentales.
3. El TCL iid con varianza finita positiva describe:
   - A. La distribución original de cada lectura.
   - B. La distribución límite de la suma centrada y estandarizada.
   - C. La igualdad exacta con una normal para n=30.
   - D. La media de una Cauchy estándar.
4. Para un proceso AR(1) estacionario con autocorrelación positiva:
   - A. La varianza de la media supera la fórmula iid de igual varianza marginal.
   - B. Cada muestra tiene media exactamente cero.
   - C. El tamaño efectivo necesariamente supera el real.
   - D. La autocorrelación no afecta los errores estándar.
5. Si se generan 20 000 muestras independientes de 50 lecturas, para estimar la distribución muestral de la media:
   - A. Se estandarizan todas las lecturas con el error estándar de 20 000.
   - B. Se calcula una única media de un millón de datos.
   - C. Se calcula una media por muestra de 50 lecturas.
   - D. Se estima la varianza de una sola lectura dividiéndola por 20 000.

## Parte B — Desarrollo (10 puntos)

6. (3 puntos) Una variable tiene varianza 4. Determina por Chebyshev el tamaño iid suficiente para que la desviación absoluta de la media sea al menos 0.2 con probabilidad como máximo 0.05. Explica por qué no es un tamaño exacto mínimo.
7. (3 puntos) Se recogen 20 ventanas de cada una de 5 unidades físicas independientes. El modelo es aditivo: varianza del efecto común 1, varianza del ruido individual 4; todos los efectos y errores son independientes salvo el efecto compartido. Deriva la varianza verdadera de la media, la varianza ingenua iid y el factor por el que se subestima el error estándar.
8. (4 puntos) Enuncia el TCL clásico indicando hipótesis y normalización. Explica por qué no afirma que la población original se vuelva normal y utiliza Cauchy como contraejemplo cuando las hipótesis fallan.

## Rúbrica

En 6: 1 punto por desigualdad, 1 por despeje y 1 por interpretación. En 7: 1 por modelo de covarianza, 1 por resultados numéricos y 1 por factor e interpretación. En 8: 1 por hipótesis, 1 por normalización, 1 por distinción población/muestra y 1 por contraejemplo. La clave se encuentra al final de `soluciones.ipynb`. Meta sugerida: 14/20. Registrar la nota real en el progreso, no asumir aprobación por disponibilidad del material.
