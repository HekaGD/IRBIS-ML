# Clase 09 · Evaluación universitaria

**Tiempo sugerido: 100–120 min. Puntaje: 20. Meta de dominio: 14/20.**

Trabaja primero sin consultar el cuaderno de soluciones. Usa lápiz y papel para las demostraciones. Para la pregunta 5 puedes usar Python; guarda el código y explica los resultados. Los datos son sintéticos. Se puntúan las hipótesis, el procedimiento y la interpretación, no solo el resultado numérico.

## Pregunta 1 — Diferenciabilidad (4 puntos)

Sea $f(x,y)=x^3/(x^2+y^2)$ fuera del origen y $f(0,0)=0$.

1. Demuestra continuidad en el origen (1 punto).
2. Calcula las derivadas parciales en el origen (1 punto).
3. Decide si es diferenciable allí, justificando con la definición de aproximación lineal (2 puntos).

## Pregunta 2 — Campo físico y dirección de cambio (4 puntos)

Considera $T(x,y)=50-3x^2-y^2+2xy$ (temperatura en °C, coordenadas en m). En $(1,2)$:

1. Calcula el gradiente con unidades (1 punto).
2. Determina la tasa de cambio en la dirección unitaria $(3,4)^T/5$ (1 punto).
3. Determina la dirección de máximo ascenso y la tasa máxima, justificando por Cauchy–Schwarz (1 punto).
4. Para conductividad constante de $2\,\mathrm{W/(m\,K)}$, calcula el flujo térmico y su sentido físico (1 punto).

## Pregunta 3 — Jacobiano y propagación de incertidumbre (4 puntos)

Un sensor mide $F(a,b)=(a+b,ab)^T$. En $(a,b)=(2,3)$, los errores son independientes, con desviaciones estándar 0.01 y 0.02 en las unidades respectivas.

1. Deriva el Jacobiano (1 punto).
2. Predice el incremento de salida para $h=(0.02,-0.01)^T$; compara con el exacto (1 punto).
3. Calcula la matriz de covarianza linealizada (1.5 puntos).
4. Explica por qué la fórmula es aproximada y por qué aparece correlación (0.5 puntos).

## Pregunta 4 — Taylor, Hessiano y estabilidad (4 puntos)

Dos coordenadas mecánicas de masas unitarias tienen potencial $U=4x^2+2xy+y^2+3x^4$ en unidades compatibles.

1. Deduce las fuerzas conservativas y verifica equilibrio en el origen (1 punto).
2. Calcula el Hessiano allí y demuestra que es definido positivo (1 punto).
3. Obtén sus autovalores y frecuencias normales linealizadas (1 punto).
4. Justifica por Taylor por qué la aproximación lineal de la fuerza pierde exactitud al aumentar la amplitud; distingue estabilidad local de amortiguamiento (1 punto).

## Pregunta 5 — Gradiente de pérdida y verificación computacional (4 puntos)

Sea $F_i(k)=20+40 e^{-kt_i}$ para $t=(0,10,30)$ s y $y=(60,47,32)$ °C. La pérdida es $L=\sum_i(F_i-y_i)^2/(2N)$, con $N=3$.

1. Deriva $L'(k)$ y $L''(k)$, incluyendo la contribución del residuo (1.5 puntos).
2. Evalúa la derivada en $k=0.04\,\mathrm{s^{-1}}$ y contrasta con diferencia central de paso $10^{-6}\,\mathrm{s^{-1}}$. Informa ambos resultados y su diferencia (1.5 puntos).
3. Explica por qué el dato de $t=0$ no aporta sensibilidad respecto a k y por qué un error de predicción bajo no garantiza estimación física exacta (1 punto).

## Criterios de corrección y recuperación

| Rango | Interpretación | Acción |
|---|---|---|
| 18–20 | Dominio sólido | Explica una demostración a otra persona y avanza. |
| 14–17 | Dominio suficiente | Corrige cada fallo y reproduce los cálculos. |
| 10–13 | Dominio parcial | Repite ejercicios de las secciones correspondientes. |
| 0–9 | Prerrequisitos insuficientes | Repasa álgebra lineal, derivada y cadena antes de repetir. |

No sumes puntos por ejecutar código sin interpretar; acepta expresiones equivalentes y redondeos razonables. En las demostraciones se requiere justificar hipótesis. Consulta la clave de corrección al final de [soluciones](soluciones.ipynb) solo después de entregar tus respuestas. Registra tu calificación real, no la calificación esperada, en [progreso](../../../progreso.md).
