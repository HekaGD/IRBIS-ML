# Evaluación — Clase 17

**Puntaje: 20 puntos.** Tiempo sugerido: 90 minutos. Meta del curso: 14/20. Resuelve sin mirar la clave. Justifica las hipótesis, unidades, dominio de optimización y conclusiones. Una respuesta numérica sin procedimiento recibe como máximo la mitad del puntaje del problema. Registra tu calificación en `progreso.md` solo después de corregir la evaluación.

## Preguntas

1. (2 puntos) Para una muestra IID con media 4, varianza 9 y n=9, compara los estimadores media y 0.8 veces la media. Calcula sesgo, varianza y MSE de ambos. ¿Cuál es preferible bajo pérdida cuadrática para esa verdad?
2. (2 puntos) Demuestra que si el MSE de una sucesión de estimadores tiende a cero, la sucesión es consistente. ¿Es cierto que todo estimador insesgado es consistente? Da un contraejemplo.
3. (3 puntos) Una fuente produce conteos independientes (3, 8, 7) durante exposiciones (1, 2, 3) s. Deduce la log-verosimilitud, su máximo y la información de Fisher esperada como función de la tasa. Evalúa la cota en r=3 s⁻¹.
4. (3 puntos) Una muestra normal contiene (1, 3, 5). Con media y varianza desconocidas, deriva ambos MLE y calcula la varianza insesgada. Explica por qué el MLE de varianza es sesgado.
5. (2 puntos) Cinco mediciones uniformes U(0,θ) tienen máximo 4. Deduce MLE y estimador corregido. Explica con precisión por qué la prueba regular de Cramér–Rao no es válida.
6. (3 puntos) Demuestra la desigualdad escalar de Cramér–Rao para un estimador insesgado de θ. Explicita las condiciones de regularidad y el caso de igualdad.
7. (3 puntos) Con prior Beta(2,3) y 7 éxitos de 10 ensayos, deduce posterior, MAP, media posterior y MLE. Explica cuál minimiza la pérdida posterior cuadrática.
8. (2 puntos) En un modelo $y_i=(a+b)t_i+\varepsilon_i$ con ruido gaussiano de varianza conocida, muestra que Fisher es singular, aunque haya muchos tiempos distintos. Explica si regularización Ridge permite identificar experimentalmente a y b por separado.

## Rúbrica

| Criterio | Puntaje incluido |
|---|---:|
| P1: sesgo y varianza (1), MSE y conclusión (1) | 2 |
| P2: aplicación de Markov (1), contraejemplo (1) | 2 |
| P3: verosimilitud y derivación (1), máximo (1), Fisher y cota (1) | 3 |
| P4: media (1), varianza MLE (1), corrección y sesgo (1) | 3 |
| P5: estimaciones (1), hipótesis que falla (1) | 2 |
| P6: regularidad y score (1), Cauchy–Schwarz (1), igualdad (1) | 3 |
| P7: posterior (1), tres estimaciones (1), decisión (1) | 3 |
| P8: rango (1), interpretación (1) | 2 |
| Total | 20 |

## Clave de corrección (consultar después)

1. Media: sesgo 0, varianza 1, MSE 1. Contracción: sesgo −0.8, varianza 0.64, MSE 1.28. Gana la media para μ=4.
2. Por Markov, $P(|T_n-\theta|>\epsilon)\le E[(T_n-\theta)^2]/\epsilon^2\to0$. Contraejemplo: $T_n=X_1$ en un modelo normal de varianza fija no nula, es insesgado pero su dispersión no disminuye.
3. $\ell=18\log r-6r+\mathrm{const}$. Score $18/r-6$; raíz 3, curvatura negativa. $I=6/r$; cota $r/6=0.5\,\mathrm{s}^{-2}$ en r=3.
4. Derivadas: $\partial_\mu\ell=\sum(x_i-\mu)/v$, $\partial_v\ell=-n/(2v)+Q/(2v^2)$. Media 3; Q=8; MLE 8/3, S²=4. Como $E Q=(n-1)v$, el MLE tiene sesgo $-v/n$.
5. Verosimilitud decrece sobre θ≥4; MLE 4, corregido 4.8. El soporte depende de θ y el score interior no tiene esperanza cero; la diferenciación de la integral omitiendo la frontera no es válida.
6. Con soporte fijo, intercambio derivada-integral y momentos adecuados, $E U=0$, $\partial_\theta E T=E[TU]=1$. Cauchy–Schwarz da $1\le\operatorname{Var}(T)I_n$. Igualdad si $T-\theta=cU$ casi seguramente.
7. Posterior Beta(9,6), modo 8/13, media 9/15=0.6, MLE 0.7. La media minimiza el riesgo posterior cuadrático por descomposición alrededor de la esperanza condicional.
8. La matriz de diseño tiene dos columnas idénticas t; Fisher es $\sigma^{-2}\sum t_i^2\begin{pmatrix}1&1\\1&1\end{pmatrix}$, rango 1 si algún tiempo no es cero. Ridge puede generar una solución única por penalización, pero no agrega observaciones que distingan a y b.

**Reflexión final:** identifica una medición física cuyo modelo de ruido pudiera estar mal especificado. Explica cómo examinarías esa posibilidad antes de interpretar una estimación puntual.
