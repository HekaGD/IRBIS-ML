# Evaluación — Clase 22

Duración: 90 minutos. Total: 20 puntos. Resuelve sin consultar la clave; usa Python únicamente para contrastar los resultados después de la deducción. Nota de referencia: 14/20. Registra tu calificación real al concluir.

## Preguntas

1. (3 puntos) Para cuatro entradas y grado tres, deduce cuántas columnas tendrá el diseño incluyendo intercepto. Escribe la base completa de grado dos para dos entradas e identifica el término de interacción. Explica qué cambia si las unidades de una entrada se multiplican por cien.
2. (3 puntos) Dos procedimientos tienen sesgos 0.1 y 0.4, varianzas 0.25 y 0.03 y ruido futuro independiente con varianza 0.16. Deduce la descomposición del riesgo y determina cuál gana. ¿Se puede generalizar esta conclusión a cualquier población?
3. (4 puntos) Sea $X^TX/n=\operatorname{diag}(9,0.04)$ y $X^Ty_c/n=(9,0.08)^T$. Deduce Ridge con $\lambda=0.2$, calcula los pesos y los factores de contracción. Con $n=50$, encuentra el `alpha` equivalente de Scikit-learn. Explica por qué la solución es única.
4. (4 puntos) Con $X^TX/n=I$ y $z=(1.4,-0.2,0.7)$, minimiza Lasso con $\alpha=0.5$. Deduce el umbral suave, verifica las tres condiciones KKT y calcula el menor $\alpha$ que anula todo el vector. Explica por qué no es correcto identificar causalidad mediante selección L1.
5. (3 puntos) Dispones de 30 plantas con 20 ventanas por planta. Diseña un protocolo para generalizar a plantas nuevas, incluyendo separación final, validación, transformación de características y elección de penalización. Identifica dos mecanismos concretos de fuga de información.
6. (3 puntos) Una curva térmica se ajusta entre 0 y 5 min con una base polinomial. El RMSE de validación es bajo. Explica por qué no puedes garantizar una extrapolación a 20 min, propone una base física para un enfriamiento de Newton con tasa conocida e indica qué parámetros son lineales y cuáles dejarían de serlo si la tasa fuera desconocida.

## Clave y distribución de puntos

1. $\binom{7}{3}=35$ (1.5); base $(1,x_1,x_2,x_1^2,x_1x_2,x_2^2)$ (1); los coeficientes se transforman según potencias y penalización cambia con escala (0.5).
2. Expandir el cuadrado alrededor de la media del predictor, anular términos cruzados (1.5); riesgos $0.01+0.25+0.16=0.42$ y $0.16+0.03+0.16=0.35$ (1); no se generaliza sin verificar diseño y distribución (0.5).
3. Gradiente y ecuación $(G+\lambda I)w=z$ (1); $w=(9/9.2,0.08/0.24)=(0.97826,0.33333)$ (1); factores $9/9.2,0.04/0.24$ (1); `alpha=10` y Hessiano definido positivo (1).
4. Derivar por signos y subgradiente en cero (1); $w=(0.9,0,0.2)$ (1); $z-w=(0.5,-0.2,0.5)$ satisface KKT (1); umbral máximo 1.4 y límite causal (1).
5. Prueba por grupos completos (1); pipeline y GroupKFold sobre desarrollo (1); dos ejemplos de fuga, como normalización global y ventanas de la misma planta repartidas (1).
6. No hay garantía fuera del dominio (1); base $(1,e^{-kt})$ y asíntota (1); amplitud e intercepto lineales, tasa no lineal si se estima conjuntamente (1).

## Proyecto adicional (rúbrica independiente /20)

- Diseño y partición por unidades: 5.
- Deducción y comparación de tres bases: 5.
- Validación reproducible y gráficos con unidades: 5.
- Interpretación de incertidumbre, extrapolación y límites: 5.

No se considera el material aprobado por haber descargado el paquete.
