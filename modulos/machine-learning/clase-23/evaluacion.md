# Evaluación — Clase 23

**90 minutos · 20 puntos · cálculo razonado y análisis experimental.** Resuelve sin consultar la clave; registra tu calificación solo después de corregir. Utiliza logaritmos naturales. Los datos son hipotéticos.

## Problema 1 — Modelo y pérdida (5 puntos)

Sea un detector con logit $z=-2+1.5x$. (a) Calcula la probabilidad para $x=2$ y sus odds (1). (b) Deduce la frontera para umbral 0.8 (1). (c) Deriva desde Bernoulli la BCE en términos de logits (2). (d) Explica cómo evaluar de manera estable la pérdida para $z=1000,y=0$ (1).

## Problema 2 — Optimización (5 puntos)

Para entradas $x=(-1,0,1)$, etiquetas $(0,1,1)$ e intercepto, usa parámetros iniciales cero. (a) Deduce el gradiente de la BCE media (2). (b) Calcula el Hessiano y un paso de Newton (2). (c) Explica por qué la convexidad no asegura la existencia del MLE sin regularización (1).

## Problema 3 — Clasificación y decisiones (5 puntos)

Un detector entrenado con prevalencia 0.5 asigna probabilidad 0.9 a una señal. En aplicación la prevalencia es 0.1, con condicionales de clase invariantes. (a) Corrige el posterior (2). (b) Con costo de omisión 4 y costo de falsa alarma 1, deduce el umbral y la decisión (2). (c) Explica por qué la corrección no modifica AUC si la transformación es estrictamente creciente (1).

## Problema 4 — Validez experimental (5 puntos)

Se tienen 40 plantas, 20 ventanas por planta y una etiqueta de tratamiento por planta. Se propone elegir grado de un polinomio y regularización mediante la exactitud de ventanas de test. (a) Identifica dos problemas (2). (b) Diseña una evaluación de generalización a plantas nuevas, incluyendo preprocesamiento y selección de hiperparámetros (2). (c) Propón dos métricas complementarias para probabilidades y clasificación bajo desbalance (1).

## Clave y rúbrica

1. (a) $z=1$, $p=0.73106$, odds $e=2.71828$. (b) $x=(2+\ln4)/1.5=2.25753$. (c) Producto de masas Bernoulli, logaritmo negativo y promedio; softplus menos etiqueta por logit. Otorga un punto por cada paso principal. (d) `logaddexp(0,1000)` es aproximadamente 1000, sin exponenciar 1000 directamente.
2. (a) $p=1/2$, $g=A^T(p-y)/3=(-1/6,-1/3)^T$. (b) $H=A^TA/12=\operatorname{diag}(1/4,1/6)$, paso $(2/3,2)^T$. (c) Separación completa implica ínfimo de pérdida cero sin minimizador finito.
3. (a) Odds iniciales 9, factor de prior 1/9, odds finales 1, posterior 0.5. (b) Umbral $1/(1+4)=0.2$, declarar positivo. (c) Orden de puntuaciones y empates permanecen idénticos.
4. (a) Fuga por unidades compartidas y selección usando test. (b) Reservar plantas completas, CV por grupos en entrenamiento, ajustar transformaciones dentro de fold y evaluar test una vez. (c) Por ejemplo log-loss y average precision, explicando que una mide probabilidades y la otra ranking de positivos; aceptar Brier, sensibilidad, precisión o ROC AUC con justificación adecuada.

**Criterio:** entrega unidades, supuestos y razonamientos; los redondeos razonables son válidos. La nota del proyecto adicional (rúbrica en teoría) se registra separadamente. Si obtienes menos de 14/20, repasa los apartados asociados a cada error y vuelve a resolver variantes.
