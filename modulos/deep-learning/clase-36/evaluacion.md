# Evaluación — Clase 36

**Duración sugerida: 90 minutos · 20 puntos · Sin consultar las soluciones.** Usa notación consistente, justifica las respuestas y comprueba las dimensiones. La calificación se registra personalmente, no la asigna el instalador.

## Parte A: fundamentos (8 puntos)

1. (2 puntos) Un perceptrón tiene pesos aumentados $(1,-1,2)$ y recibe $x=(2,1)$ con etiqueta −1. Calcula su margen y la actualización con tasa 0.5. Demuestra que el margen aumenta.
2. (3 puntos) Demuestra la contradicción de las cuatro desigualdades de XOR para un separador afín y construye una red ReLU con dos unidades ocultas que lo represente sobre entradas binarias.
3. (3 puntos) Considera una red 3→5→4→2. Calcula sus parámetros y formas para un lote de 16 filas. Demuestra el colapso a una transformación afín si no hay activaciones no lineales.

## Parte B: representación y aprendizaje (8 puntos)

4. (3 puntos) Construye un interpolante ReLU para $x^2$ en $[0,3]$ con nodos 0,1,2,3. Calcula el error en 1.5 y la cota uniforme. Explica por qué no es una prueba de convergencia de entrenamiento.
5. (2 puntos) Calcula la BCE para $z=2,y=0$, su derivada y la probabilidad correspondiente. Explica cómo evitar overflow numérico.
6. (3 puntos) Demuestra que permutar dos unidades ocultas y sus pesos de salida conserva el resultado. Explica la diferencia entre identificar una función e identificar sus parámetros.

## Parte C: diseño experimental (4 puntos)

7. Una red analiza veinte ventanas de cada una de 40 plantas. (a) Propón una división independiente según el objetivo de generalizar a nuevas plantas (2 puntos). (b) Explica cómo comparar una red con una base física, incluyendo selección de arquitectura, métricas y limitaciones de extrapolación (2 puntos).

## Clave y criterios (consultar después)

1. Logit $1-2+2=1$, margen −1. Actualización $(0.5,-2,1.5)$, logit −2, margen 2; incremento 3 (1 punto cálculo inicial, 1 actualización y verificación).
2. Las dos sumas de logits son iguales por afinidad, pero deberían tener signos opuestos (1.5). $s=x_1+x_2$, $r(s)-2r(s-1)$ produce XOR (1.5).
3. $5(3+1)+4(5+1)+2(4+1)=54$ (1). Formas $(16,5),(16,4),(16,2)$ (1). Producto matricial y sesgo efectivo (1).
4. Pendientes 1,3,5: $g(x)=x+2r(x-1)+2r(x-2)$ (1.5); $g(1.5)=2.5$, error 0.25, cota 0.25 (1); construcción no es entrenamiento (0.5).
5. $p=0.880797$, BCE 2.126928, derivada 0.880797 (1.5); `logaddexp(0,z)-y*z` (0.5).
6. Permutar columnas de pesos por filas y sesgos, junto con filas de la matriz siguiente (2); simetrías impiden identificación única (1).
7. Reservar plantas completas, verificar clases y no solapamiento; preprocesamiento entrenado sin prueba (2). Seleccionar con validación por grupos; comparar sobre prueba idéntica, reportar métricas por planta y ventana, incertidumbre y extrapolación (2).

## Proyecto integrador (adicional, rúbrica /20)

Diseña una simulación de dos sensores donde el estado dependa de una interacción no lineal. Entrena una regresión logística, una regresión logística con característica producto y una MLP. Separa unidades completas; fija el protocolo de selección antes de evaluar. Entrega un notebook y un informe breve con arquitectura, parámetros, resultados y limitaciones. Rúbrica: modelo físico y supuestos 4; deducción y arquitectura 4; implementación reproducible 4; protocolo de evaluación 5; interpretación y límites 3. No se premia obtener la máxima exactitud a costa de un diseño incorrecto.
