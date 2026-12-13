# Clase 39 — Evaluación y proyecto

**Duración orientativa: 90 minutos. Nota: 20 puntos.** Realiza primero sin consultar las soluciones; justifica dimensiones y convenciones. Se permite calculadora. El proyecto tiene una rúbrica independiente de 20 puntos.

## Examen

1. **Correlación (3 puntos).** Para entrada de filas (1,2,0), (3,1,2), (0,2,1) y kernel de filas (1,-1), (2,0), calcula los cuatro elementos de la correlación válida. Calcula el primer elemento de la convolución válida. Explica la diferencia. (2 cálculo, 1 justificación.)
2. **Geometría (3 puntos).** Entrada 64×48, kernel 5×3, dilatación 1×2, padding simétrico 2×2, stride 2×3. Determina extensión efectiva y forma de salida; explica el piso. (1 extensión, 2 forma.)
3. **Campo receptivo (3 puntos).** Tres capas de tamaños 3, 2 y 5, strides 1, 2 y 1, dilataciones 1, 1 y 2. Determina extensión y salto en cada capa. ¿El campo teórico equivale al efectivo? (2 cálculo, 1 explicación.)
4. **Canales y gradientes (4 puntos).** Una convolución 3→12, kernel 3×3 y sesgo. Cuenta parámetros. Para x=(2,1,3), k=(1,-2), adjunto (3,4), calcula gradientes de entrada, pesos y sesgo. (1 parámetros, 3 gradientes.)
5. **Muestreo y simetría (3 puntos).** Una señal a 800 Hz se decima por cuatro. ¿Cuál es la frecuencia alias de un coseno de 150 Hz? Distingue equivariancia e invariancia y explica un fallo producido por stride. (1 alias, 2 simetrías.)
6. **Diseño experimental (4 puntos).** 30 aperturas de cada orientación, cinco mediciones por apertura. Propón una división 60/20/20 estratificada por unidades, un control físico, una métrica y una prueba de robustez; explica por qué la rotación de 90 grados requiere cambiar etiqueta. (1 partición, 1 control, 1 métrica/robustez, 1 justificación.)

## Pauta de autocorrección

1. Correlación: filas (5,4), (2,3). Primer elemento de convolución: $0(1)+2(2)-1(3)+1(1)=2$. La convolución invierte el kernel en ambas direcciones.
2. Extensión 5×5. Altura $1+\lfloor(64+4-5)/2\rfloor=32$; anchura $1+\lfloor(48+4-5)/3\rfloor=16$. El último inicio debe caber en la entrada extendida.
3. Campos 3, 4, 20; saltos 1, 2, 2. Caja teórica de posibles dependencias, no distribución real de influencia.
4. Parámetros $12(27+1)=336$. Gradiente de pesos $(10,15)$; de entrada $(3,-2,-8)$; sesgo 7. Se acumulan las ventanas que comparten una entrada o peso.
5. Frecuencia nueva 200 Hz, alias 50 Hz. Equivarianza significa transformación correspondiente de salida; invariancia significa salida idéntica. Stride cambia fase de la rejilla y solo preserva ciertos desplazamientos.
6. 36 aperturas de entrenamiento (18 por clase), 12 de validación, 12 de prueba; 180/60/60 mediciones. Control posible: descriptor de autocorrelación horizontal/vertical. Exactitud balanceada, más sensibilidad por clase; probar niveles de ruido o desplazamiento no usados en entrenamiento. Rotar cambia orientación.

## Proyecto integrador — 20 puntos adicionales

Diseña y ejecuta la comparación de una CNN, una MLP y un descriptor físico simple, para orientaciones de aperturas o pulsos acústicos simulados. Debes usar datos propios sintéticos o mediciones autorizadas. Separa unidades, no ventanas. Guarda semillas, configuración, curvas de validación y resultados reservados; incorpora al menos una prueba de desplazamiento o ruido fuera de distribución. Discute qué información el modelo de medición no puede identificar y qué limitaciones tiene el resultado. No uses prueba para decidir arquitectura.

| Criterio | Puntos |
|---|---:|
| Fenómeno, modelo de observación y unidades | 4 |
| Partición independiente y control físico | 4 |
| Arquitectura, cálculo de formas, campo y parámetros | 4 |
| Entrenamiento reproducible y métricas reservadas | 4 |
| Robustez, discusión y límites de inferencia | 4 |

Registra tus notas en progreso.md solo cuando completes la actividad.
