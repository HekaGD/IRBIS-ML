# Evaluación — Clase 21

**Duración sugerida:** 90 minutos. **Puntuación:** 20. Resuelve sin consultar las soluciones y registra tu resultado privado. La evaluación mide razonamiento, cálculo, diseño e interpretación. Los datos son sintéticos.

## Enunciados

1. (4 puntos) Para las observaciones de un sensor $x=(0,1,2,3)$, $y=(2,4,5,9)$, deduce las fórmulas de pendiente e intercepto a partir de la pérdida cuadrática. Calcula ambos parámetros, los residuos y el RSS. Verifica las dos ecuaciones normales escalares.
2. (4 puntos) Construye el diseño para $s=s_0+v_0t+at^2/2$ con $t=(0,1,2,3)$ y $s=(1,5,15,31)$, en SI. Resuelve los parámetros. Demuestra que el Hessiano es semidefinido positivo y explica cuándo el mínimo es único. ¿Qué ocurre al agregar otra columna $t$?
3. (4 puntos) En un experimento con $n=12$, $p=2$ y $RSS=0.5$ N², calcula la estimación insesgada de varianza. Para $\bar x=0.10$ m y $S_{xx}=0.04$ m², calcula el error estándar de la pendiente. Si la pendiente estimada es 20 N/m y el cuantil Student es 2.228, calcula su intervalo del 95 %. Explica por qué el intervalo predictivo de una observación es más ancho que el de la media.
4. (4 puntos) Dos sensores registran la misma magnitud con valores 5 y 8, desviaciones estándar 1 y 3, independientes y conocidas. Deduce el estimador ponderado y su varianza. Compara con la media ordinaria. Explica cómo cambiaría el procedimiento si el ruido fuera correlacionado.
5. (4 puntos) Se registran 20 ventanas por cada una de 30 plantas, y se desea predecir la respuesta de plantas nuevas. Describe una estrategia de partición y de preprocesamiento sin fuga. Explica por qué un R² alto de entrenamiento no basta, y qué comprobaciones de residuos y unidades realizarías antes de interpretar el coeficiente de humedad.

## Clave razonada — consulta después de resolver

1. (1) Derivadas nulas: suma de residuos y suma de productos entrada-residuo cero. (1) Medias 1.5 y 5, $S_{xx}=5$, $S_{xy}=11$, pendiente 2.2, intercepto 1.7. (1) Predicciones 1.7, 3.9, 6.1, 8.3; residuos 0.3, 0.1, −1.1, 0.7; RSS=1.8. (1) Suma cero y producto con x cero. Si hay un error aritmético aislado, conservar crédito por la deducción correcta.
2. (1) Filas $(1,t,t^2/2)$, tres columnas. (1) Diferencias 4,10,16; aceleración 6 m/s², velocidad inicial 1 m/s, posición inicial 1 m. (1) $v^THv=\|Xv\|^2/n\ge0$; rango completo implica positividad estricta y mínimo único. (1) La columna duplicada introduce núcleo; solo se identifica la suma de sus coeficientes.
3. (1) $s^2=0.5/10=0.05$ N². (1) Error estándar $\sqrt{0.05/0.04}=1.1180$ N/m. (1) IC $20\pm2.228(1.1180)$, aproximadamente [17.509,22.491] N/m. (1) El predictivo incluye la varianza de una lectura futura además de la incertidumbre de los coeficientes. Requiere normalidad e independencia, diseño conocido y varianza común para esta fórmula exacta.
4. (1) Pesos proporcionales a 1 y 1/9, normalizados 0.9 y 0.1. (1) Estimación 5.3, varianza 0.9. (1) Media ordinaria 6.5, varianza 2.5. (1) GLS con matriz completa de covarianza positiva definida y blanqueamiento por Cholesky; no se pueden ignorar los términos fuera de la diagonal.
5. (1) Separar plantas completas para entrenamiento, validación y prueba. (1) Ajustar escaladores y selección de características solo con entrenamiento; prueba final intacta. (1) Reportar RMSE/MAE en prueba por grupo y comparar referencia, no confiar en R² de entrenamiento. (1) Examinar curvatura, heterocedasticidad, observaciones influyentes, temperatura/confusión, unidades y límites de interpretación causal.

## Rúbrica del proyecto (práctica adicional)

| Criterio | Puntos |
|---|---:|
| Hipótesis física y diseño reproducible | 4 |
| Deducciones, unidades y solución estable | 5 |
| Incertidumbre y diagnóstico de residuos | 4 |
| Evaluación sin fuga y comparación justa | 4 |
| Interpretación crítica y limitaciones | 3 |

Meta orientativa 14/20 en evaluación y proyecto; revisa los apartados correspondientes si no alcanzas la meta. No se presume aprobación por tener la clase instalada.
