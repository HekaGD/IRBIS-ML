# Evaluación — Clase 30

**Duración orientativa: 90 minutos. Puntaje: 20.** Calculadora y formulario propio permitidos. Realiza primero la evaluación sin consultar las soluciones. No se presume aprobación por haber instalado el material.

## Problemas

1. **AdaBoost (4 puntos).** Cinco observaciones equiponderadas. El aprendiz falla en una. Deduce el coeficiente óptimo a partir de la pérdida exponencial (1.5), calcula el factor de reducción de pérdida (1), los nuevos pesos de las observaciones (1) y explica qué sucede con error 0.5 (0.5).
2. **Boosting cuadrático (4 puntos).** Datos $y=(1,3,7,9)$ e inicialización constante. Divide los dos primeros y dos últimos casos. Calcula inicialización, residuos y medias por hoja (1.5), predicciones con tasa 0.5 (1), SSE anterior y posterior (1), e interpreta la reducción (0.5).
3. **Clasificación logística (4 puntos).** Deduce gradiente y Hessiano de $\ell=\log(1+e^F)-yF$ (2). Una hoja contiene etiquetas 1,1,0 con probabilidades iniciales 0.5. Calcula el paso Newton (1) y la probabilidad después de aplicar tasa 0.1 (1).
4. **Segundo orden (4 puntos).** Una hoja candidata tiene $G_L=2,H_L=2,G_R=-3,H_R=1,\lambda=1,\gamma=0.25$. Deduce el peso óptimo por hoja (1.5), calcula pesos y ganancia (2), y explica si la división mejora el objetivo aproximado (0.5).
5. **Diseño experimental (4 puntos).** Tienes 60 plantas, 20 ventanas por planta, algunas etiquetas potencialmente erróneas y quieres generalizar a plantas nuevas. Propón partición de entrenamiento, validación y prueba (1.5), selección de tasa, profundidad y número de árboles (1), métricas probabilísticas y discriminativas (0.75), y una estrategia ante etiquetas dudosas sin usar prueba para reajustar (0.75).

## Clave y rúbrica

1. $e=0.2$; $Z(a)=0.8e^{-a}+0.2e^a$, derivada cero en $a=\frac12\ln4=0.693147$, $Z=0.8$. Peso del error 0.5 y de cada acierto 0.125. Con $e=0.5$, $a=0$ y la pérdida no cambia. Aceptar convención de voto doble solo si se explica la actualización coherente.
2. Media 5; residuos −4,−2,2,4; hojas −3 y +3; predicciones 3.5,3.5,6.5,6.5. SSE inicial 40, posterior 13. La reducción 27 corresponde a $2(\nu-\nu^2/2)(2\cdot9+2\cdot9)$; entrenamiento no implica generalización.
3. $g=\sigma(F)-y$, $h=p(1-p)$. Sumas −0.5 y 0.75, paso 2/3; nuevo logit 0.0666667, probabilidad 0.51666. Se trata de una aproximación local.
4. Derivar $G_j+(H_j+\lambda)w_j=0$. Pesos −2/3 y 1.5; ganancia $\frac12(4/3+9/2-1/4)-0.25=2.5416667$. Positiva: mejora el objetivo de Taylor, no garantiza reducción exacta en una pérdida no cuadrática.
5. Separar plantas completas para prueba; usar CV agrupada en entrenamiento y reservar prueba para la evaluación final; comparar combinaciones por log-loss o métrica predefinida; informar Brier, log-loss y exactitud balanceada (o AUC y matriz de confusión); auditar etiquetas, estudiar sensibilidad y robustez dentro de entrenamiento. Aceptar otras estrategias coherentes con la independencia y el objetivo.

Criterio transversal: otorgar crédito parcial por derivación válida aunque exista error aritmético posterior. No descontar dos veces un mismo error propagado. Meta sugerida: 14/20; si no alcanzas la meta, revisa las secciones de la teoría asociadas al problema y repite con otros números.

## Proyecto integrador adicional (20 puntos, separado de la evaluación)

Desarrolla la simulación de sensores propuesta en la teoría. Rúbrica: modelo generativo y supuestos físicos (4), partición y ausencia de fuga (4), comparación reproducible de cuatro modelos y selección en CV (4), métricas y gráficas correctamente interpretadas (4), limitaciones, incertidumbre y reproducibilidad (4). Entregar código, semillas, versiones, conclusiones y registro de los errores por unidad. No atribuir causalidad a importancia predictiva ni presentar datos sintéticos como reales.
