# Evaluación — Clase 26

**20 puntos · 90 minutos · Referencia de aprobación: 14/20.** No se registra una calificación automáticamente. Desarrolla los cálculos antes de mirar la clave.

1. (4 puntos) Para $w=(2,1)$, $b=-4$, $x=(3,1)$ y $y=+1$, calcula puntuación, margen funcional, margen geométrico y proyección. Explica por qué multiplicar los parámetros por 5 no altera la frontera.
2. (4 puntos) Dados $x=(-3,-1,3,5)$ y etiquetas $(-1,-1,1,1)$, deduce el margen duro óptimo, los soportes y el ancho. Explica la infactibilidad si agregas $x=3,y=-1$.
3. (4 puntos) Deriva el dual del margen suave, incluyendo las dos restricciones de caja y la igualdad. Explica las condiciones KKT de un soporte libre.
4. (4 puntos) Para $x=\pm1$ y etiquetas iguales al signo, resuelve el dual con $C=0.3$. Halla los pesos, un intercepto válido, holguras y brecha primal-dual. ¿Es único el intercepto?
5. (4 puntos) Se registran diez ventanas de cada una de 40 plantas. Diseña una evaluación de generalización a plantas nuevas para una SVM lineal y regresión logística. Explica escalado, selección de C, prueba final, métricas ante desbalance y una limitación física. ¿Por qué no debe interpretarse el score SVM como probabilidad?

## Clave y criterios

1. (1 por puntuación y margen funcional; 1 por distancia; 1 por proyección; 1 por invariancia.) $f=3,m=3,\gamma=3/\sqrt5$, proyección $(1.8,0.4)$. Escalar por 5 conserva los ceros y el cociente de distancia.
2. (2 por deducción; 1 por soportes y ancho; 1 por contradicción.) $w=1/2,b=-1/2$, soportes $-1,3$, ancho 4. El mismo punto con dos etiquetas impone restricciones incompatibles.
3. (1 por Lagrangiano; 1 por estacionariedad; 1 por dual y restricciones; 1 por complementariedad.) $w=\sum_i\alpha_i y_i x_i$, $\sum_i\alpha_i y_i=0$, $C-\alpha_i-\mu_i=0$. Maximizar $\sum_i\alpha_i-\frac12\alpha^TQ\alpha$, con $0\le\alpha\le C$. Para $0<\alpha_i<C$, $\xi_i=0,m_i=1$.
4. (1 por multiplicadores; 1 por w e intercepto; 1 por holgura y objetivo; 1 por intervalo.) $\alpha_1=\alpha_2=0.3,w=0.6,b=0,\xi=(0.4,0.4)$; $P=D=0.42$. El intervalo admisible de b es $[-0.4,0.4]$.
5. (1 por grupos; 1 por pipeline y selección; 1 por prueba final y métricas; 1 por limitaciones y calibración.) Reservar plantas completas, seleccionar en folds agrupados únicamente sobre entrenamiento, ajustar escalador dentro de cada fold, reportar matriz de confusión, exactitud balanceada y sensibilidad/especificidad. Explicar que las puntuaciones no son posteriores sin calibración y que resultados sintéticos no validan el mecanismo real.

## Proyecto adicional (rúbrica formativa, /20 separada)

- 4: modelo físico, unidades, generación y supuestos explícitos.
- 4: particiones agrupadas sin fugas, baseline y selección de C.
- 4: comparación de modelos y métricas sobre prueba intacta.
- 4: análisis de soportes, errores y característica física adicional.
- 4: reproducibilidad, gráficas y límites de generalización.

Registra tu calificación y observaciones en el progreso solo después de completar el trabajo.
