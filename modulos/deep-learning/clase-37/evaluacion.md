# Evaluación — Clase 37

**20 puntos · 90 minutos.** Resuelve primero sin consultar las soluciones. Justifica las formas matriciales y los supuestos. Se permite calculadora y NumPy para la sección práctica.

## Preguntas

1. (4 puntos) Para $u=wx$, $z=u+b$, $J=z^2+u$, con $w=2,x=3,b=-4$, calcula el forward y los tres adjuntos de parámetros/entrada. Explica cómo se acumula el gradiente de $u$.
2. (4 puntos) Para una red 3→5→2 con lote de ocho observaciones y CE multiclase, indica las formas de matrices y adjuntos. Deduce los gradientes de peso y sesgo para una capa afín mediante diferenciales. Incluye L2 solamente en los pesos.
3. (4 puntos) Si $n=200$, $\operatorname{tr}(C)=12$, $B=40$, calcula el error cuadrático del gradiente con y sin reemplazo. ¿Cuántos pasos por época hay? Explica por qué los lotes barajados no son condicionalmente independientes durante el entrenamiento.
4. (4 puntos) Implementa una comprobación mediante diferencias centrales para una red tanh de dos capas y salida binaria. Usa dos tamaños de paso y reporta error relativo. Explica qué cambia cerca de una discontinuidad de la derivada de ReLU.
5. (4 puntos) Diseña la evaluación de un modelo de señales de 30 plantas con veinte ventanas cada una. Define objetivo por planta o ventana, particiones, escalado, métrica y criterio de selección. Justifica por qué menor pérdida de entrenamiento no demuestra generalización.

## Clave y rúbrica (consultar después)

1. $u=6,z=2,J=10$; adjuntos: $\bar z=4,\bar u=5,\bar w=15,\bar x=10,\bar b=4$. Un punto por forward, acumulación, gradientes de w/x, gradiente de b.
2. W1 3×5, W2 5×2, b1 5, b2 2; adjuntos 8×5 y 8×2. $\Delta_2=(p-y)/8$. Gradiente $A^T\Delta+\lambda W$, sesgo suma de filas; recurrencia $(\Delta W^T)\odot\phi'$. Un punto por formas, salida, diferencial/gradientes y recurrencia.
3. Con reemplazo 0.3; sin reemplazo $0.3(160/199)\approx0.241206$. Cinco pasos. Un punto por cada cálculo y por razonamiento de dependencia.
4. Un punto por mantener lote y parámetros fijos, uno por perturbaciones y restauración, uno por error relativo con dos pasos, uno por explicación de truncamiento/redondeo y puntos no suaves. No se exige un valor exacto si la prueba es coherente.
5. Un punto por unidad y objetivo, uno por disyunción de plantas, uno por escalado/selección exclusivamente en desarrollo, uno por métrica adecuada y límites de interpretación.

## Proyecto adicional (rúbrica independiente, 20 puntos)

Simulación de oscilador o estados físicos: 4 puntos diseño y datos; 4 derivación e implementación; 4 gradcheck y experimentos de optimización; 4 evaluación por unidades y referencia; 4 reproducibilidad, interpretación y limitaciones. No se presume nota ni aprobación; registra tu resultado tras resolverlo.
