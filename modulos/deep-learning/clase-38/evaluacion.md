# Evaluación — Clase 38

**90 minutos · 20 puntos.** Resuelve sin consultar el notebook de soluciones. Se permite calculadora y NumPy para comprobar resultados después de la deducción. No requiere PyTorch. Justifica supuestos y unidades. Nivel de logro orientativo: 14/20. No se presume aprobación.

## Problemas

**1. Regularización (4 puntos).** Para una red con pérdida de datos $\hat R$, define los objetivos L1 y L2. Deriva el gradiente de L2 y el operador proximal de L1. Para $u=(-0.4,0.1,1.5)$ y $\eta\lambda=0.2$, calcula el resultado proximal L1. Explica por qué AdamW no equivale necesariamente a añadir L2 a Adam.

**2. Inicialización (4 puntos).** Para una capa ReLU 80→160 con pesos independientes centrados y varianza $s^2$, deriva la recurrencia del segundo momento bajo simetría de la preactivación. Calcula las varianzas Xavier y He fan-in. Determina el factor de propagación hacia delante con cada una. Explica la diferencia entre varianza y segundo momento.

**3. Dropout (4 puntos).** Para una activación de 5 y probabilidad de descarte 0.2, encuentra los valores posibles, sus probabilidades, esperanza y varianza bajo dropout invertido. Deriva la pérdida cuadrática esperada para una salida lineal con máscaras independientes. Explica por qué no es una igualdad universal para redes no lineales.

**4. Normalización y clipping (4 puntos).** Para $Z=[[1,2],[3,4],[5,6]]$, calcula BN por columna y LN por fila ignorando epsilon para los cálculos. Deduce por qué el gradiente de BN suma cero en cada columna. Recorta globalmente el gradiente $(6,8)$ a norma 3. Describe cómo cambian BN y dropout en evaluación.

**5. Diseño científico (4 puntos).** Se dispone de 40 muestras físicas, con 20 ventanas por muestra. Propón una división entrenamiento/validación/prueba por unidad; define la selección de checkpoint y una ablación que aísle dropout. Indica dos posibles fugas de información y cómo cuantificar incertidumbre del rendimiento.

## Rúbrica y clave de autocorrección

- 1: objetivos y derivada (1), proximal derivado (1), resultado $(-0.2,0,1.3)$ (1), explicación de precondicionamiento y decay (1).
- 2: deducción $q_l=80s^2q_{l-1}/2$ (2), Xavier $2/240=1/120$, He $2/80=1/40$ y factores 1/3 y 1 (1), distinción varianza/segundo momento (1).
- 3: salida 6.25 con probabilidad .8, cero con .2; media 5 y varianza 6.25 (2), pérdida esperada igual a pérdida sin máscara más $p/(1-p)\sum_j w_j^2h_j^2$ (1), alcance de la identidad (1).
- 4: BN por columna $(-\sqrt{3/2},0,\sqrt{3/2})$ y LN cada fila $(-1,1)$ (1), invariancia a traslaciones (1), clipping $(1.8,2.4)$ (1), estadísticas congeladas y dropout apagado en eval (1).
- 5: partición disjunta por unidades, p. ej. 24/8/8 (1), seleccionar por validación y restaurar checkpoint (1), ablación con mismos datos/arquitectura/presupuesto (1), dos fugas y bootstrap agrupado o repeticiones independientes adecuadas (1).

## Proyecto adicional — 20 puntos

Simula señales periódicas con ruido e identidad de unidad. Usa un MLP y compara un modelo base con dos variantes de regularización, separando por unidad y seleccionando por validación. Reporta la métrica en unidades físicas, curvas, norma de gradientes, coste, dispersión entre semillas y limitaciones. La prueba se usa al final. Puedes reutilizar NumPy de la clase 37 o usar PyTorch de la práctica F. Si usas NumPy, implementa L2 y parada y declara qué técnicas no probaste.

Rúbrica: diseño experimental y partición (5), implementación reproducible (5), comparaciones y diagnóstico (5), interpretación física, incertidumbre y límites (5). Guarda los resultados en tu cuaderno y registra tu nota en progreso.md cuando termines.
