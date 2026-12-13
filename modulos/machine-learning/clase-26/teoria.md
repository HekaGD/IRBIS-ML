# Clase 26 — Máquinas de vectores de soporte y margen máximo

**Módulo II · Unidad 8 · SVM y métodos kernel**

## 0. Ruta de aprendizaje

Esta clase conecta la geometría de las clases 5–8, la optimización convexa de las clases 11–12 y la clasificación de las clases 23–25. El objetivo no es memorizar una llamada a `SVC`, sino entender por qué se construye un hiperplano, qué determina su posición, qué ocurre ante datos contradictorios y cómo verificar que una solución numérica satisface el problema matemático. Trabaja primero con lápiz y papel, luego ejecuta [el laboratorio](laboratorio.ipynb), resuelve [los ejercicios](ejercicios.ipynb) y contrasta tus respuestas con [las soluciones](soluciones.ipynb). Reserva 12–14 horas, incluyendo la [evaluación](evaluacion.md) y el proyecto. Las fuentes principales se encuentran en [referencias](referencias.md). Todos los datos experimentales de esta clase son sintéticos.

## 1. Del clasificador lineal al margen máximo

Considera un instrumento que registra un par de características de una señal acústica: energía en dos bandas, o amplitud y duración de un pulso. Queremos distinguir dos regímenes físicos. Representamos cada observación por $x_i\in\mathbb R^d$ y la etiqueta por $y_i\in\{-1,+1\}$. Si originalmente las clases son 0 y 1, la transformación $y=2c-1$ permite trabajar con esta notación. En una SVM lineal definimos

$$f(x)=w^Tx+b,\qquad \hat y=\operatorname{sign}(f(x)).$$

Para el caso de empate se puede definir una regla explícita. La magnitud de la puntuación no es una probabilidad. En contraste, la regresión logística modela $P(Y=1\mid x)$ a través de la sigmoide. KNN utiliza relaciones locales; la SVM busca una separación global en el espacio de representación. Ningún método es universalmente superior. La pregunta es qué hipótesis acerca del sistema se ajustan a las observaciones y al objetivo de generalización.

Si las clases son separables existen infinitos hiperplanos que clasifican bien todos los datos. ¿Cuál elegir? La SVM maximiza una separación geométrica respecto a las observaciones más próximas al hiperplano. Esta regla tiene una motivación de robustez ante pequeñas perturbaciones y una interpretación de regularización. No significa que el fenómeno físico tenga una frontera perfectamente abrupta, ni que la mayor separación de entrenamiento garantice automáticamente el menor error futuro.

## 2. Hiperplanos y distancias

Sea $H=\{x:w^Tx+b=0\}$, con $w\ne0$. Si $u,v\in H$, entonces $w^T(u-v)=0$: el vector $w$ es normal al hiperplano. En dimensión dos, $H$ es una recta; en tres, un plano; en dimensión $d$, un subespacio afín de dimensión $d-1$. Para proyectar $x$ sobre $H$ buscamos $x_H=x-tw$. Imponer la ecuación de $H$ da $w^Tx-t\|w\|^2+b=0$, de donde

$$x_H=x-\frac{w^Tx+b}{\|w\|^2}w,\qquad d(x,H)=\frac{|w^Tx+b|}{\|w\|}.$$

La distancia con signo es $f(x)/\|w\|$. Esta deducción también demuestra que el segmento de menor distancia es ortogonal: cualquier otro punto del hiperplano difiere de $x_H$ por un vector ortogonal a $w$, y Pitágoras aumenta la distancia cuadrada. En espacios de características con distintas unidades, la distancia depende de la representación: sumar diferencias de voltios y hercios sin normalización no tiene interpretación física inmediata.

**Ejemplo 1.** Para $w=(3,4)$, $b=-10$ y $x=(4,2)$, se tiene $f(x)=10$, $\|w\|=5$, $d=2$ y $x_H=(2.8,0.4)$. Comprueba $3(2.8)+4(0.4)-10=0$. Si multiplicamos todos los parámetros por 2, la puntuación se duplica pero la distancia sigue siendo 2.

![Proyección ortogonal y márgenes](figuras/01-geometria.png)

## 3. Margen funcional y margen geométrico

Definimos el margen funcional de una observación como $m_i=y_if(x_i)$ y el geométrico como $\gamma_i=m_i/\|w\|$. Un margen funcional positivo significa clasificación correcta; un margen negativo significa error. La etiqueta aparece porque interesa una distancia orientada hacia el lado correcto. La transformación $(w,b)\mapsto(cw,cb)$ para $c>0$ no cambia las clases, aunque multiplica los márgenes funcionales por $c$. Por eso maximizar directamente $\min_i m_i$ sin normalización carece de sentido: podemos hacerlo arbitrariamente grande sin mover el hiperplano.

El margen geométrico mínimo es $\gamma=\min_i\gamma_i$. En un conjunto estrictamente separable, este valor es positivo. El problema máximo margen busca la orientación y traslación que lo maximizan. Podemos fijar la escala de los parámetros imponiendo que el menor margen funcional sea 1. Entonces las rectas o hiperplanos $f(x)=-1$ y $f(x)=1$ delimitan la banda, cada uno a distancia $1/\|w\|$ del centro. Usaremos la palabra **semimargen** para $1/\|w\|$ y **ancho de la banda** para $2/\|w\|$. No los confundas.

**Ejemplo 2.** Con $w=(2,0)$ y $b=-1$, la frontera es $x_1=0.5$; los márgenes están en $x_1=0$ y $x_1=1$. El semimargen es 0.5, el ancho es 1. Una observación de clase positiva con $x_1=0.75$ es correctamente clasificada, pero se encuentra dentro de la banda: su margen funcional es 0.5.

## 4. Problema primal de margen duro

Si hay separación estricta, reescalamos una solución separadora por el inverso de su margen funcional mínimo. Las restricciones quedan $y_i(w^Tx_i+b)\ge1$. Maximizar el semimargen equivale a minimizar la norma de $w$, y minimizar la norma equivale a minimizar su cuadrado. El factor $1/2$ simplifica las derivadas:

$$\begin{aligned}\min_{w,b}\quad &\frac12\|w\|^2\\\text{sujeto a}\quad &y_i(w^Tx_i+b)\ge1,\quad i=1,\ldots,n.\end{aligned}$$

El Hessiano del objetivo respecto a $(w,b)$ es diagonal por bloques $(I,0)$, semidefinido positivo. Todas las restricciones son afines. Por ello cualquier óptimo local es global. El peso $w$ óptimo es único cuando existe una solución: si dos pesos diferentes minimizaran el objetivo, su promedio sería factible y la estricta convexidad en $w$ produciría un valor menor. No se deduce por este argumento unicidad de $b$. En conjuntos con ambas clases y margen duro factible, las restricciones ajustadas de ambas clases fijan el intercepto óptimo. Una condición necesaria es que las envolventes convexas de las dos clases sean disjuntas.

**Ejemplo 3.** Entrenamos con puntos unidimensionales $x=(-3,-1,1,4)$, etiquetas $(-1,-1,1,1)$. Las restricciones de los dos puntos interiores exigen $w-b\ge1$ y $w+b\ge1$. Sumando, $w\ge1$. El mínimo es $w=1,b=0$, ancho 2. Los puntos exteriores no cambian la solución. Si agregamos $x=0.5,y=+1$, el nuevo centro es $-0.25$ y el ancho es 1.5, con $w=4/3,b=1/3$.

![Separadores y banda de margen máximo](figuras/02-margen.png)

## 5. Dualidad mediante multiplicadores de Lagrange

Recuerda la Clase 12: para restricciones $g_i(z)\le0$ agregamos multiplicadores no negativos. Aquí $g_i=1-y_if_i$. El lagrangiano es

$$\mathcal L(w,b,\alpha)=\tfrac12 w^Tw+\sum_i\alpha_i(1-y_i(w^Tx_i+b)),\quad \alpha_i\ge0.$$

Derivar respecto a $w$ y $b$ da

$$w=\sum_i\alpha_i y_i x_i,\qquad \sum_i\alpha_i y_i=0.$$

Si la segunda igualdad no se cumple, el ínfimo respecto a $b$ es $-\infty$; si se cumple, el término lineal en $b$ desaparece. Sustituye la primera igualdad en el lagrangiano. El término cuadrático aporta la mitad de la suma doble; el término lineal en $w$ resta la suma doble completa. Se obtiene

$$\max_{\alpha\ge0}\ W(\alpha)=\sum_i\alpha_i-\tfrac12\sum_{ij}\alpha_i\alpha_jy_iy_j x_i^Tx_j,\qquad y^T\alpha=0.$$

La matriz $Q$ con entradas $Q_{ij}=y_i y_j x_i^Tx_j$ es semidefinida positiva, porque $v^TQv=\|\sum_i v_i y_i x_i\|^2\ge0$. El objetivo dual es cóncavo. Si existe separación estricta podemos reescalar para satisfacer estrictamente las restricciones, de modo que se cumple Slater y no hay brecha de dualidad. La igualdad de valores óptimos ofrece una forma de verificar un resultado numérico independientemente de la estrategia de entrenamiento.

**Ejemplo 4.** Para los puntos $(-1,-1)$ y $(1,+1)$ en notación $(x,y)$, la igualdad dual exige $\alpha_1=\alpha_2=a$. El objetivo es $2a-2a^2$. Derivando, $a=1/2$. Así $w=1$, y las dos restricciones dan $b=0$. Los valores primal y dual son ambos 0.5.

## 6. Condiciones KKT y vectores de soporte

Las condiciones necesarias y suficientes en el problema convexo regular son: factibilidad primal, factibilidad dual, estacionariedad y holgura complementaria,

$$\alpha_i(y_if_i-1)=0.$$

Si $m_i>1$, necesariamente $\alpha_i=0$. Si $\alpha_i>0$, entonces $m_i=1$. Una observación sobre el margen puede tener multiplicador cero por degeneración; estar sobre la banda no garantiza multiplicador estrictamente positivo. Definimos vectores de soporte como las observaciones con multiplicador no nulo (en cálculo numérico se utiliza tolerancia). El peso depende solamente de ellas. Para recuperar el intercepto en margen duro, cualquier vector de soporte da $b=y_i-w^Tx_i$. Promediar candidatos suele reducir pequeñas discrepancias numéricas. Aunque los puntos lejanos no aparezcan explícitamente en esta fórmula, cambiar el conjunto de entrenamiento puede modificar qué puntos son de soporte.

**Ejemplo 5.** Añadir al ejemplo 4 los puntos $x=-4,+5$ con las etiquetas correctas no modifica la solución. Sus márgenes funcionales son 4 y 5, por lo que sus multiplicadores son cero. En cambio, quitar $x=1$ cambia el hiperplano: las restricciones activas pasarían a depender de $x=-1$ y $x=5$. Esta es una diferencia esencial respecto a la regresión logística, en la cual las observaciones finitas generalmente contribuyen al gradiente.

![Multiplicadores y márgenes de las observaciones](figuras/03-dual.png)

## 7. Geometría de las envolventes convexas

Sea $A=\operatorname{conv}\{x_i:y_i=1\}$ y $B=\operatorname{conv}\{x_i:y_i=-1\}$. En margen duro, la separación de las dos envolventes es igual al ancho máximo de banda. Sean $a\in A,b_0\in B$ los puntos de mínima distancia. Por optimalidad sobre cada conjunto convexo, $(a-b_0)^T(a'-a)\ge0$ para todo $a'\in A$ y $(a-b_0)^T(b'-b_0)\le0$ para todo $b'\in B$. El hiperplano perpendicular a $a-b_0$ que pasa por su punto medio separa ambas envolventes. Ningún separador puede obtener una banda mayor que $\|a-b_0\|$, pues la diferencia de sus proyecciones está acotada por Cauchy–Schwarz. Esta construcción explica por qué un vector de soporte no siempre es el punto euclídeamente más cercano de la otra clase: la distancia relevante puede involucrar combinaciones convexas.

**Ejemplo 6.** Los segmentos positivos entre $(2,-1)$ y $(2,1)$ y negativos entre $(-1,-2)$ y $(-1,2)$ tienen distancia 3. La frontera es $x_1=0.5$, $w=(2/3,0)$, $b=-1/3$. Los puntos más cercanos no son únicos, pero el peso sí. Si las envolventes se intersectan, no existe margen duro estrictamente positivo.

## 8. Margen suave y variables de holgura

En experimentos reales hay superposición, errores de etiqueta y ruido. Imponer separación estricta puede ser imposible o producir una solución extremadamente sensible a puntos atípicos. Introducimos holguras $\xi_i\ge0$:

$$\min_{w,b,\xi}\ \frac12\|w\|^2+C\sum_i\xi_i,\qquad y_if_i\ge1-\xi_i,\quad C>0.$$

El problema es factible aun cuando dos observaciones idénticas tengan etiquetas opuestas. Por ejemplo $w=0,b=0,\xi_i=2$ satisface estrictamente todas las desigualdades. Slater garantiza dualidad fuerte. La constante $C$ controla el costo relativo de las violaciones. Con $C$ grande se penaliza más el error de entrenamiento; con $C$ pequeño se favorece una norma pequeña y una banda nominal amplia. La banda no necesita estar vacía: las observaciones pueden caer dentro de ella o incluso al lado incorrecto.

**Ejemplo 7.** Sean los márgenes $m=(1.8,1,0.4,0,-0.3)$. Las holguras mínimas son $(0,0,0.6,1,1.3)$, suma 2.9. Un margen cero es un punto sobre la frontera. La holgura mayor que 1 implica clasificación incorrecta. Si $\|w\|=2$ y $C=0.5$, el objetivo primal vale $2+0.5(2.9)=3.45$.

![Efecto de C sobre las fronteras y vectores de soporte](figuras/04-margen-suave.png)

## 9. Pérdida hinge y regularización

Para $w,b$ fijos, el objetivo aumenta estrictamente con cada holgura; su valor mínimo factible es $\xi_i=\max(0,1-m_i)$. Eliminándolas obtenemos el problema equivalente

$$J(w,b)=\tfrac12\|w\|^2+C\sum_i\max(0,1-y_if_i).$$

La pérdida hinge es convexa porque es el máximo de dos funciones afines. Acota superiormente la pérdida de clasificación $\mathbf 1_{m\le0}$: para $m\le0$, hinge es al menos 1; para $m>0$ la pérdida 0–1 es cero. La pérdida 0–1 es discontinua y difícil de optimizar directamente. Hinge tiene un quiebre en $m=1$, por lo que no es diferenciable allí. Un subgradiente respecto al margen es $-1$ si $m<1$, $0$ si $m>1$ y cualquier número de $[-1,0]$ en la unión.

Si dividimos el objetivo por $Cn$ obtenemos la convención promedio $\frac\lambda2\|w\|^2+\frac1n\sum_i\ell_i$ con $\lambda=1/(Cn)$. No compares un parámetro $C$ con una penalización promedio sin convertir las convenciones. Además, `LinearSVC` usa por defecto hinge cuadrática y puede penalizar el intercepto; no tiene por qué coincidir exactamente con `SVC(kernel='linear')`, que es la referencia de esta clase.

**Ejemplo 8.** Con $n=200$ y $C=0.5$, la regularización promedio es $\lambda=0.01$. Si duplicamos las observaciones y deseamos mantener exactamente el mismo problema promedio, debemos reducir $C$ a 0.25. Duplicar filas no genera información independiente, pero sin esta corrección puede alterar el objetivo.

![Pérdidas hinge, logística y 0–1](figuras/05-perdidas.png)

## 10. Dual del margen suave

Agregamos los multiplicadores $\alpha_i\ge0$ para $1-\xi_i-y_if_i\le0$ y $\mu_i\ge0$ para $-\xi_i\le0$. El lagrangiano es

$$\mathcal L=\tfrac12\|w\|^2+C\sum_i\xi_i+\sum_i\alpha_i(1-\xi_i-y_if_i)-\sum_i\mu_i\xi_i.$$

Estacionariedad en $w,b$ da las mismas expresiones que antes. En cada $\xi_i$ obtenemos $C-\alpha_i-\mu_i=0$; por tanto $0\le\alpha_i\le C$. El objetivo dual conserva su forma, ahora con una caja de restricciones:

$$\max_{0\le\alpha\le C}\ \mathbf1^T\alpha-\tfrac12\alpha^TQ\alpha,\qquad y^T\alpha=0.$$

La complementariedad es $\alpha_i(m_i-1+\xi_i)=0$ y $(C-\alpha_i)\xi_i=0$. De ahí se derivan tres casos: si $\alpha_i=0$, el margen es al menos 1; si $0<\alpha_i<C$, se tiene $\xi_i=0,m_i=1$; si $\alpha_i=C$, el margen es a lo sumo 1. Las implicaciones inversas en igualdades pueden fallar por degeneración. Con pesos de clase o de muestra se reemplaza $C$ por $C_i$ en las restricciones individuales.

**Ejemplo 9.** Para dos puntos $x=\pm1$ con su signo como etiqueta y $C=0.2$, el dual anterior queda $\max_{0\le a\le0.2}2a-2a^2$. El máximo está en $a=0.2$; $w=0.4$. Con $b=0$, los dos márgenes son 0.4 y las holguras 0.6. El primal vale $0.08+0.24=0.32$, igual al dual. Aquí ningún vector de soporte es libre.

## 11. Recuperación de b y certificado numérico

Cuando existe algún índice libre $0<\alpha_i<C$, usamos $b=y_i-w^Tx_i$ y promediamos esos valores. Si no hay índices libres, debemos hallar un intervalo de interceptos permitido por KKT. Para $y=+1,\alpha=0$, $b\ge1-w^Tx_i$; para $y=-1,\alpha=C$, $b\ge-1-w^Tx_i$. Los otros casos generan cotas superiores: $y=-1,\alpha=0$ requiere $b\le-1-w^Tx_i$, y $y=+1,\alpha=C$ requiere $b\le1-w^Tx_i$. Elegimos el punto medio del intervalo si es finito. Si cotas se cruzan ligeramente por tolerancias, reportamos el residual en vez de ocultarlo. En el ejemplo 9 el intervalo es $[-0.6,0.6]$; el intercepto no es único.

Para cualquier candidato primal factible y dual factible, $P-D\ge0$. Usaremos las holguras hinge para construir factibilidad primal. Medimos también $|y^T\alpha|$, violaciones de caja, residuo de estacionariedad y complementariedad. Una pequeña diferencia primal-dual solo certifica optimalidad para el objetivo implementado; no certifica generalización física. Para datos grandes, la solución dual puede ser costosa, dado que $Q$ contiene $n^2$ entradas. En problemas lineales de alta dimensión, métodos primales o coordenadas especializadas son alternativas útiles.

**Ejemplo 10.** Si un optimizador devuelve $P=3.20001,D=3.19999$, ambos factibles, la brecha absoluta es $2\times10^{-5}$. Si $y^T\alpha=0.4$, el dual no es factible y esa diferencia no es un certificado. Debemos corregir la factibilidad antes de interpretar el número.

## 12. Algoritmos de optimización

En el laboratorio B construiremos la matriz $Q=(yy^T)\odot(XX^T)$ y resolveremos la minimización de $-W$ con SLSQP, restricciones de caja e igualdad, gradiente $Q\alpha-\mathbf1$. El punto inicial cero es factible. Es un recurso didáctico apropiado para decenas de observaciones, no una implementación industrial. Compararemos con `SVC` lineal. El algoritmo SMO (optimización mínima secuencial) modifica al menos dos multiplicadores a la vez para preservar $y^T\alpha=0$. Si se incrementa $\alpha_i$ en $\Delta$, se debe cambiar $\alpha_j$ en $-y_i y_j\Delta$. La caja restringe el intervalo de movimientos permitidos. Un subproblema cuadrático unidimensional puede resolverse y recortarse a ese intervalo. Dejaremos el análisis de convergencia de solvers especializados para una etapa posterior.

En el primal promedio, un subgradiente (eligiendo cero en el quiebre) es

$$g_w=\lambda w-\frac1n\sum_{i:m_i<1}y_ix_i,\quad g_b=-\frac1n\sum_{i:m_i<1}y_i.$$

El descenso por subgradiente necesita una política de pasos apropiada; el objetivo no tiene suavidad global. Un paso fijo no garantiza convergencia exacta. Esta expresión también permite entrenamiento por lotes pequeños, especialmente cuando almacenar la matriz de Gram sería prohibitivo.

**Ejemplo 11.** Con un par $x=\pm1$, $w=b=0$, $\lambda=0.5$, ambos ejemplos violan el margen. El subgradiente de peso es $-1$, el de intercepto es 0. Con paso 0.1, el peso siguiente es 0.1. En $w=1$, puedes elegir distintos subgradientes para los puntos del quiebre; el cero para cada pérdida da $g_w=0.5$.

![Convergencia y comprobación de la solución dual](figuras/06-optimizacion.png)

## 13. Comparación con regresión logística

Con las etiquetas $\pm1$, la pérdida logística es $\ln(1+e^{-m})$, convexa y suave. Hinge es cero para márgenes de al menos 1; logística sigue siendo positiva, aunque muy pequeña. Ambas son sustitutos convexos de la pérdida de clasificación, pero su significado estadístico difiere. Logística deriva de una verosimilitud Bernoulli; la SVM de margen suave no especifica directamente una distribución posterior. Por ello, tomar $\sigma(f)$ como probabilidad no es una calibración justificada. Si el sistema necesita decidir según costos físicos, se puede entrenar un calibrador sigmoidal o isotónico con predicciones fuera de fold, manteniendo grupos separados. La AUC puede ser alta aunque la calibración sea mala. En problemas separables, logística sin penalización tampoco obtiene un máximo finito de verosimilitud (Clase 23); la SVM de margen duro sí tiene un óptimo finito si existe separación.

**Ejemplo 12.** Para $m=2$, hinge es cero y logística es $\ln(1+e^{-2})\approx0.1269$. Para $m=-1$, ambas penalizan: hinge vale 2 y logística 1.3133. Las magnitudes no deben compararse como si ambas fueran la misma función de riesgo.

## 14. Escalado, ruido y robustez geométrica

Si cambiamos las unidades de una característica, por ejemplo de V a mV, la geometría euclídea en coordenadas cambia. Sea $z=D^{-1}(x-\mu)$ para una matriz diagonal de escalas positivas. Entonces $w_z^Tz+b_z=w_x^Tx+b_x$, con $w_x=D^{-T}w_z$, $b_x=b_z-w_x^T\mu$. La penalización en $z$ equivale a $\|D^T w_x\|^2$, por lo que la transformación afecta no solo los números sino la preferencia entre hiperplanos. Una escala física basada en incertidumbre conocida puede ser más apropiada que la desviación empírica; si el ruido es correlacionado, el blanqueamiento de la Clase 15 produce una geometría de Mahalanobis. Ajusta transformaciones solo con datos de entrenamiento. En datos dispersos evita centrar si ello destruye la estructura dispersa.

Un perturbador $\delta$ con $\|\delta\|_2\le r$ puede cambiar la puntuación a lo sumo $\|w\|r$, por Cauchy–Schwarz. El peor margen funcional es $m_i-\|w\|r$, alcanzable eligiendo $\delta=-ry_iw/\|w\|$. Por ello si $m_i/\|w\|>r$, la etiqueta no cambia bajo ese modelo de perturbación. No es una garantía contra ruido arbitrario, cambio de distribución o un atacante con otro tipo de restricciones.

**Ejemplo 13.** Para $w=(3,4)$ y una observación positiva con $f=2$, la distancia con signo es 0.4. Un error de norma menor que 0.4 conserva la decisión; un error de 0.4 puede alcanzar la frontera. Para ruido con covarianza $\Sigma$, la máxima variación sobre $\delta^T\Sigma^{-1}\delta\le r^2$ es $r\sqrt{w^T\Sigma w}$, deducida escribiendo $\delta=\Sigma^{1/2}u$.

## 15. C, desequilibrio y validación

El costo de los errores puede ser distinto entre estados. Si un falso negativo de un detector es más costoso, una penalización de clase mayor puede modificar la frontera, pero no garantiza por sí sola minimizar el costo esperado real. Selecciona $C$ y pesos con validación, usando una métrica coherente con el objetivo (exactitud balanceada, sensibilidad a especificidad fijada, costo esperado). Evita seleccionar el umbral sobre prueba. La selección de hiperparámetros usa `Pipeline` con `StandardScaler` seguido por `SVC(kernel='linear')`. Cada fold debe ajustar su propio escalador; estandarizar todo antes de dividir crea fuga. En datos con múltiples registros por muestra física, emplea grupos según la unidad a la cual quieres generalizar. Para una predicción futura, respeta también la dirección temporal. Una evaluación de ventanas nuevas de una misma planta no responde a la pregunta de generalizar a plantas desconocidas.

**Ejemplo 14.** Una matriz de confusión con 90 verdaderos negativos, 5 falsos positivos, 3 falsos negativos y 2 verdaderos positivos tiene exactitud 92 %, sensibilidad 40 %, especificidad 94.74 % y exactitud balanceada 67.37 %. Un sistema que detecta pocos eventos positivos puede ser inaceptable a pesar de la buena exactitud. Con costos $C_{FN}=10,C_{FP}=1$, el costo total es 35 unidades para estas 100 observaciones.

![Escalas y validación del parámetro C](figuras/07-validacion.png)

## 16. Extensión multiclase y límites de la linealidad

SVM clásica separa dos clases. En uno contra el resto se entrenan $K$ clasificadores, mientras que uno contra uno entrena $K(K-1)/2$. SVC multiclase emplea internamente uno contra uno; las puntuaciones expuestas pueden transformarse para una interfaz de forma distinta. Un voto entre pares no es una posterior. Los mecanismos de desempate y calibración deben documentarse. Un hiperplano lineal no puede separar un XOR en sus coordenadas originales: si las dos clases ocupan esquinas opuestas de un cuadrado, sus envolventes se cruzan. Con la característica $x_1x_2$ las esquinas sí se separan. Esta transformación anticipa la Clase 27: en el dual solo aparecen productos internos, de modo que podemos reemplazarlos por una función kernel válida que represente productos internos en otro espacio. Aquí entrenamos SVM lineales y una transformación explícita, sin desarrollar aún el teorema de Mercer ni los kernels RBF.

**Ejemplo 15.** En las cuatro esquinas $x_1,x_2\in\{-1,1\}$, toma $y=x_1x_2$. La variable $z=x_1x_2$ vale exactamente la etiqueta; $f=z$ da margen funcional 1 para todos los puntos. En coordenadas originales, el promedio de ambas clases es $(0,0)$ y no hay separación estricta.

## 17. Generalización a unidades experimentales

Supón que cada planta tiene un patrón acústico individual debido a acoplamiento del sensor, tamaño, posición y condiciones ambientales. Si el tratamiento es constante por planta, un modelo flexible puede asociar características de identidad a la etiqueta sin aprender el estado hídrico. Incluso un modelo lineal con indicadores de identidad puede memorizar las unidades conocidas. Una división aleatoria de ventanas puede ser adecuada para una tarea de monitorización de plantas ya calibradas, pero no para generalizar a plantas nuevas. Por ello el laboratorio F genera una señal débil compartida, identidad artificial y ventanas dependientes. Compara `StratifiedKFold` con `StratifiedGroupKFold`. Las predicciones fuera de fold se reúnen para calcular exactitud balanceada; no se debe aplicar un test t ingenuo entre ventanas. Si quieres una estimación de incertidumbre del rendimiento, usa la unidad independiente y un diseño de remuestreo apropiado (Clase 18).

**Ejemplo 16.** Con 40 plantas y 20 ventanas por planta hay 800 filas, pero solo 40 unidades experimentales. Cinco folds agrupados reservan aproximadamente ocho plantas completas por fold. Verifica la intersección vacía de identificadores entre entrenamiento y prueba. Si mezclas las ventanas, que el modelo obtenga un 100 % de exactitud no demuestra que el estado físico sea detectable en plantas nuevas.

![Comparación de divisiones y transformación de XOR](figuras/08-grupos.png)

## 18. Laboratorios y proyecto integrador

A: dibuja hiperplanos, calcula la proyección y obtiene el máximo margen en un conjunto separable. B: resuelve el dual desde cero mediante SLSQP, identifica soportes y verifica la brecha y las KKT. C: compara varios valores de C con etiquetas contradictorias y estudia los casos de holgura. D: compara pérdidas y entrena por subgradiente; inspecciona la diferencia entre un método exacto de optimización y una aproximación iterativa. E: construye un pipeline con validación, escalas dispares y una partición final intocada. F: resuelve XOR mediante una base explícita y compara generalización por grupos. Las figuras muestran resultados calculados, no ilustraciones de valores escogidos a mano.

**Proyecto:** construye un clasificador lineal de dos estados de un sistema de medición multicanal. Genera al menos 30 unidades independientes con varias ventanas cada una, incorpora señal y ruido común, declara las unidades y la prevalencia. Divide primero las unidades, conserva una prueba final y selecciona C exclusivamente en folds agrupados. Compara una regresión logística regularizada y SVM lineal; incluye un baseline de clase mayoritaria. Informa matriz de confusión, exactitud balanceada, AUC (si ambas clases están presentes), número de vectores de soporte, escala de características y costo hipotético de errores. Analiza dos falsos negativos, sin interpretar los coeficientes como causalidad. Repite con una característica que represente conocimiento físico y explica si mejora el desempeño en prueba. Presenta el código reproducible y las limitaciones de la simulación. No reportes resultados sintéticos como evidencia empírica de una planta real.

## 19. Formulario matemático y errores frecuentes

| Concepto | Expresión |
|---|---|
| Puntuación | $f=w^Tx+b$ |
| Distancia con signo | $f/\|w\|$ |
| Margen funcional | $m=yf$ |
| Semimargen nominal | $1/\|w\|$ |
| Hinge | $\max(0,1-m)$ |
| Primal | $\|w\|^2/2+C\sum_i\xi_i$ |
| Dual | $\mathbf1^T\alpha-\alpha^TQ\alpha/2$ |
| Reconstrucción | $w=X^T(\alpha\odot y)$ |
| Restricción dual | $y^T\alpha=0,\ 0\le\alpha_i\le C$ |
| Regularización promedio | $\lambda=1/(nC)$ |

Errores que debes detectar: confundir el ancho completo con el semimargen; maximizar $f$ sin fijar escala; usar etiquetas 0 y 1 en restricciones que requieren signos; asumir que todos los soportes están correctamente clasificados; dividir el dual por n sin convertir C; recuperar b de un soporte acotado como si fuera libre; interpretar `decision_function` como probabilidad; tomar una brecha primal-dual con una solución no factible; elegir C usando prueba; normalizar antes de separar folds; confundir buen margen con evidencia causal. Si el peso es cero, la distancia al hiperplano y el semimargen no están definidos: la puntuación es constante. No interpretes una norma casi nula como una garantía infinita de robustez.

## 20. Cierre y autoevaluación

Antes de pasar a los kernels, comprueba que puedes explicar de dónde sale el factor dos del ancho de banda, demostrar la fórmula de proyección, reconstruir el dual sin consultar apuntes, identificar qué restricciones activan un multiplicador, determinar el intervalo para b sin soportes libres y explicar por qué un modelo lineal falla en XOR. Debes poder justificar el procedimiento de validación a partir del objetivo físico, no solo del valor de una métrica. Si tienes dudas, revisa las clases 6, 12, 15, 20, 23 y 25. Continúa con [los ejercicios](ejercicios.ipynb) y después realiza la [evaluación](evaluacion.md). En la Clase 27 extenderemos la formulación dual a kernels y estudiaremos cómo seleccionar representaciones no lineales sin perder de vista la regularización.
