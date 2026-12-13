# Clase 32 — DBSCAN y agrupamiento jerárquico

**Módulo II · Unidad 10 · Aprendizaje no supervisado | Tiempo sugerido: 12–14 horas**

## 0. Ruta de aprendizaje

En la Clase 31 aprendimos a minimizar la distorsión alrededor de centroides. Ahora eliminaremos dos limitaciones de aquel modelo: el supuesto geométrico de regiones convexas y la obligación de elegir de antemano un número de grupos. Utilizaremos densidades locales y árboles de fusiones. El objetivo no es aprender a pulsar un botón, sino comprender qué estructura matemática convierte una nube de observaciones en una partición.

Antes de empezar, repasa normas y Mahalanobis (Clase 25), varianza y covarianza (15), estimación no paramétrica (25), y K-means (31). Al terminar deberás poder calcular una partición DBSCAN a mano, implementar su expansión de núcleos, derivar los criterios de enlace, interpretar un dendrograma y justificar una evaluación que respete las unidades experimentales. Dedica cuatro horas a teoría, cuatro a laboratorios, dos a ejercicios y dos a evaluación/proyecto. No se presupone que los agrupamientos representen fases físicas.

## 1. De la distorsión a la conectividad

Sea $X=\{x_1,\ldots,x_n\}$, con $x_i\in\mathbb R^d$. K-means minimiza $\sum_i\|x_i-\mu_{z_i}\|^2$. Cada punto se asigna a un único centro, y la frontera entre dos centros es un hiperplano. Si las observaciones corresponden a dos arcos entrelazados, dicha geometría es inadecuada: puede ser mejor unir puntos próximos a lo largo de los arcos aunque sus extremos estén alejados.

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) identifica regiones densas conectadas, y permite que algunas observaciones queden sin grupo. Una jerarquía aglomerativa, en cambio, comienza con grupos unitarios y fusiona sucesivamente pares según una disimilitud entre grupos. La estructura resultante contiene múltiples resoluciones. No hay un objetivo universal de agrupamiento: cada procedimiento define una noción de semejanza y una escala. La densidad de observaciones puede reflejar el fenómeno, la estrategia de muestreo, la duración de una adquisición o la instrumentación.

**Ejemplo 1.** Una señal produce eventos con características $(f,A)$, frecuencia y amplitud. Un régimen físico describe un arco en ese plano. Dos eventos en extremos del arco pueden estar lejos entre sí, pero una cadena de eventos próximos puede unirlos. Un centroide cerca del hueco del arco no representa necesariamente un evento posible. Un algoritmo basado en conectividad puede recuperar el arco, pero solo si el muestreo llena adecuadamente sus vecindades.

## 2. Vecindad, núcleo, frontera y ruido

Elegimos una métrica $d(x,z)$ y radio $\varepsilon>0$. La vecindad cerrada de $x_i$ en la muestra es

$$N_\varepsilon(x_i)=\{x_j:d(x_i,x_j)\leq\varepsilon\}.$$

Contamos índices de observaciones, incluso si existen coordenadas repetidas, e incluimos al propio punto. Sea $m$ el parámetro MinPts (`min_samples` en Scikit-learn). Un punto núcleo cumple $|N_\varepsilon(x_i)|\ge m$. Un punto frontera no es núcleo, pero se encuentra en la vecindad de al menos un núcleo. Los demás son ruido. Una etiqueta de ruido, usualmente −1, indica que el algoritmo no encontró evidencia de densidad suficiente según esos parámetros; no significa necesariamente error instrumental ni anomalía física.

**Ejemplo 2.** En una dimensión tenemos $X=(0,0.1,0.2,0.35,0.5,2)$, radio $0.16$ y $m=3$. Las cuentas (incluido el propio punto) son $(2,3,3,3,2,1)$. Los núcleos son 0.1, 0.2 y 0.35, las fronteras 0 y 0.5, y 2 es ruido. Si omitimos el propio punto, el mismo valor de $m$ cambia el algoritmo. Esta es la razón por la que debemos explicitar la convención cuando construimos una curva de distancias al vecino de orden $m$.

## 3. Interpretación de densidad

En $d$ dimensiones euclídeas, una bola de radio $\varepsilon$ tiene volumen $V_d\varepsilon^d$, con $V_d=\pi^{d/2}/\Gamma(d/2+1)$. Un estimador ingenuo de densidad en una ubicación fija es la proporción de observaciones dentro de esa bola dividida por su volumen. Al evaluar una observación de la propia muestra y excluirla del conteo, obtenemos

$$\hat p_{-i}(x_i)=\frac{|N_\varepsilon(x_i)|-1}{(n-1)V_d\varepsilon^d}.$$

En una muestra i.i.d. de densidad suave y lejos de fronteras, su esperanza condicional aproxima $p(x_i)$ cuando el radio es pequeño. La condición de núcleo equivale a superar el umbral $(m-1)/((n-1)V_d\varepsilon^d)$. Es una interpretación aproximada de densidad, no una prueba formal de pertenencia a una población; la frontera del soporte, la dimensionalidad efectiva y la dependencia alteran el conteo.

**Ejemplo 3.** Para $n=1001$, $m=11$, $d=2$, $\varepsilon=0.2$, el umbral es $10/(1000\pi\cdot0.04)=0.07958$ por unidad cuadrada. Duplicar el radio reduce el umbral cuatro veces. En cuatro dimensiones lo reduce dieciséis veces. Por ello no se pueden transferir radios entre representaciones de dimensiones diferentes sin evaluar sus consecuencias.

El número esperado de vecinos de una consulta fija cerca de $x$ es aproximadamente $np(x)V_d\varepsilon^d$. Para mantenerlo constante en dimensión alta se requieren muestras muy grandes o radios amplios, que pierden resolución local. Esto conecta DBSCAN con la maldición de la dimensionalidad de KNN. En una variedad de baja dimensión embebida en un espacio mayor, el exponente efectivo puede ser diferente del nominal.

## 4. Alcanzabilidad y conectividad por densidad

Un punto $q$ es directamente alcanzable por densidad desde $p$ si $p$ es núcleo y $q\in N_\varepsilon(p)$. La relación no es simétrica si $q$ es frontera. Es alcanzable si existe una secuencia $p=p_1,p_2,\ldots,p_l=q$ tal que cada siguiente punto sea directamente alcanzable desde el anterior. Todos los puntos intermedios deben ser núcleos. Dos puntos están conectados por densidad si existe un punto desde el cual ambos son alcanzables.

Una forma operacional especialmente clara consiste en construir un grafo cuyos vértices son los núcleos y cuyas aristas unen pares separados por una distancia no mayor que $\varepsilon$. Las componentes conexas de ese grafo son únicas dado el conjunto de núcleos. Después se asigna cada frontera a una componente vecina. Si una frontera toca dos componentes puede haber ambigüedad: según el orden de expansión se asignará a una u otra. No puede usarse esa frontera para fusionar las dos componentes, porque no es núcleo. Los índices numéricos de los grupos son arbitrarios.

**Ejemplo 4.** Supón que dos cadenas de núcleos están separadas por un punto $q$ que tiene solamente tres vecinos contando a sí mismo, cuando $m=4$. Si toca un núcleo de cada cadena, sigue sin ser núcleo. Las cadenas conservan componentes diferentes. Un algoritmo que construyera el grafo sobre todos los puntos las conectaría a través de $q$, lo cual correspondería a otra regla de agrupamiento.

## 5. Implementación de DBSCAN

El algoritmo del laboratorio A consta de tres etapas: calcular vecindades, encontrar componentes de núcleos mediante una búsqueda en profundidad y asignar las fronteras a las componentes adyacentes. Inicializamos todas las etiquetas a −1, asignamos una etiqueta al visitar cada componente y al final procesamos las fronteras. Este orden evita confundir un ruido provisional con un ruido definitivo. Elegimos el menor identificador de componente en caso de frontera compartida; la partición de núcleos coincide con DBSCAN, aunque la asignación de fronteras ambiguas puede diferir de la de otras bibliotecas.

![Lunas, puntos núcleo y cuatro observaciones aisladas](figuras/01-dbscan.png)

La simulación usa 600 observaciones en dos lunas y cuatro puntos espurios. Para $\varepsilon=0.16$, $m=8$, resultan 598 núcleos, dos fronteras y cuatro puntos de ruido. El ARI respecto al generador es 1 (las cuatro etiquetas de ruido se tratan como una categoría en esta auditoría). Verificamos contra Scikit-learn la máscara de núcleos, la partición de los núcleos y la máscara de ruido. No necesitamos que los números de grupo coincidan.

**Ejemplo 5.** Una implementación densa para 10 000 puntos en float64 requiere 800 MB decimales solo para almacenar la matriz de distancias. Una matriz booleana adicional demanda memoria. El costo de construir distancias euclídeas es $O(n^2d)$. Una búsqueda espacial con árboles k-d o ball trees puede reducir el trabajo para datos adecuados de baja dimensión, pero no garantiza costo subcuadrático en dimensión alta ni cuando el radio incluye casi todos los puntos. El código del laboratorio prioriza claridad, no escalabilidad.

## 6. Sensibilidad al radio y MinPts

Aumentar $\varepsilon$ con $m$ fijo no puede transformar un núcleo en no núcleo. Las aristas del grafo de núcleos se conservan o se añaden. Las componentes de los núcleos ya existentes pueden fusionarse, pero no dividirse; también pueden surgir nuevas componentes formadas por nuevos núcleos. Por ello el número total de grupos no tiene por qué ser monótono. Aumentar MinPts con radio fijo hace más estricta la definición de núcleo, y puede fragmentar regiones antes conectadas o convertirlas en ruido.

![Tres radios para las mismas observaciones](figuras/02-epsilon.png)

**Ejemplo 6.** Con $m=8$, la simulación de lunas obtiene 12 grupos y 45 ruidos para $\varepsilon=0.07$; dos grupos y cuatro ruidos para $0.16$; un grupo y cuatro ruidos para $0.45$. El último resultado mezcla regímenes pese a mantener una cobertura elevada. No debemos maximizar la cobertura como único criterio. El algoritmo no conoce las etiquetas, por lo que estos ARI son únicamente comprobaciones posteriores del experimento sintético.

## 7. Selección de escala y evaluación del ruido

La curva de distancias al vecino de orden $m$ ordena los radios mínimos que convierten cada punto en núcleo. Un cambio de pendiente puede sugerir un radio que separe puntos interiores de puntos dispersos. En Scikit-learn, al pasar explícitamente la matriz de entrenamiento a `kneighbors(X)`, la distancia cero al propio punto cuenta como primer vecino, de forma coherente con MinPts. Si consultamos sin proporcionar X, la convención puede cambiar. Un codo no demuestra que existan dos densidades naturales y puede ser difícil de localizar cuando la densidad varía gradualmente.

![Curva de vecinos y compromiso entre cobertura y silueta](figuras/03-seleccion.png)

Si excluimos ruido para calcular silueta, la puntuación queda condicionada a los aceptados. Denotamos cobertura $c=n_{aceptados}/n$. Debemos comunicarla junto con la silueta y el número de grupos. La silueta euclídea puede favorecer grupos convexos incluso si el algoritmo ha recuperado estructuras curvas. ARI requiere etiquetas de referencia y es invariante ante permutaciones de los identificadores; considerar todos los ruidos como una sola categoría introduce una convención que conviene declarar. No selecciones radio maximizando ARI de las etiquetas que supuestamente desconocías.

**Ejemplo 7.** Una configuración acepta 95 de 100 puntos con silueta 0.45; otra acepta 20 con silueta 0.9. La segunda no es necesariamente superior: puede haber rechazado todo un régimen físico menos denso. Presentar la cobertura 95 % y 20 % evita interpretar la diferencia como una mejora inequívoca. Con una sola categoría aceptada, la silueta no está definida.

## 8. Densidades variables, escala y unidades

Un radio global no siempre separa poblaciones densas y dispersas. Una región poco muestreada puede necesitar un radio grande que a su vez una estructuras cercanas densamente muestreadas. OPTICS y HDBSCAN desarrollan ideas de conectividad a distintas escalas; los mencionamos como alternativas, no los implementamos todavía. Ninguno resuelve automáticamente la elección de representación, la dependencia o la validación física.

![Dos poblaciones con dispersiones diferentes](figuras/04-densidades.png)

**Ejemplo 8.** En el laboratorio B, dos poblaciones de desviaciones 0.12 y 0.65 muestran que un radio 0.09 rechaza 264 de 500 observaciones y deja un grupo; 0.25 conserva dos grupos y rechaza 61; 0.85 recupera ambas poblaciones sin rechazos en esta simulación. En este caso existe un radio adecuado; no es una demostración de que siempre exista. Incluso el ARI del primer ajuste es alto porque la categoría de ruido coincide aproximadamente con una de las poblaciones: el análisis debe inspeccionar categorías y cobertura.

En física, la métrica debe ser adimensional o estar expresada en unidades compatibles. Transformar frecuencia de kHz a Hz cambia la distancia euclídea si las otras componentes permanecen fijas. Podemos dividir por escalas físicas conocidas, por desviaciones aprendidas en calibración o blanquear usando una covarianza de ruido estimada. Para una transformación lineal $A$, $\|A(x-z)\|^2=(x-z)^TA^TA(x-z)$; si $A^TA=\Sigma^{-1}$ se obtiene Mahalanobis. Una covarianza estimada de la población mezclada no es necesariamente una covarianza instrumental. El blanqueo podría eliminar precisamente la dirección que distingue estados físicos.

## 9. Agrupamiento jerárquico

Una jerarquía es una familia de grupos anidados. El método aglomerativo empieza con $n$ conjuntos unitarios, fusiona el par con menor disimilitud y repite hasta formar un único conjunto. El divisivo empieza con todos los puntos y divide sucesivamente. Estudiaremos la variante aglomerativa binaria. Si conservamos las $n-1$ fusiones podemos elegir la resolución después del ajuste. El dendrograma representa esta historia, no un árbol de decisiones supervisado como CART.

La decisión de fusionar requiere una distancia entre conjuntos. Diferentes definiciones producen distintas jerarquías sobre los mismos puntos. Una vez fusionadas dos ramas, el algoritmo aglomerativo estándar no revierte la fusión; por tanto, una elección local incorrecta puede persistir hasta la raíz. No es una búsqueda exhaustiva sobre todas las particiones posibles.

## 10. Enlaces simple, completo y promedio

Para conjuntos disjuntos $A,B$, con tamaños $a,b$, definimos

$$D_s(A,B)=\min_{x\in A,z\in B} d(x,z),$$
$$D_c(A,B)=\max_{x\in A,z\in B} d(x,z),$$
$$D_a(A,B)=\frac{1}{ab}\sum_{x\in A}\sum_{z\in B}d(x,z).$$

El enlace simple fusiona con base en el par más cercano; completo toma el más lejano y promedio resume todas las distancias. Las actualizaciones después de unir $A$ y $B$ se deducen separando la colección de pares con $C$:

$$D_s(A\cup B,C)=\min(D_s(A,C),D_s(B,C)),$$
$$D_c(A\cup B,C)=\max(D_c(A,C),D_c(B,C)),$$
$$D_a(A\cup B,C)=\frac{aD_a(A,C)+bD_a(B,C)}{a+b}.$$

El último resultado se obtiene porque hay $a|C|$ pares del primer tipo y $b|C|$ del segundo. No debemos confundir promedio de distancias entre puntos con distancia entre centroides. En general no son iguales por la no linealidad de la norma.

**Ejemplo 9.** Sean $A=\{0,2\}$ y $B=\{5,8\}$ en una dimensión. Las cuatro distancias son 5, 8, 3, 6. Los enlaces simple, completo y promedio valen 3, 8 y 5.5. Si $C=\{10\}$, $D_a(A,C)=9$, $D_a(B,C)=3.5$ y $D_a(A\cup B,C)=6.25$. En promedio ponderamos por tamaños, no por número de grupos previos.

## 11. Ward: deducción desde mínimos cuadrados

Ward selecciona la fusión que incrementa menos la suma de errores cuadrados respecto a centroides. Sea $S(A)=\sum_{x\in A}\|x-\mu_A\|^2$. El centroide combinado es $\mu=(a\mu_A+b\mu_B)/(a+b)$. Para $x\in A$ expandimos $x-\mu=(x-\mu_A)+(\mu_A-\mu)$; el término cruzado desaparece porque $\sum_{x\in A}(x-\mu_A)=0$. Obtenemos $S(A\cup B)=S(A)+S(B)+a\|\mu_A-\mu\|^2+b\|\mu_B-\mu\|^2$. Sustituyendo el centroide combinado:

$$\boxed{\Delta S=\frac{ab}{a+b}\|\mu_A-\mu_B\|^2}.$$

La demostración es la versión vectorial de la reducción de error al dividir un nodo CART de regresión (Clase 28). Ward opera en sentido inverso: agrega grupos y minimiza el aumento de distorsión. El método Ward clásico requiere distancias euclídeas, no una matriz arbitraria de disimilitudes. Si se aplica a datos blanqueados, el espacio transformado sigue siendo euclídeo.

**Ejemplo 10.** Sean $A=\{0,2\}$ y $B=\{5,8\}$. Los centroides son 1 y 6.5; $a=b=2$. El incremento es $30.25$. SciPy reporta como altura Ward $\sqrt{2\Delta S}=\sqrt{60.5}\approx7.778$, no 30.25. Por ello una altura Ward no se interpreta como pérdida SSE ni se compara numéricamente con una altura de enlace promedio sin aclarar la convención.

## 12. Matriz de enlace y dendrograma

Una matriz de enlace `Z` de SciPy tiene $n-1$ filas y cuatro columnas. Cada fila contiene los identificadores de los dos grupos fusionados, la altura y el tamaño del grupo resultante. Los índices menores que $n$ representan observaciones originales; la fusión $t$ (contando desde cero) crea el identificador $n+t$. Para simple, completo, promedio y Ward euclídeo, las alturas son no decrecientes, salvo redondeo numérico. No todos los métodos jerárquicos poseen esa propiedad.

![Dendrogramas de seis observaciones para cuatro enlaces](figuras/05-dendrogramas.png)

**Ejemplo 11.** Con observaciones 0, 1, 3.2, 8, 9.5, 12, el enlace simple fusiona primero 0 y 1 a altura 1; luego 8 y 9.5 a 1.5; añade 3.2 a la primera rama a 2.2 y 12 a la segunda a 2.5. La última fusión ocurre a 4.8. Un corte a altura 3 deja dos grupos. Para enlace completo, la última altura es 12; para promedio 8.4333; Ward 14.607. Las etiquetas de hojas pueden girarse alrededor de cualquier fusión sin cambiar el árbol. El orden horizontal no indica distancia física y una rama dibujada junto a otra no prueba similitud.

La distancia cofenética $d_{cop}(i,j)$ es la altura de la primera fusión que coloca ambos puntos en el mismo grupo. Puede compararse la matriz cofenética con la de distancias originales mediante correlación de Pearson (`cophenet`); una correlación elevada sugiere que el árbol preserva parte de las disimilitudes, pero no demuestra la existencia de grupos. El corte por altura es natural para una jerarquía monótona; un corte por número de grupos puede devolver menos de los solicitados si hay empates en alturas, según la regla utilizada.

## 13. Encadenamiento, grafos y árbol generador mínimo

En el enlace simple, cortar a altura $h$ equivale a obtener componentes conexas del grafo que contiene todas las aristas de distancia menor o igual a $h$. La prueba procede por inducción: antes de una fusión, cada componente interna tiene caminos con aristas ya admitidas; la menor distancia entre grupos es la próxima arista capaz de conectarlos. Al admitirla, se fusionan exactamente sus componentes. Si hay empates, procesarlos conjuntamente produce las mismas componentes a esa altura. Este procedimiento se relaciona con Kruskal y el árbol generador mínimo de un grafo completo ponderado. Retener las aristas del árbol de peso no mayor que $h$ reproduce la conectividad de corte.

![Encadenamiento por puntos puente frente a enlaces compacto y Ward](figuras/06-enlaces.png)

**Ejemplo 12.** En una dimensión, dos nubes en torno a 0 y 10 se conectan por puntos 1,2,...,9. Si todas las separaciones consecutivas son menores o iguales a 1, el enlace simple fusiona todo a altura 1 aunque el diámetro sea 10. Con MinPts suficientemente grande, DBSCAN podría impedir que los puntos puente actúen como núcleos. En el laboratorio D, 19 puntos puente hacen que el corte simple en dos grupos produzca tamaños 258 y 1, con ARI 0 en los puntos generadores. Completo y Ward obtienen ARI 1 en esos 240 puntos; el puente no tiene etiqueta verdadera.

El enlace completo favorece diámetros reducidos y puede separar una estructura elongada que el simple recupera correctamente. El promedio actúa como un compromiso, pero también depende del muestreo. Ward favorece grupos compactos en el espacio euclídeo y no elimina automáticamente valores atípicos. Ninguno de estos comportamientos es una propiedad universal de superioridad.

## 14. Coste y decisiones de implementación

El código aglomerativo del laboratorio C recalcula cada distancia entre pares de grupos explícitamente en cada paso. Es una implementación deliberadamente pequeña: con $n$ grupos hay $n(n-1)/2$ candidatos iniciales, y repetir la búsqueda y recalcular pares de puntos consume mucho tiempo. Los algoritmos eficientes usan actualizaciones incrementales, árboles generadores mínimos para enlace simple y otras estructuras. SciPy acepta datos originales o una matriz condensada de distancias cuando el método y la geometría lo permiten. Una matriz condensada contiene $n(n-1)/2$ números, aproximadamente $4n^2$ bytes en float64. El tiempo y la memoria efectivos dependen del método y de la biblioteca.

**Ejemplo 13.** Para 50 000 eventos, la representación condensada requiere $50\,000\cdot49\,999/2\cdot8=9\,999\,800\,000$ bytes, casi 10 GB decimales, antes de estructuras auxiliares. Si cada planta genera miles de ventanas, no conviene comenzar por un dendrograma de todas ellas. Reducir datos mediante características agregadas físicamente justificadas puede ser preferible, aunque pierde detalle de eventos raros. La elección depende de qué unidad de análisis responde a la pregunta de investigación.

## 15. Evaluación y estabilidad de agrupamientos

Como no conocemos las etiquetas, un resultado interno alto no basta. Podemos comparar particiones obtenidas al variar radio, enlace, representación o submuestras. ARI entre dos particiones requiere observaciones comunes (o un protocolo explícito de predicción congelada); no compares índices de grupos directamente, porque las etiquetas son arbitrarias. La estabilidad tampoco implica verdad física: una huella instrumental estable puede generar particiones reproducibles e irrelevantes. Si tienes una hipótesis física previa, reserva mediciones independientes y utiliza indicadores externos, sin convertirlos inadvertidamente en objetivos de ajuste.

DBSCAN y las jerarquías usuales son transductivos: asignan los puntos presentes durante el ajuste y no definen de forma nativa una regla de predicción. Reajustar con observaciones nuevas modifica la densidad y las fusiones, y no constituye una evaluación inductiva. Una posible extensión congela núcleos de entrenamiento y acepta una consulta si está a distancia no mayor que el radio de un núcleo; puede asignar la etiqueta del núcleo más cercano y rechazar si no hay ninguno. No es equivalente a ejecutar DBSCAN nuevamente: las consultas no se convierten en núcleos ni conectan componentes.

**Ejemplo 14.** Dos nuevas observaciones aisladas respecto a todos los núcleos de entrenamiento podrían tener muchas vecinas dentro de un lote nuevo y formar una nueva componente si reajustamos DBSCAN. La regla congelada rechaza ambas. Esta diferencia es útil en detección de novedad, pero no prueba que el nuevo lote carezca de estructura física.

## 16. Aplicación: eventos acústicos simulados

El laboratorio E construye dos poblaciones gaussianas en frecuencia (kHz) y amplitud (mV), además de 60 eventos espurios uniformemente dispersos. La transformación StandardScaler se estima a partir de una colección de calibración independiente; luego se agrupan conjuntamente los 460 eventos de análisis mediante DBSCAN. No es una predicción de etiquetas de eventos nuevos, porque las observaciones de análisis participan en el ajuste del agrupamiento. El parámetro $\varepsilon=0.19$ es una decisión didáctica y no una estimación óptima generalizable.

![Eventos generadores y agrupamiento en escala calibrada](figuras/07-acustica.png)

**Ejemplo 15.** El resultado recupera un ARI total de 0.94527; cobertura de 88.04 %. Se detectan 52 de los 60 eventos espurios como ruido (86.67 %), y se rechazan tres de los 400 eventos físicos (0.75 %). Ocho pulsos espurios son aceptados debido a proximidad a regiones densas. Un pulso raro genuino podría ser rechazado, de modo que no debemos eliminar los ruidos sin una auditoría experimental. El experimento usa datos simulados y no constituye evidencia sobre la emisión de plantas reales. En una adquisición real convendría conservar marcas temporales, temperatura, ganancia, canal y estado del instrumento, además de las señales originales.

## 17. Dependencia experimental y generalización

Simulamos 24 unidades independientes con veinte ventanas por unidad; cada unidad tiene una huella individual, independiente del tratamiento. DBSCAN reconoce las huellas: ARI 1 respecto a la identidad y solo 0.07965 respecto al tratamiento. Si usamos núcleos congelados para evaluar ventanas nuevas, una división aleatoria deja casi todas las unidades representadas en entrenamiento. En cambio, reservar unidades completas cambia la pregunta: ¿es compatible una medición de una unidad desconocida con las estructuras ya aprendidas?

![Cobertura de la regla congelada en veinte particiones](figuras/08-grupos.png)

**Ejemplo 16.** En el experimento F la cobertura media es 100 % por ventanas y 0 % por unidades completas. Este caso artificial extremo muestra que aceptar observaciones cercanas a núcleos conocidos no implica generalización. La ausencia de cobertura no es exactitud de clasificación cero: es la fracción de consultas rechazadas por la regla explícita. No hay señal de tratamiento en el generador. Para una investigación de plantas, agrupar por planta puede ser adecuado para detectar identidad; si el objetivo es déficit hídrico, se deben contrastar patrones en plantas y adquisiciones independientes, manteniendo la trazabilidad del tratamiento y evitando seleccionar parámetros sobre el conjunto reservado.

## 18. Laboratorios y proyecto integrador

Abre [laboratorio](laboratorio.ipynb) y ejecuta las celdas en orden. A: reconstruye DBSCAN por grafo y verifica contra Scikit-learn. B: estudia radio, densidad y curvas de distancia. C: implementa cuatro enlaces y contrasta alturas con SciPy. D: mide el efecto de un puente escaso. E: interpreta agrupamientos de eventos y errores de rechazo. F: comprueba la generalización con núcleos congelados. Antes de abrir [soluciones](soluciones.ipynb), desarrolla [ejercicios](ejercicios.ipynb).

Proyecto: diseña dos poblaciones de eventos físicos con forma curva y diferentes tasas de adquisición; añade ruido instrumental y huellas de unidad. Declara la representación y escala física, separa unidades antes de estimar el escalado, compara K-means, DBSCAN y dos enlaces jerárquicos sobre la muestra exploratoria. Selecciona parámetros sin etiquetas del generador; documenta cobertura, silueta condicionada, estabilidad y sensibilidad. Audita posteriormente ARI del generador, falsas alarmas y rechazos físicos. En el conjunto reservado aplica una regla de asignación congelada o declara que realizas una segunda exploración transductiva independiente. Entrega código reproducible, tres figuras, una tabla y una discusión de incertidumbre. La evaluación y rúbrica se encuentran en [evaluación](evaluacion.md).

## 19. Formulario y errores frecuentes

| Concepto | Expresión o regla |
|---|---|
| Núcleo | $|N_\varepsilon(x)|\geq m$ (incluye x) |
| Frontera | No núcleo, vecino de al menos un núcleo |
| Ruido | Ni núcleo ni frontera |
| Densidad local | Conteo sin propio punto dividido por $(n-1)V_d\varepsilon^d$ |
| Simple / completo | Mínimo / máximo de distancias cruzadas |
| Promedio | Media de todas las distancias cruzadas |
| Ward | $ab\|\mu_A-\mu_B\|^2/(a+b)$ |
| Altura Ward SciPy | $\sqrt{2\Delta S}$ |
| Cobertura | Proporción de observaciones no rechazadas |

Errores a evitar: confundir frontera con núcleo, exigir que DBSCAN encuentre un número fijo de grupos, ajustar una métrica mezclando unidades, comparar siluetas sin informar cobertura, usar un dendrograma como prueba de fases, interpretar −1 como defecto del instrumento, y reutilizar datos reservados para decidir parámetros. Una rama baja no implica automáticamente una relación causal; un radio óptimo depende del muestreo y de la pregunta. Al comparar resultados entre programas, alinea particiones o usa ARI; no exijas igualdad literal de identificadores.

## 20. Cierre

K-means, DBSCAN y jerarquías resuelven problemas geométricos diferentes. La elección depende de las formas, densidades, escalas, costo y objetivo físico. Un agrupamiento es una hipótesis exploratoria: para convertirlo en evidencia científica se necesita un protocolo independiente y una interpretación del mecanismo. En la Clase 33 desarrollaremos modelos de mezcla gaussiana y el algoritmo EM, sustituyendo asignaciones rígidas por responsabilidades probabilísticas. Consulta [referencias](referencias.md) para las lecturas y realiza la evaluación antes de continuar.
