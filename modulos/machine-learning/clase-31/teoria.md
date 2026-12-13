# Clase 31 — K-means y agrupamiento basado en distancias

**Módulo II · Unidad 10 · Aprendizaje no supervisado.** Prerrequisitos: clases 5–8 (álgebra lineal), 11–12 (optimización), 15 (covarianza), 19 (Monte Carlo), 25 (distancias). Tiempo orientativo: 12–14 horas incluyendo prácticas y evaluación.

## 0. Ruta de aprendizaje

Hasta ahora hemos estimado una respuesta conocida durante el entrenamiento. Esta clase cambia el problema: disponemos de observaciones, pero no de una etiqueta para cada una. Nuestro objetivo será construir una representación de los datos mediante grupos y prototipos. Estudiaremos qué optimiza exactamente K-means, qué parte de la solución es analítica y por qué el problema completo no tiene garantía general de alcanzar el mínimo global. Después compararemos diferentes inicializaciones, criterios de selección de K y representaciones físicas. La última práctica conecta este algoritmo con el modelo de Ising. No se exige conocer la solución exacta de Ising: basta con la distribución canónica y el método de Metropolis estudiados anteriormente.

Al terminar debes poder derivar Lloyd sin memorizar sus instrucciones, justificar una métrica en unidades físicas, distinguir criterios internos y externos de evaluación, y detectar agrupamientos espurios por identidad experimental. Realiza primero los ejemplos a mano, luego reproduce el [laboratorio](laboratorio.ipynb), completa los [ejercicios](ejercicios.ipynb) sin consultar las soluciones y finalmente realiza la [evaluación](evaluacion.md).

## 1. De etiquetas a estructuras

En clasificación supervisada tenemos pares $(x_i,y_i)$ y buscamos aproximar la relación entre ellos. En agrupamiento solo observamos $X=(x_1,\ldots,x_n)$, con $x_i\in\mathbb R^d$. Un agrupamiento duro asigna cada punto a una de K regiones mediante una función $z_i\in\{1,\ldots,K\}$. Los números asignados a los grupos no tienen significado ordinal: intercambiar los nombres conserva la misma partición. Esta simetría es la razón por la cual la exactitud convencional entre etiquetas de dos agrupamientos no es una medida apropiada sin alineación.

En física podemos explorar regímenes de vibración, espectros, configuraciones magnéticas o estados de operación de un instrumento. Sin embargo, no debemos confundir una partición geométrica con una ley física. Un algoritmo que devuelve dos grupos al recibir K=2 ha satisfecho una condición impuesta por nosotros; no ha demostrado la existencia de dos fases. El significado de un grupo depende del observable, la resolución, la preparación de la muestra, el ruido y el mecanismo de adquisición. Si cada equipo tiene un offset distinto, los grupos pueden corresponder a equipos y no a estados del material.

**Ejemplo resuelto 1.** Las observaciones $x=(0,1,9,10)$ tienen dos grupos intuitivos. La partición $(0,1)$ frente a $(9,10)$ posee centros 0.5 y 9.5. Cambiar las etiquetas 0 y 1 no cambia ningún centro físico ni la suma de errores cuadrados. El mismo razonamiento se aplica si los grupos reciben nombres como A y B.

## 2. Función objetivo y variables de asignación

Definimos indicadores $r_{ik}\in\{0,1\}$ que satisfacen $\sum_k r_{ik}=1$. Cada centro $\mu_k\in\mathbb R^d$ es una variable del problema. K-means minimiza

$$J(R,\mu)=\sum_{i=1}^n\sum_{k=1}^K r_{ik}\|x_i-\mu_k\|_2^2.$$

Al eliminar las asignaciones se obtiene $J(\mu)=\sum_i\min_k\|x_i-\mu_k\|^2$. En Scikit-learn `inertia_` es esta suma, sin dividir por n. Si se desea comparar conjuntos de tamaños diferentes, la distorsión media $J/n$ resulta más interpretable, siempre que la representación y la métrica sean iguales. El objetivo tiene unidades al cuadrado si las coordenadas comparten unidades; para coordenadas heterogéneas debe definirse una escala o una métrica coherente. No existe una probabilidad posterior en esta función: se trata de un problema de cuantización.

**Ejemplo resuelto 2.** Con $x=(0,2,5,7)$ y centros $(1,6)$, la asignación óptima produce residuos $(-1,1,-1,1)$ y $J=4$. Si se impone un único centro, la media vale 3.5 y $J=12.25+2.25+2.25+12.25=29$. El descenso al aumentar K no constituye por sí solo una prueba de que existan grupos: también ocurre en datos uniformes.

## 3. Deducción de la etapa de asignación

Fijamos los centros. Cada sumando en i depende únicamente de la fila $r_i$. La minimización sobre los vectores one-hot consiste en elegir el componente asociado al menor costo. Por tanto,

$$z_i=\arg\min_k\|x_i-\mu_k\|^2.$$

Si existen empates, cualquier minimizador satisface esta etapa; en un programa reproducible conviene definir una regla determinista, como elegir el primer índice. No es necesario extraer la raíz cuadrada, porque la función raíz es creciente. Es importante no confundir K con el k de KNN: aquí cada punto tiene un centro más próximo, no k vecinos con etiquetas conocidas. Además, en KNN almacenamos ejemplos; en K-means podemos conservar solamente los centros para futuras asignaciones.

**Ejemplo resuelto 3.** Con centros $a=(0,0)$, $b=(4,0)$ y $x=(1,2)$, las distancias cuadradas son 5 y 13. Se asigna a a. La diferencia de costo por asignarlo a b es 8. Para $x=(2,2)$, ambas son 8 y la decisión depende de la regla de empate. No debemos interpretar el empate como una probabilidad de 50 % sin un modelo probabilístico adicional.

## 4. Deducción de la etapa de actualización

Fijamos $R$. El objetivo se separa por grupos. Si $n_k=\sum_i r_{ik}>0$,

$$J_k(\mu_k)=\sum_i r_{ik}(x_i-\mu_k)^T(x_i-\mu_k).$$

Expandiendo y derivando respecto a cada componente, $\nabla J_k=2n_k\mu_k-2\sum_i r_{ik}x_i$. Su Hessiano es $2n_k I$, positivo definido si el grupo no está vacío. Por tanto el mínimo único es

$$\boxed{\mu_k=\frac{1}{n_k}\sum_i r_{ik}x_i.}$$

Otra demostración usa el hecho de que $\sum_{i:z_i=k}(x_i-\bar x_k)=0$. Para cualquier candidato c,

$$\sum_{i:z_i=k}\|x_i-c\|^2=\sum_{i:z_i=k}\|x_i-\bar x_k\|^2+n_k\|c-\bar x_k\|^2.$$

El segundo término es no negativo y solo desaparece para $c=\bar x_k$. El centro puede no ser una observación real: un promedio de dos configuraciones de espines puede tener coordenadas no permitidas en el sistema original. Por eso es útil distinguir prototipo representativo de configuración físicamente realizable.

**Ejemplo resuelto 4.** Los puntos $(1,2),(3,4),(5,0)$ tienen media $(3,2)$. El costo mínimo es $4+4+8=16$. Si se utiliza el centro $(3,3)$, el costo pasa a $16+3(1)=19$. La actualización no necesita descenso de gradiente: el mínimo de este bloque se conoce exactamente.

## 5. Algoritmo de Lloyd y convergencia

Inicializa K centros, asigna cada observación al centro más cercano, actualiza las medias y repite hasta un criterio de parada. Denotemos por $R^{(t)}$ la asignación óptima para los centros actuales. La actualización da

$$J(R^{(t)},\mu^{(t+1)})\leq J(R^{(t)},\mu^{(t)}).$$

La nueva asignación también minimiza su bloque, por lo que

$$J(R^{(t+1)},\mu^{(t+1)})\leq J(R^{(t)},\mu^{(t+1)}).$$

Encadenando se obtiene una sucesión no creciente, acotada inferiormente por cero. En consecuencia, los valores de la función objetivo convergen. Con grupos no vacíos, sin empates ambiguos y descenso estricto cuando cambia el estado, el número finito de particiones asegura terminación finita. Esto no demuestra que todos los iterados sean óptimos globales, ni que los centros sean únicos. Con empates o grupos vacíos se requieren convenciones específicas. Un criterio basado en tolerancia puede detenerse antes de un punto fijo exacto; conviene recalcular asignaciones finales y documentar el máximo de iteraciones.

![Tres etapas de Lloyd con centros y puntos coloreados](figuras/01-lloyd.png)

![Inercia por iteración](figuras/02-convergencia.png)

**Ejemplo resuelto 5.** Para $x=(0,2,3,10)$, inicia centros 0 y 3. Primero se obtienen grupos $(0)$ y $(2,3,10)$, con costo $0+1+0+49=50$. Los nuevos centros son 0 y 5. Después de reasignar, el primer grupo es $(0,2)$ y el segundo $(3,10)$, con costo $0+4+4+25=33$. Sus centros serán 1 y 6.5; el siguiente paso asigna 3 al primero y deja 10 solo. Al actualizar, los centros son $5/3$ y 10 y el costo es $14/3$. Comprueba manualmente que las asignaciones ya no cambian.

## 6. No convexidad y mínimos locales

Para asignaciones fijas el problema es cuadrático convexo, pero minimizar simultáneamente centros y etiquetas es un problema no convexo. La envolvente inferior de funciones convexas no es necesariamente convexa. También existe una simetría de permutación de los centros, de manera que pueden existir múltiples soluciones equivalentes. La diferencia entre mínimo local y global tiene consecuencias experimentales: si dos semillas producen particiones distintas, el algoritmo puede haber convergido correctamente a soluciones diferentes. Debemos inspeccionar la distribución de costos, no únicamente el número de iteraciones.

**Ejemplo resuelto 6.** Para $x=(0,4,5,9)$, K=2, la partición $(0,4,5)$ y $(9)$ da centros 3 y 9, umbral 6, costo $9+1+4=14$. Es estable. La partición $(0,4)$ y $(5,9)$ da centros 2 y 7, umbral 4.5 y costo 16; también es estable, pero peor. Una inicialización cerca de 2 y 7 no está obligada a escapar. El costo 14 tampoco es una prueba general de óptimo global en un problema grande, aunque aquí se pueden enumerar todas las divisiones contiguas.

Para mejorar el resultado ejecutamos múltiples reinicios y conservamos el menor J. Si una corrida independiente tiene probabilidad p de encontrar una solución satisfactoria, B reinicios independientes dan probabilidad $1-(1-p)^B$ de encontrar al menos una. El valor de p es desconocido, por lo que esta expresión es una ilustración y no una garantía práctica.

## 7. Inicialización K-means++

Elegimos el primer centro uniformemente entre las observaciones. Para cada punto calculamos $D_i^2=\min_{c\in C}\|x_i-c\|^2$ y seleccionamos el siguiente con probabilidad

$$P(i)=\frac{D_i^2}{\sum_j D_j^2}.$$

La regla favorece puntos mal representados por los centros existentes, no simplemente el más lejano. La inicialización estándar D² cuenta con una garantía de aproximación esperada de orden logarítmico en K para la distorsión inicial respecto al óptimo; no significa que cada semilla alcance la mejor partición. Scikit-learn utiliza una variante voraz que ensaya candidatos adicionales. En el laboratorio B implementamos la regla de una sola candidatura para entender la idea y comparamos cien corridas por método.

**Ejemplo resuelto 7.** Para $x=(0,1,3)$, si el primer centro es 0, las distancias cuadradas son 0, 1 y 9. La probabilidad de seleccionar 3 es 0.9 y la de seleccionar 1 es 0.1. Si todos los puntos restantes tienen distancia cero, no existen K posiciones distintas; el algoritmo debe tratar el caso degenerado sin dividir por cero.

![Distribución de la inercia después de inicializaciones aleatorias y D²](figuras/03-inicializacion.png)

## 8. Geometría de Voronoi y fronteras

Cada centro define una celda de Voronoi: todos los puntos cuya distancia a él no supera la distancia a los restantes. Desarrollando la desigualdad entre centros a y b,

$$\|x-a\|^2\leq\|x-b\|^2\iff 2(b-a)^Tx\leq\|b\|^2-\|a\|^2.$$

Cada celda es intersección de semiespacios convexos. Por eso un solo centro no puede representar una región con forma de luna que rodea otra región. Si un fenómeno presenta una variedad curvada, puede ser necesario usar varios prototipos para representarla; ello ya no equivale a un grupo físico por centro. Este argumento reutiliza la geometría de 1-NN de la Clase 25, pero allí cada observación del entrenamiento es un prototipo. En K-means los prototipos se optimizan mediante el objetivo de distorsión.

**Ejemplo resuelto 8.** Con centros $(0,0)$ y $(2,4)$, la frontera satisface $4x_1+8x_2=20$, o $x_1+2x_2=5$. Es perpendicular al vector que conecta los centros y pasa por su punto medio $(1,2)$. Comprueba que ambos centros caen en lados diferentes.

## 9. Varianza intra-grupo, entre grupos y total

Sea $\bar x$ la media global. Escribimos $x_i-\bar x=(x_i-\mu_{z_i})+(\mu_{z_i}-\bar x)$. Al elevar al cuadrado y sumar, los términos cruzados desaparecen porque cada centro es la media de su grupo. Así,

$$\sum_i\|x_i-\bar x\|^2=\underbrace{\sum_i\|x_i-\mu_{z_i}\|^2}_{W}+\underbrace{\sum_k n_k\|\mu_k-\bar x\|^2}_{B}.$$

Minimizar la dispersión interna W equivale a maximizar la dispersión entre grupos B para los mismos datos. Esto no autoriza un contraste ANOVA convencional después de encontrar grupos con esos mismos datos: la partición fue elegida para maximizar precisamente la separación. Otra identidad útil es $\sum_{i,j\in G}\|x_i-x_j\|^2=2n_G\sum_{i\in G}\|x_i-\bar x_G\|^2$, obtenida expandiendo ambos cuadrados. La ponderación por tamaño es crucial.

**Ejemplo resuelto 9.** Para $(0,2,6,8)$, centros 1 y 7, media global 4: $W=4$, $B=2(1-4)^2+2(7-4)^2=36$, y $T=40$. La razón $B/T=0.9$ indica que la partición explica mucha dispersión geométrica, pero no expresa un nivel de significación estadística.

## 10. Escalas físicas, ponderación y Mahalanobis

Un cambio de unidades equivale a transformar $x'=Ax$. La distancia en las nuevas coordenadas se convierte en $(x-z)^TA^TA(x-z)$. Para una diagonal $A$ con entradas $1/s_j$ obtenemos la distancia euclídea estandarizada. La media de entrenamiento se resta por conveniencia numérica; restar una constante común no altera distancias. Si disponemos de una matriz de ruido positiva definida $\Sigma$, podemos blanquear mediante Cholesky: $\Sigma=LL^T$, $u=L^{-1}x$. Entonces $\|u-v\|^2=(x-z)^T\Sigma^{-1}(x-z)$. Es una elección razonable si queremos comparar desplazamientos en relación con incertidumbres instrumentales conocidas. No es obligatorio utilizar la covarianza global, que puede contener justamente la separación física que queremos detectar.

El escalado estadístico tampoco es universal. Si una señal débil pero muy precisa tiene importancia física, normalizar por dispersión total puede reducirla; si una característica de ruido tiene varianza pequeña, estandarizarla puede amplificarla. Seleccionar transformaciones con criterios físicos antes de inspeccionar los resultados evita ajustar arbitrariamente la geometría al agrupamiento deseado.

**Ejemplo resuelto 10.** Las observaciones $a=(0,0)$, $b=(1,100)$, $x=(0.9,0)$ dan distancias cuadradas a a y b iguales a 0.81 y 10000.01. Al expresar el segundo canal en unidades cien veces mayores, pasan a 0.81 y 1.01. Si además su incertidumbre es 200 unidades originales, la distancia ponderada a b es $0.01+0.25=0.26$ y a a sigue siendo 0.81: cambia la asignación. La ponderación expresa qué diferencias consideramos relevantes.

![Efecto de las unidades sobre la estructura detectada](figuras/05-escalado.png)

## 11. Selección del número de grupos

Definimos $J_K^*=\min J$ con K centros. Añadir un centro a una solución de K centros no puede incrementar el mínimo: podemos reproducir las asignaciones anteriores o mejorar alguna. Por tanto $J_{K+1}^*\leq J_K^*$. Con K=n, cada observación puede ser su propio centro y J=0. En la práctica las inercias de soluciones locales pueden no ser monótonas si las inicializaciones son malas. El método del codo busca una región en la cual la reducción marginal se hace pequeña; no existe una regla universal para determinar el codo y a veces no hay uno claro.

Un criterio útil es la silueta. Sea a(i) la distancia media de i a otros puntos de su grupo, excluyendo al propio punto, y b(i) la menor distancia media hacia otro grupo. Entonces

$$s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}.$$

Se adopta cero para grupos unitarios y casos degenerados; la silueta global promedia sobre observaciones. Requiere al menos dos grupos y menos grupos que observaciones. Valores cerca de uno indican cohesión y separación; negativos sugieren asignaciones dudosas. Es una medida geométrica interna, no certifica un mecanismo físico. Se calcula normalmente con distancia euclídea sin cuadrar, no con la función de pérdida de K-means directamente.

**Ejemplo resuelto 11.** Para los grupos $(0,2)$ y $(8,10)$, la silueta de 2 tiene a=2, b=(6+8)/2=7. Por tanto s=5/7≈0.7143. Para 0, a=2, b=9, s=7/9. La silueta media de los cuatro puntos vale aproximadamente 0.7460. El laboratorio C calcula inercia y silueta para K entre 1 y 8 sin usar etiquetas para elegir K.

![Inercia y silueta frente al número de centros](figuras/04-seleccion.png)

## 12. Evaluación externa: índice de Rand ajustado

Cuando existen etiquetas de referencia reservadas, podemos comparar particiones sin importar los nombres de los grupos. El índice de Rand utiliza pares de observaciones y compara si están juntos o separados en ambas particiones. El índice ajustado (ARI) descuenta la coincidencia esperada bajo un modelo de azar con tamaños marginales fijos. Si $n_{ab}$ es la tabla de contingencia entre particiones, sean $A=\sum_{ab}\binom{n_{ab}}2$, $P=\sum_a\binom{n_{a\cdot}}2$, $Q=\sum_b\binom{n_{\cdot b}}2$ y $N=\binom n2$. Entonces

$$\mathrm{ARI}=\frac{A-PQ/N}{(P+Q)/2-PQ/N}.$$

La expresión tiene convenciones para particiones degeneradas. Coincidencia perfecta produce uno; valores cercanos a cero son compatibles con el nivel de referencia aleatorio y pueden existir valores negativos. ARI requiere etiquetas externas; usarlo para seleccionar hiperparámetros convierte esa selección en supervisada. En un experimento sintético podemos reservar las etiquetas generadoras para verificar posteriormente si se recuperó la estructura conocida.

**Ejemplo resuelto 12.** Las particiones $(0,0,1,1)$ y $(1,1,0,0)$ tienen ARI 1 aunque la exactitud literal sea 0. Para $(0,1,0,1)$ frente a $(0,0,1,1)$, $A=0$, $P=Q=2$, $N=6$ y ARI = $(-2/3)/(2-2/3)=-1/2$.

## 13. Limitaciones de forma, densidad y valores atípicos

K-means optimiza distancias cuadradas. Los puntos lejanos contribuyen mucho a J, y el algoritmo puede preferir asignar un centro a un único valor extremo o dividir una nube grande antes que representar una pequeña. Si los grupos tienen tamaños, densidades o covarianzas muy diferentes, la solución óptima de distorsión puede no coincidir con la estructura generadora. En datos con anillos, lunas o trayectorias periódicas, una frontera plana puede atravesar un grupo natural. En el laboratorio D evaluamos dos lunas con K=2 y contrastamos la solución con la referencia conocida.

![Grupos no convexos y partición de K-means](figuras/06-lunas.png)

Una alternativa robusta es K-median, que minimiza distancias L1 y actualiza medianas por coordenada. K-medoids restringe los prototipos a observaciones reales y permite disimilitudes más generales. No se debe cambiar a distancia Manhattan conservando la actualización de medias y esperar que el algoritmo siga minimizando ese nuevo criterio. DBSCAN y agrupamiento jerárquico permitirán investigar geometrías diferentes en la próxima clase.

**Ejemplo resuelto 13.** Con $x=(0,1,2,100)$ y un centro, la media es 25.75 y la mediana puede elegirse como 1.5. La media minimiza la suma cuadrática; la mediana minimiza la suma absoluta, que vale $1.5+0.5+0.5+98.5=101$. La enorme diferencia de prototipos revela sensibilidad a atípicos.

## 14. K-means como límite de una mezcla gaussiana

Supongamos K componentes gaussianas isotrópicas, con pesos iguales y covarianza común $\sigma^2I$. El posterior de la variable latente Z es

$$P(Z=k\mid x)=\frac{\exp(-\|x-\mu_k\|^2/(2\sigma^2))}{\sum_j\exp(-\|x-\mu_j\|^2/(2\sigma^2))}.$$

Si un único centro minimiza estrictamente la distancia cuadrada, la razón de probabilidad de otro centro frente a él tiende a cero cuando $\sigma^2\to0$. Dividir numerador y denominador por el exponencial del centro más próximo demuestra este límite. En un empate con priors iguales la masa se reparte entre los minimizadores. EM actualiza las medias mediante responsabilidades continuas; Lloyd es una versión dura de este límite. Para varianza finita, pesos diferentes o covarianzas diferentes, GMM representa distribuciones más ricas y sus fronteras no tienen por qué coincidir con Voronoi. No estamos estimando una probabilidad de fase con K-means.

**Ejemplo resuelto 14.** En una dimensión, centros 0 y 2, x=0.5, distancias cuadradas 0.25 y 2.25. Para $\sigma^2=1$, la probabilidad del primero es $1/(1+e^{-1})≈0.7311$; para $\sigma^2=0.1$, $1/(1+e^{-10})≈0.99995$. Lloyd asigna directamente al primero en ambos casos. Esta diferencia se retomará al estudiar EM.

## 15. Cuantización vectorial y costo computacional

Una vez entrenado K-means, podemos reemplazar cada vector por el centro asignado, conservar su índice y un diccionario de K prototipos. Es compresión con pérdida. Con valores originales de b bits, n vectores de d componentes ocupan ndb bits; un diccionario del mismo formato y los índices requieren aproximadamente $Kdb+n\lceil\log_2K\rceil$ bits, sin contar metadatos. El error de reconstrucción cuadrático total coincide con la inercia. El laboratorio E cuantiza una señal de dos canales; el RMSE por componente se calcula como $\sqrt{J/(nd)}$.

**Ejemplo resuelto 15.** Con 10 000 vectores de 3 componentes de 8 bits y K=16, los datos originales requieren 240 000 bits. El diccionario necesita 384 bits y los índices 40 000 bits: 40 384 bits en total, un factor de compresión aproximado de 5.94. No se ha considerado cabecera ni precisión de los centros.

Un cálculo directo de todas las distancias cuesta $O(nKd)$ por iteración. La actualización de medias puede realizarse en $O(nd+Kd)$ mediante sumas acumuladas. La matriz de distancias ocupa $O(nK)$; una implementación ingenua por broadcasting crea un tensor $n\times K\times d$ y puede agotar memoria. La identidad $\|x-c\|^2=\|x\|^2+\|c\|^2-2x^Tc$ permite utilizar multiplicaciones matriciales y procesar lotes. Debe cuidarse la cancelación numérica cuando los vectores son grandes y casi iguales. MiniBatchKMeans actualiza centros con lotes parciales y puede ser preferible para datos grandes, a costa de una aproximación estocástica.

## 16. Aplicación física: modelo de Ising

Consideremos una red cuadrada periódica de L por L espines $s_i\in\{-1,1\}$ con Hamiltoniano sin campo $E=-J\sum_{\langle i,j\rangle}s_is_j$, contando cada enlace una sola vez. Trabajamos con $J=k_B=1$. La energía por espín y la magnetización absoluta son

$$e=E/L^2,\qquad m=\left|L^{-2}\sum_i s_i\right|.$$

Para cambiar un espín, $\Delta E=2Js_i\sum_{j\sim i}s_j$. Metropolis acepta el cambio con probabilidad $\min(1,e^{-\Delta E/T})$. En una red periódica con L par, los sitios de la misma paridad de tablero de ajedrez no son vecinos; por ello podemos actualizar todos los sitios de una paridad condicionalmente a la otra. En el laboratorio usamos L=12 y dos temperaturas 1.6 y 3.5, ocho cadenas por temperatura, 900 barridos con 500 descartados y una observación cada diez barridos posteriores. Los observables se escalan con cadenas de entrenamiento y se ajustan dos centros, sin usar la temperatura como característica. Se reservan dos cadenas de cada temperatura para comprobar la correspondencia con el régimen generador. Esto es una demostración exploratoria en tamaño finito, no estimación de temperatura crítica. No hemos certificado mezcla ni equilibrio mediante diagnósticos suficientes, y el agrupamiento no constituye evidencia de una transición de fase.

**Ejemplo resuelto 16.** Si los cuatro vecinos y el espín son +1, $\Delta E=8$; a T=2 la aceptación es $e^{-4}≈0.01832$. En una configuración totalmente alineada, cada espín aporta dos enlaces al conteo global, de modo que e=-2 y m=1. Una configuración aleatoria tiene en promedio correlación de vecinos próxima a cero y magnetización pequeña en una red grande. La simetría global $s_i\mapsto-s_i$ conserva e y m; si utilizáramos magnetización con signo, los estados ordenados positivos y negativos podrían parecer grupos diferentes aun perteneciendo al mismo régimen físico.

![Energía y magnetización absoluta: agrupamiento en cadenas de prueba](figuras/07-ising.png)

## 17. Unidades experimentales, estabilidad y fuga

En el laboratorio F generamos 24 unidades con huellas instrumentales independientes de un tratamiento binario y veinte ventanas por unidad. Ajustamos K=24 con las características exclusivamente y después comparamos ARI respecto a identidad y tratamiento. Una partición estable por planta no implica una clasificación del estado hídrico. Para evaluar si los prototipos se transfieren, comparamos distorsión media de prueba con ventanas aleatorias y unidades reservadas. Los modelos utilizan el mismo K=18 y se ajustan por separado. Esto responde a dos preguntas distintas: reconstrucción de nuevas ventanas de unidades conocidas o de unidades completamente nuevas. No se necesita etiqueta para que exista fuga: usar un escalador aprendido con las unidades de prueba también condiciona la representación a datos que no estaban disponibles.

![Identidad frente a tratamiento y distorsión en unidades nuevas](figuras/08-grupos.png)

Para estudiar estabilidad podemos ajustar en remuestras de unidades, proyectar un conjunto de anclaje independiente con cada modelo y comparar las particiones de esos mismos puntos mediante ARI. No debemos comparar índices de etiquetas de remuestras con puntos diferentes. Si la estabilidad es alta y la silueta también, aún se necesita validar la interpretación mediante medidas físicas independientes. Registrar el protocolo, los parámetros de adquisición, el número de unidades, las escalas y las semillas permite reproducir el resultado y detectar factores de confusión. En modelos temporales se recomienda reservar trayectorias completas en lugar de ventanas solapadas.

## 18. Implementación reproducible y proyecto

El laboratorio implementa Lloyd y D² explícitamente, y usa Scikit-learn para contrastar resultados. En `KMeans` especifica `n_clusters`, `n_init`, `random_state`, `max_iter` y `tol`. No asumas que el valor predeterminado de `n_init` es igual en todas las versiones. `fit` estima los centros; `predict` asigna puntos nuevos sin actualizarlos; `transform` devuelve distancias a centros, no responsabilidades probabilísticas. Un pipeline con StandardScaler y KMeans permite aplicar la misma transformación en entrenamiento y prueba. Para interpretar centros en unidades originales utiliza `inverse_transform` del escalador. Si las variables son circulares, como fases de una oscilación, considera representarlas con seno y coseno: 359° y 1° están cerca físicamente aunque sus valores numéricos difieran mucho.

Proyecto: diseña una exploración de estados acústicos o magnetización con al menos dos observables justificados físicamente. Genera o reúne unidades independientes; conserva las etiquetas de referencia aparte si existen. Compara K entre 2 y 6, al menos dos representaciones razonables y múltiples semillas. Muestra la distribución de siluetas, los centros en unidades originales y las limitaciones geométricas. Reserva unidades completas para evaluar distorsión y estabilidad. Finalmente explica qué evidencia adicional sería necesaria para relacionar los grupos con un mecanismo físico. No elijas K utilizando la prueba reservada y no afirmes haber descubierto un estado real si utilizaste solo simulaciones.

## 19. Formulario y errores frecuentes

| Cantidad | Fórmula o significado |
|---|---|
| Distorsión | $J=\sum_i\min_k\|x_i-\mu_k\|^2$ |
| Asignación | $z_i=\arg\min_k\|x_i-\mu_k\|^2$ |
| Centro | $\mu_k=\sum_{z_i=k}x_i/n_k$ |
| D² | $P(i)=D_i^2/\sum_j D_j^2$ |
| Descomposición | $T=W+B$ |
| Silueta | $(b-a)/\max(a,b)$ |
| Costo de Lloyd | $O(nKd)$ por iteración |

Errores que debes evitar: utilizar la distancia cuadrada como métrica que satisface desigualdad triangular (no la satisface); interpretar los índices de grupo como etiquetas reales; elegir K por inercia mínima; confundir silueta alta con significación física; comparar inercias obtenidas en escalas diferentes; utilizar las etiquetas externas para escoger la solución y después presentarla como no supervisada; calcular medias de grupos vacíos; extrapolar la solución a otra población sin validar; interpretar cada configuración de una cadena MCMC como unidad independiente. Antes de aceptar resultados, comprueba número de centros distintos, tamaños de grupos, convergencia, estabilidad y coherencia de unidades.

## 20. Cierre y autoevaluación

Explica con tus palabras por qué la etapa de actualización es estrictamente convexa para grupos no vacíos y la optimización conjunta no lo es. Deriva la frontera entre dos centros y explica por qué dos lunas son difíciles de separar. Razona por qué una curva de inercia decreciente no prueba que existan grupos y por qué la silueta puede favorecer una partición físicamente incorrecta. Finalmente, distingue una predicción sobre una ventana nueva y una predicción sobre una unidad nueva. Si puedes resolver estos problemas sin consultar el formulario, continúa con las diez actividades y la evaluación. En la siguiente clase analizaremos DBSCAN y agrupamiento jerárquico, que relajan algunas de las restricciones geométricas de K-means.

Consulta las [referencias](referencias.md) para distinguir el desarrollo de los libros de las ampliaciones didácticas.
