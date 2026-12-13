# Clase 25 — K vecinos más próximos y clasificación basada en distancias

## 0. Ruta de aprendizaje

Módulo II, Unidad 7. Tiempo sugerido: 12–14 horas. Antes de comenzar, repasa las normas de la Clase 6, la covarianza de la Clase 15, el riesgo de decisión de la Clase 13 y la validación de las clases 22–24. Hoy construiremos un clasificador sin ajustar una función paramétrica global. Deduciremos sus probabilidades locales, estudiaremos la geometría de las métricas y verificaremos sus limitaciones mediante simulaciones. Al terminar debes poder implementar el algoritmo, justificar una métrica con unidades físicas, escoger el número de vecinos sin contaminar la prueba y distinguir una buena validación de una fuga de información. Utiliza los [laboratorios](laboratorio.ipynb), intenta los [ejercicios](ejercicios.ipynb) antes de consultar las [soluciones](soluciones.ipynb) y resuelve la [evaluación](evaluacion.md).

## 1. Aprendizaje basado en instancias

Tenemos una muestra supervisada $D=\{(x_i,y_i)\}_{i=1}^n$, con $x_i\in\mathbb R^d$ y etiquetas $y_i\in\{1,\ldots,C\}$. En regresión logística ajustamos pesos para definir una superficie global; en LDA estimamos medias y una covarianza. KNN (k-nearest neighbors) guarda las observaciones y utiliza una regla local cuando recibe una consulta. El entrenamiento puede consistir en almacenar una matriz, transformar características y construir un índice de búsqueda. No hay una fase de ajuste de coeficientes de la frontera, pero sí hay decisiones que aprender de los datos: escalas, métrica, k, representación y criterio de voto. Por ello no es correcto decir que KNN carece de parámetros en cualquier sentido. Es no paramétrico porque su complejidad funcional no está restringida a un número fijo de coeficientes a medida que crece la muestra.

El supuesto esencial es que puntos próximos en una representación informativa tienden a tener respuestas parecidas. No se desprende de la definición de distancia: debe sustentarse en la física y comprobarse en prueba. Dos emisiones acústicas pueden tener la misma amplitud y frecuencias diferentes; si la frecuencia distingue mecanismos, una métrica que solamente considera amplitud será inadecuada. Tampoco conviene usar números de identificación como magnitudes ordinales: la planta 12 no es necesariamente más parecida a la planta 13 que a la planta 2.

**Ejemplo 1.** Una consulta de amplitud 2.1 (unidades normalizadas) se compara con cuatro registros de amplitudes 0.5, 1.8, 2.4 y 3.2, cuyas clases son 0, 1, 1, 0. Las distancias absolutas son 1.6, 0.3, 0.3 y 1.1. Para k=3 los vecinos tienen etiquetas 1, 1 y 0: el voto es 1. Para k=4 aparece un empate entre clases. En esta clase definiremos una política explícita: menor índice de clase en empate de votos y menor índice de observación en empate de distancia; otras bibliotecas pueden emplear criterios distintos.

## 2. Qué es una distancia

Una métrica $d(x,z)$ satisface no negatividad, identidad de los indiscernibles, simetría y desigualdad triangular. La última dice $d(x,z)\le d(x,u)+d(u,z)$ y hace posible descartar regiones completas en ciertos índices de búsqueda. Una similitud no es automáticamente una métrica. Por ejemplo, el producto escalar depende de los módulos y puede ser negativo; el cuadrado de la distancia euclídea tampoco cumple la desigualdad triangular, aunque ordena los vecinos exactamente igual que la distancia euclídea.

Para $p\ge1$, la familia Minkowski define

$$d_p(x,z)=\left(\sum_{j=1}^d |x_j-z_j|^p\right)^{1/p}.$$

En particular $p=1$ es Manhattan, $p=2$ es Euclídea, y $p\to\infty$ produce Chebyshev, $d_\infty=\max_j|x_j-z_j|$. La desigualdad triangular de Minkowski se sigue de Hölder para $p>1$: escribiendo $s=u+v$, $\sum |s_j|^p\le \sum (|u_j|+|v_j|)|s_j|^{p-1}\le (\|u\|_p+\|v\|_p)\|s\|_p^{p-1}$. Dividimos por $\|s\|_p^{p-1}$ si no es cero. Para $p=1$ basta sumar la desigualdad triangular escalar. Para $p<1$ la expresión no es una norma: los vectores (1,0) y (0,1) tienen longitud uno, pero la suma tiene longitud $2^{1/p}>2$.

![Bolas unitarias en distintas métricas](figuras/01-metricas.png)

La bola unidad contiene los puntos a distancia no superior a uno del centro; su forma determina qué direcciones reciben más o menos penalización. En Manhattan una desviación de una unidad en cada componente suma dos; en Euclídea es $\sqrt2$; en Chebyshev solo importa la desviación máxima. Elegir una métrica equivale a establecer qué significa proximidad, no a una transformación puramente estética de un gráfico.

**Ejemplo 2.** Desde (0,0), A=(2,0) y B=(1.2,1.2). Manhattan elige A (2 frente a 2.4); Euclídea elige B (2 frente a 1.697); Chebyshev elige B (2 frente a 1.2). La etiqueta puede cambiar sin que cambie ningún dato. El laboratorio A reproduce este cálculo.

## 3. Unidades físicas y escalado

La distancia entre un espectro con frecuencia en Hz y amplitud en voltios no debería depender de escribir kHz en vez de Hz. Si sumamos las diferencias cuadráticas sin escalado, cambiar la unidad de una columna cambia su importancia relativa. La estandarización transforma $z_j=(x_j-\mu_j)/s_j$, donde media y desviación estándar se estiman exclusivamente con entrenamiento. La distancia euclídea en las variables estandarizadas equivale a $\sqrt{\sum (x_j-x'_j)^2/s_j^2}$. Las escalas deben ser positivas; una columna constante no aporta distinción dentro de entrenamiento. Un transformador robusto basado en mediana y rango intercuartílico puede ser útil cuando unos pocos impulsos extremos distorsionan la desviación, pero debe validarse.

**Ejemplo 3.** Una consulta tiene frecuencia 1000 Hz y amplitud 0.5 V. A=(1010,0.9), B=(1030,0.51). Sin escalar, A está a unos 10 y B a 30. Si las escalas físicas son 100 Hz y 0.1 V, las distancias pasan a $\sqrt{0.1^2+4^2}=4.001$ y $\sqrt{0.3^2+0.1^2}=0.316$. Ahora B es más próximo. Si se cambia Hz por kHz y se cambia también la escala a 0.1 kHz, las distancias permanecen invariantes. No confundas la dispersión de una característica con su incertidumbre instrumental: la primera puede contener señal auténtica entre estados. La segunda puede provenir de calibración. Ponderar por incertidumbre requiere un modelo de ruido, no solo aplicar un escalador.

![Cambio de unidades y estandarización](figuras/02-escalado.png)

## 4. Mahalanobis y geometría del ruido

Si dos sensores tienen errores correlacionados con covarianza $\Sigma\succ0$, la forma cuadrática $d_M^2(x,z)=(x-z)^T\Sigma^{-1}(x-z)$ mide la desviación en unidades de incertidumbre conjunta. Factorizamos $\Sigma=LL^T$ por Cholesky y obtenemos $d_M(x,z)=\|L^{-1}(x-z)\|_2$. De aquí se deducen todas las propiedades métricas: es una norma euclídea en coordenadas transformadas por una aplicación invertible. Para una covarianza singular, la pseudoinversa puede dar distancia cero entre puntos distintos; una contracción positiva evita ese problema. En implementación se resuelve un sistema triangular, sin calcular la inversa explícita. Si la covarianza se estima de datos, se estima solo dentro de cada fold. La covarianza global de la mezcla de estados y la covarianza del ruido condicionado a estado representan cantidades distintas.

**Ejemplo 4.** Para $\Sigma=\begin{pmatrix}1&0.9\\0.9&1\end{pmatrix}$, los modos (1,1) y (1,-1) tienen autovalores 1.9 y 0.1. Las diferencias A=(1,1) y B=(0.5,-0.5) dan distancias cuadradas 2/1.9 y 0.5/0.1, respectivamente. Euclídea prefiere B, mientras Mahalanobis prefiere A. La dirección común es ruidosa y las diferencias en el modo antisimétrico son más significativas. Una forma cuadrática aprendida para discriminar clases puede ser distinta de la covarianza del ruido; no supongas que una estimación global es óptima.

![Elipses de igual distancia en ruido correlacionado](figuras/03-mahalanobis.png)

## 5. Otras disimilitudes y representaciones

La distancia coseno $1-x^Tz/(\|x\|\|z\|)$ ignora amplitud global y resulta útil cuando la forma espectral interesa más que la energía total. No está definida para el vector cero y no cumple en general la desigualdad triangular. Para vectores unitarios, $\|u-v\|_2^2=2(1-u^Tv)$: la ordenación es la misma que por distancia coseno. La distancia angular $\arccos(u^Tv)$ sí es una métrica sobre la esfera. Hamming cuenta componentes que difieren, y es adecuada para patrones discretos cuando las posiciones son comparables. Si las características tienen naturaleza mixta, no sumes números arbitrarios: construye una representación coherente, por ejemplo indicadores binarios para categorías no ordenadas y escalas explícitas para variables continuas. En series temporales, un desplazamiento de fase puede aumentar Euclídea aunque el fenómeno sea idéntico; construir características invariantes o alinear registros es una decisión física previa. Normalizar cada ventana a norma uno elimina información de energía, que podría ser precisamente el indicador de déficit hídrico.

**Ejemplo 5.** Sean $u=(1,2)$, $v=(2,4)$, $w=(2,1)$. Coseno considera u y v idénticos en dirección; coseno(u,w)=4/5. Euclídea obtiene $\|u-v\|=\sqrt5$, $\|u-w\|=\sqrt2$, y prefiere w. Si el detector tiene ganancia desconocida y solo importa la forma, coseno puede ser adecuado. Si la amplitud es informativa, eliminarla perjudica la clasificación.

## 6. Algoritmo, voto y empate

Para cada consulta, calcula las distancias a los n registros, selecciona los k menores y acumula sus votos. Si $N_k(x)$ es el conjunto de índices vecinos, el estimador de probabilidad local es

$$\hat\eta_c(x)=\frac1k\sum_{i\in N_k(x)}\mathbf1(y_i=c),\qquad \hat y(x)=\arg\max_c\hat\eta_c(x).$$

Las probabilidades suman uno y son no negativas. El k debe ser entero entre uno y n; si k=n el algoritmo predice únicamente la clase mayoritaria global. Un k impar evita empates de votos binarios uniformes pero no evita empates de distancia ni empates multiclase. En tres clases, k=5 puede generar votos 2,2,1. La salida depende de cómo se ordena el conjunto en los empates; duplicados con etiquetas incompatibles requieren una política. El código de la práctica usa ordenamiento estable y etiquetas ordenadas para hacer explícita esa elección. La biblioteca puede devolver otra clase si el último vecino tiene la misma distancia que otro no seleccionado. Una comparación numérica entre implementaciones requiere ausencia de esos empates o reglas idénticas.

**Ejemplo 6.** Para k=5, etiquetas A,A,B,B,C, las probabilidades son 0.4,0.4,0.2. Con pérdida cero-uno ambas primeras decisiones tienen riesgo estimado 0.6. No existe una justificación probabilística para elegir A sobre B sin una regla adicional. Un experimento reproducible debe especificar la elección, no esconderla en el orden de las filas.

## 7. Estimación local de densidad y Bayes

Bishop §2.5.2 conecta KNN con la estimación no paramétrica. Consideremos una bola de volumen $V$ centrada en x, expandida hasta incluir k observaciones. Si la densidad cambia poco en la bola, su masa aproximada es $p(x)V$. De la frecuencia k/n resulta $\hat p(x)=k/(nV)$. Si la clase c tiene $n_c$ registros y la bola contiene $k_c$ de ellos, $\hat p(x|c)=k_c/(n_cV)$ y $\hat P(c)=n_c/n$. Sustituimos estas expresiones en Bayes:

$$\hat P(c|x)=\frac{(k_c/(n_cV))(n_c/n)}{k/(nV)}=\frac{k_c}{k}.$$

El mismo volumen se utiliza para todas las clases. Este argumento es local y no garantiza que la función de densidad adaptativa se integre a uno en todo el espacio; para una muestra finita, a gran distancia la densidad estimada cae como $\|x\|^{-d}$ y su integral radial se comporta como $\int dr/r$. Es una herramienta de estimación local, no un modelo generativo global normalizado. La probabilidad de clase sí suma uno porque todos los votos se reparten entre clases. En un dominio con borde, la bola puede extenderse fuera del soporte; la estimación de densidad se sesga, aunque el voto siga siendo válido como regla local.

**Ejemplo 7.** En 200 observaciones, 50 son de estado A. Una bola de volumen 0.4 contiene 10 observaciones, seis A. La densidad local total estimada es 10/(200×0.4)=0.125; la de A es 6/(50×0.4)=0.3. Bayes da 0.3×0.25/0.125=0.6. El valor coincide con el voto y no con la proporción global 0.25. La densidad tiene unidades inversas al volumen de características; la probabilidad es adimensional.

## 8. Voronoi y fronteras de decisión

Para k=1 y Euclídea, cada observación ocupa una celda de Voronoi. La celda de a consiste en las consultas x para las cuales $\|x-a\|^2\le\|x-b\|^2$ para todo otro punto b. Expandimos y cancelamos $x^Tx$:

$$2(b-a)^Tx\le b^Tb-a^Ta.$$

La igualdad es el hiperplano perpendicular al segmento ab que pasa por su punto medio. La celda es una intersección de semiespacios convexos; una región de clase puede ser la unión no convexa y desconectada de varias celdas. Al aumentar k, las fronteras dejan de corresponder solo a las celdas individuales y se suavizan en general, aunque no hay garantía de que cada frontera se vuelva monótonamente más simple.

**Ejemplo 8.** A=(0,0), B=(2,1) tienen frontera $4x_1+2x_2=5$. El punto (1,0) está del lado de A, y (1,1) del lado de B. El punto medio (1,0.5) empata. Los puntos en la misma región no tienen por qué estar cerca entre sí; comparten el vecino que gana. Si A y B pertenecen a la misma clase, esa arista no es una frontera de clasificación.

![Celdas de Voronoi y fronteras para distintos k](figuras/04-fronteras.png)

## 9. Voto ponderado y probabilidades extremas

El voto uniforme trata por igual al vecino más cercano y al k-ésimo. Un voto ponderado usa $a_i\ge0$ y normaliza por $\sum a_i$. Por ejemplo $a_i=1/d_i$ cuando todas las distancias son positivas. Si hay coincidencias exactas, utilizamos exclusivamente los vecinos seleccionados con distancia cero. Esto evita división por cero y concuerda con el comportamiento habitual de pesos por distancia de scikit-learn. Un núcleo gaussiano $\exp(-d_i^2/(2h^2))$ ofrece otra opción; en distancias extremas se puede usar un desplazamiento logarítmico para evitar subdesbordamiento. El ancho h y k se seleccionan mediante validación. Pesos altos no equivalen a más observaciones: la cantidad efectiva $(\sum a_i)^2/\sum a_i^2$ puede ser mucho menor que k. Las etiquetas repetidas y los vecinos dependientes reducen aún más la información independiente.

**Ejemplo 9.** Tres vecinos a distancias 0.1,0.5,0.6, con etiquetas 1,0,0, dan voto uniforme 1/3 para clase 1. El voto inverso da $10/(10+2+1.667)=0.7317$, que cambia la decisión. Con costos de error asimétricos no es obligatorio decidir a 0.5: para falsos positivos de costo 1 y falsos negativos de costo 4 se predice clase positiva si $p\ge1/5$. La estimación local puede producir ceros y unos exactos incluso si la probabilidad verdadera no es extrema. El suavizado $(k_c+\alpha)/(k+C\alpha)$ evita extremos para votos uniformes, pero su interpretación como posterior Dirichlet supone un modelo local de etiquetas intercambiables; no garantiza calibración en prueba.

## 10. KNN como regresor y suavizador

El mismo principio permite predecir una magnitud continua:

$$\hat f(x)=\frac{\sum_{i\in N_k(x)}a_i y_i}{\sum_{i\in N_k(x)}a_i}.$$

Bajo pérdida cuadrática, el promedio ponderado minimiza la suma local de cuadrados. Para demostrarlo, derivamos $\sum a_i(y_i-t)^2$ respecto a t, igualamos a cero y observamos que la segunda derivada $2\sum a_i$ es positiva. KNN con pesos positivos no extrapola más allá del rango de respuestas observadas. Una ley de calentamiento creciente continuará creciendo fuera de la región medida, mientras que un promedio de vecinos quedará limitado a temperaturas ya registradas. No es un fallo de la implementación, sino una restricción estructural.

**Ejemplo 10.** Tres sensores próximos miden 19,20 y 23 °C. Uniformemente estimamos 20.667 °C. Con pesos 1,2,1 se obtiene 20.5 °C. Un punto fuera del rango espacial de sensores puede seguir recibiendo una estimación aparentemente precisa; para detectar ese caso conviene registrar la distancia al k-ésimo vecino y comprobar si es compatible con distancias habituales de validación.

## 11. Sesgo, varianza y selección de k

Supongamos etiquetas binarias con probabilidad verdadera $\eta(x)$ suave y vecinos independientes condicionalmente a sus posiciones. El voto tiene esperanza condicional $k^{-1}\sum\eta(x_i)$ y varianza $k^{-2}\sum\eta(x_i)(1-\eta(x_i))\le1/(4k)$. Si $\eta$ es Lipschitz con constante L, la diferencia entre la esperanza y $\eta(x)$ está acotada por $Lr_k$, donde $r_k$ es la distancia al k-ésimo vecino. Aumentar k reduce la componente de varianza, pero normalmente amplía el radio y puede aumentar el sesgo. Con k=1 se memoriza ruido de etiquetas; con k muy grande se diluyen regiones minoritarias. La elección depende de densidad, ruido, dimensión y métrica. No existe un k óptimo universal ni una garantía de que $\sqrt n$ sea óptimo en muestras finitas.

![Error en función de k](figuras/05-k.png)

**Ejemplo 11.** En una región con $\eta=0.7$ y k=25, suponiendo etiquetas iid con esa probabilidad, la varianza del voto es 0.21/25=0.0084. Con k=100 baja a 0.0021. Si los 100 vecinos incluyen un estado físico distinto con probabilidad media 0.55, aparece un sesgo −0.15 y MSE 0.0225 más varianza: incrementar k empeoró el estimador aunque redujo el ruido de conteo. En la práctica no conocemos $\eta$ y utilizamos validación para evaluar el compromiso.

## 12. Consistencia y límite de 1-NN

Bajo condiciones iid usuales en dimensión euclídea finita, si $k_n\to\infty$ y $k_n/n\to0$, el estimador de clasificación KNN es consistente en riesgo (teorema de Stone, enunciado aquí). La intuición combina un radio que se contrae hacia el punto y un número creciente de etiquetas locales, lo que elimina sesgo local y varianza. La demostración general necesita herramientas de diferenciación de medidas y no se sustituye por esta intuición. Para 1-NN, bajo regularidad local, la etiqueta del vecino y la de consulta son dos realizaciones Bernoulli independientes con parámetro $\eta(x)$. Su error condicional límite es $2\eta(1-\eta)$. El riesgo Bayes puntual es $\min(\eta,1-\eta)$; por lo tanto el error límite de 1-NN es a lo sumo dos veces el Bayes. En el caso binario, usando concavidad de $2u(1-u)$, el riesgo global satisface $R_{1NN}\le 2R^*(1-R^*)$. Esto es asintótico, no una garantía sobre un conjunto de prueba concreto. Con datos dependientes o cambio de distribución no se invoca el resultado sin verificar sus hipótesis.

**Ejemplo 12.** Si $\eta(x)=0.8$, Bayes elige clase 1 y se equivoca con probabilidad 0.2. Un vecino independiente tiene probabilidad 0.8 de ser positivo y 0.2 de ser negativo; las discrepancias ocurren con probabilidad $0.8(0.2)+0.2(0.8)=0.32$. Incluso con infinitas observaciones, usar exactamente una etiqueta ruidosa no elimina ese error.

## 13. Maldición de la dimensionalidad

En el hipercubo unidad, una caja centrada en un punto interior con lado s ocupa fracción $s^d$ del volumen, si cabe por completo. Para abarcar el 10 % del volumen, $s=0.1^{1/d}$. En dos dimensiones s≈0.316; en cien s≈0.977. El significado de local se pierde: habría que examinar una gran fracción de cada eje. En una bola euclídea interior $V_d(r)=\pi^{d/2}r^d/\Gamma(1+d/2)$, y el número esperado de observaciones es aproximadamente $np(x)V_d(r)$. Para mantener un radio fijo menor que uno, el número necesario de observaciones puede aumentar enormemente con d. Estas aproximaciones dependen del soporte y no describen directamente todos los datos reales: una variedad de dimensión intrínseca pequeña puede permitir vecindarios útiles incluso con muchas columnas.

Para X,Z uniformes independientes en el hipercubo, $S=\|X-Z\|^2=\sum_j (X_j-Z_j)^2$. En una coordenada, $E[(X-Z)^2]=1/6$ y $E[(X-Z)^4]=1/15$ (integrando $2\int_0^1u^m(1-u)du$). Así $E[S]=d/6$, $\operatorname{Var}(S)=7d/180$ y el coeficiente de variación de S es $\sqrt{7/(5d)}$. Las distancias cuadradas relativas se concentran. Esto no demuestra por sí solo que todo vecino sea indistinguible ni implica que todos los clasificadores fracasen: el número de puntos, dependencia y estructura importan.

**Ejemplo 13.** Para d=2, el coeficiente de variación de S es 0.8367; para d=200 es 0.08367. Las mismas diferencias informativas de dos canales pueden quedar diluidas si añadimos 198 canales de ruido estandarizados. El laboratorio D cuantifica esa pérdida de exactitud con datos de prueba independientes.

![Concentración de distancias y dimensión irrelevante](figuras/06-dimension.png)

## 14. Selección de características y métricas aprendidas

Una solución a dimensión elevada es usar variables físicamente informativas, reducir ruido mediante filtros justificados y elegir una representación compacta. PCA conserva direcciones de alta varianza, no necesariamente las que discriminan clases. Una característica de pequeña varianza puede identificar una transición de estado con gran precisión. PCA, escalado, selección supervisada y aprendizaje de métrica deben ajustarse solo con entrenamiento dentro del fold; si se aplican antes de dividir, las transformaciones conocen información del conjunto que supuestamente está oculto. La familia $d_M^2=(x-z)^TM(x-z)$ con $M\succeq0$ incluye ponderación diagonal y métricas aprendidas. Si $M=A^TA$ con rango reducido, se mide la distancia entre las proyecciones Ax; en el espacio original es una pseudométrica. Regularizar M evita amplificar direcciones que contienen solamente ruido. No hace falta aprender M en esta clase; basta entender la conexión con transformaciones lineales y futuros métodos de representación.

## 15. Complejidad computacional

Una búsqueda exhaustiva para q consultas cuesta aproximadamente $O(qnd)$ para distancias, más el costo de selección. Ordenar completamente las n distancias cuesta $O(n\log n)$ por consulta; una selección parcial puede ser lineal en promedio y luego ordenar los k elegidos. Almacenar todas las distancias requiere $O(qn)$; por bloques se puede limitar esa memoria. Para d grande, KDTree y BallTree pueden degradarse hacia búsqueda exhaustiva, porque los límites de distancia descartan pocas ramas. No prometemos complejidad logarítmica universal. KDTree divide por coordenadas; BallTree agrupa puntos en bolas y usa cotas por la desigualdad triangular. En ambos casos el costo real depende de distribución, dimensión, métrica y tamaño de hoja. Para millones de embeddings, los métodos aproximados intercambian recuperación de vecinos por latencia y memoria; serán tema de sistemas ML. Compara resultados y recursos con mediciones repetidas en el mismo equipo; un tiempo aislado no es una ley asintótica.

**Ejemplo 14.** Con n=100000, d=32 y q=1000, una matriz de distancias en float64 ocupa 800 MB decimales. Procesar 100 consultas a la vez reduce esa matriz a 80 MB; todavía se deben contar temporales y la matriz de entrenamiento. Si solo necesitamos etiquetas, no es necesario almacenar la matriz completa. Una biblioteca vectorizada puede aprovechar operaciones matriciales y trabajar por bloques.

## 16. Evaluación, calibración y selección sin fuga

Seleccionamos k, p, pesos y escalador mediante validación cruzada en entrenamiento; una prueba independiente se usa después de congelar la configuración. Para una clasificación binaria desbalanceada, exactitud puede ocultar incapacidad de detectar positivos. Compara balanced accuracy, sensibilidad y especificidad, AUC y pérdida probabilística. Para KNN, la probabilidad uniforme toma valores múltiplos de 1/k. Una puntuación de uno no significa certeza física; log-loss penaliza especialmente predicciones extremas erróneas. Brier es el promedio del cuadrado de diferencia entre probabilidad y etiqueta. En aplicaciones con abstención puede definirse un radio máximo o un umbral de confianza, ajustado en validación y evaluado junto con cobertura de decisiones. Un punto lejano a todo entrenamiento puede tener todos los vecinos de la misma clase: una unanimidad no detecta por sí sola estar fuera de distribución.

![Selección en validación y comparación de métricas](figuras/07-validacion.png)

**Ejemplo 15.** Con 95 registros normales y cinco alterados, un modelo que siempre predice normal alcanza 95 % de exactitud y sensibilidad cero. Su balanced accuracy es (1+0)/2=0.5. Si interesa detectar alteraciones, selecciona el modelo y el umbral según costos y rendimiento de validación, no según exactitud exclusivamente. Una prevalencia distinta en despliegue requiere estudiar si es defendible un ajuste de priors (Clase 23); no multipliques votos arbitrariamente sin verificar el modelo de cambio de distribución.

## 17. Aplicación a señales físicas y unidades experimentales

Imagina 40 plantas medidas durante veinte ventanas cada una, y un tratamiento asignado a cada planta. Las ventanas pueden compartir identidad espectral, posición del sensor, ruido ambiental y estado hídrico. Con partición aleatoria por ventanas, los vecinos casi idénticos de una planta suelen estar en entrenamiento, y el clasificador puede memorizar la identidad sin aprender señales generalizables. Para predecir en plantas nuevas, divide por plantas con GroupKFold o StratifiedGroupKFold y comprueba intersección vacía de identificadores. Si la meta fuera anticipar el estado futuro en las mismas plantas, una separación temporal sería más coherente. El diseño define la pregunta; un resultado alto para una pregunta no responde automáticamente otra. No uses la etiqueta como característica, ni variables posteriores al tratamiento que no estarán disponibles al predecir, ni transformaciones ajustadas con la prueba.

![Comparación de particiones por ventanas y por plantas](figuras/08-grupos.png)

**Ejemplo 16.** En un diseño con 40 plantas y 20 ventanas, el número de registros es 800 pero no el número de plantas independientes. Un método KNN puede elegir tres vecinos de la misma planta que la consulta. Si su etiqueta es fija por planta, acertará sin aprender ninguna relación física generalizable. En el laboratorio F generamos identidades aleatorias independientes de la etiqueta y comprobamos que una validación por grupos reduce esa ventaja. Los datos son sintéticos; no constituyen una conclusión sobre plantas reales. Para una investigación real, define grupos según el nivel de asignación del tratamiento, separa campañas si hay efectos de día y documenta los costos de error antes de medir desempeño.

## 18. Laboratorios, flujo reproducible y proyecto

Las seis prácticas del notebook ejecutado generan las ocho figuras de esta teoría. A compara Minkowski, unidades y Mahalanobis; B construye fronteras y verifica un algoritmo propio contra sklearn; C compara k, pesos y regresión; D simula concentración de distancias; E selecciona hiperparámetros mediante Pipeline y GridSearchCV sin mirar prueba; F compara particiones por ventanas y por grupos. En cada práctica distingue la hipótesis, la variable que se modifica y la métrica evaluada. Repite con otra semilla y comenta si los resultados cualitativos se mantienen. No elijas una configuración por una única gráfica favorable. El código usa NumPy, SciPy, Matplotlib y Scikit-learn del entorno del curso.

Proyecto integrador: diseña un clasificador para estados sintéticos de una señal con dos canales informativos y cuatro de ruido. Genera grupos que representen unidades independientes; define un mecanismo físico plausible para las variables, incluye las unidades, especifica la distribución de ruido y evita utilizar identificadores como entradas salvo en un control negativo de fuga. Reserva grupos completos para prueba. Compara KNN sin escalado, escalado, y una representación seleccionada dentro de validación. Incluye un clasificador logístico como referencia de la Clase 23. Ajusta k y pesos con un pipeline. Reporta matriz de confusión, balanced accuracy, Brier y distribución de radios de vecindad; muestra cómo cambia el desempeño si se duplica una característica. Evalúa al final la prueba solo una vez y escribe qué limitaciones del modelo impiden inferir causalidad. La rúbrica se encuentra en la evaluación.

## 19. Formulario y errores frecuentes

| Concepto | Expresión |
|---|---|
| Minkowski | $d_p=(\sum |x_j-z_j|^p)^{1/p}$ |
| Mahalanobis | $d_M^2=(x-z)^T\Sigma^{-1}(x-z)$ |
| Posterior local | $\hat\eta_c=k_c/k$ |
| Voto ponderado | $\hat\eta_c=\sum a_i\mathbf1(y_i=c)/\sum a_i$ |
| Regresión local | $\hat f=\sum a_i y_i/\sum a_i$ |
| Varianza del voto iid homogéneo | $\eta(1-\eta)/k$ |
| Radio local aproximado | $r_k\approx(k/(np(x)V_d(1)))^{1/d}$ |
| Condición asintótica | $k_n\to\infty,\ k_n/n\to0$ |
| Brier binario | $n^{-1}\sum (p_i-y_i)^2$ |

Errores frecuentes: usar la distancia sin revisar unidades; pensar que k impar elimina todos los empates; ajustar escalas sobre datos de prueba; confundir vecinos con unidades independientes; usar k=n como si fuera un modelo local; considerar coseno una métrica en cualquier espacio; invertir una covarianza singular; reportar probabilidad de voto como certeza calibrada; asumir que PCA siempre elimina variables irrelevantes; comparar un modelo elegido en prueba con otro elegido en validación; interpretar rapidez de un árbol como garantía universal; confundir un alto rendimiento en datos sintéticos con evidencia empírica.

## 20. Cierre y autoevaluación

Explica sin consultar las fórmulas por qué cambiar de Hz a kHz puede alterar un KNN, por qué la covarianza modifica la geometría, por qué k grande no asegura precisión y por qué una etiqueta ruidosa no desaparece en 1-NN. Dibuja una frontera de Voronoi y deduce su ecuación. Compara una validación por ventanas con una por unidades. Si puedes explicar esas diferencias y reproducir las prácticas, avanza a la evaluación. La próxima clase inicia la Unidad 8, máquinas de vectores de soporte: en lugar de votar entre observaciones próximas, aprenderemos un hiperplano de margen máximo y formularemos su optimización convexa.

Fuentes y alcance: consulta [referencias](referencias.md) para las secciones originales y las ampliaciones didácticas.
