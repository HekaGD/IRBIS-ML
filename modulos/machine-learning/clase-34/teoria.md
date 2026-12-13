# Clase 34 — PCA y reducción de dimensionalidad

**Módulo II · Unidad 10 · Aprendizaje no supervisado**

## 0. Ruta de aprendizaje

Tiempo sugerido: 12–14 horas, ajustable a tu ritmo. Recupera las clases 5–8 (bases, proyecciones, autovalores y SVD), 15 (covarianza), 19 (modelo gaussiano bayesiano), 25 (dimensionalidad) y 33 (variables latentes). En esta sesión deduciremos PCA por dos caminos, verificaremos ambos en Python y estudiaremos su utilidad y sus límites en física. La meta no consiste en memorizar una llamada a una biblioteca sino en saber justificar la geometría que el algoritmo impone a las mediciones.

Al terminar debes poder construir una matriz de datos centrada, calcular las componentes mediante SVD, interpretar autovalores y cargas, reconstruir una señal, elegir una dimensión de acuerdo con un objetivo, distinguir decorrelación de independencia y formular PCA probabilístico. Dedica primero tres horas a las demostraciones, luego tres a las prácticas, dos a los ejercicios, y el resto a la evaluación y al proyecto. Las figuras son resultados reproducibles del [laboratorio](laboratorio.ipynb), no observaciones reales. Lee las [referencias](referencias.md) para profundizar en cada demostración.

## 1. ¿Qué significa reducir la dimensión?

Una señal digital de 64 muestras puede considerarse un punto de $\mathbb R^{64}$. Si todos los registros fueran combinaciones de tres formas temporales conocidas, bastarían tres números para reconstruirlos. Los 64 valores son las coordenadas observadas; tres sería la dimensión intrínseca de ese modelo ideal. El ruido, la deriva y los cambios de fase pueden destruir esa estructura exacta. La reducción dimensional busca una descripción aproximada que sea más económica que los datos originales.

PCA (principal component analysis) construye un subespacio lineal que pasa por el centro de las observaciones, no una selección arbitraria de columnas. En general cada nueva coordenada es una combinación de todas las variables. Un modelo puede ahorrar almacenamiento, mejorar el acondicionamiento, facilitar visualizaciones o reducir ruido. Estos objetivos son distintos. Una representación que permite reconstruir bien los datos no necesariamente permite distinguir clases, ni recuperar una causa física. En particular, PCA no utiliza etiquetas durante el ajuste.

**Ejemplo resuelto 1.** Si $x=(a,b,a+b)$, los puntos satisfacen $x_3-x_1-x_2=0$. La dimensión es dos aunque el espacio ambiente sea tridimensional. Dos direcciones generadoras son $(1,0,1)$ y $(0,1,1)$. No son ortogonales, pero pueden ortonormalizarse. Si añadimos ruido independiente a las tres coordenadas, la matriz de covarianza suele tener rango tres, aunque una aproximación de rango dos siga siendo adecuada.

## 2. Matriz de datos, centrado y covarianza

Sean $x_i\in\mathbb R^d$ vectores columna y $X\in\mathbb R^{n\times d}$ la matriz con una observación por fila. Con $n>1$, definimos:

$$
\mu=\frac1n\sum_i x_i,\qquad A=X-\mathbf1\mu^T,\qquad S=\frac{A^TA}{n-1}.
$$

Usaremos $n-1$ para la covarianza muestral, como en `PCA.explained_variance_`. Los textos principales emplean con frecuencia $n$. La diferencia es un factor positivo común, por lo que los autovectores y las fracciones de varianza explicada coinciden, pero no los autovalores absolutos. Para el modelo probabilístico ML de la sección 13 sí utilizaremos $n$.

La matriz $S$ es simétrica y positiva semidefinida, porque $v^TSv=\|Av\|^2/(n-1)\ge 0$. Por el teorema espectral existe una base ortonormal de autovectores reales y autovalores no negativos. Además, el centrado impone $\mathbf1^TA=0$, de modo que el rango no supera $\min(n-1,d)$. Esto explica por qué 15 espectros de 1000 canales no proporcionan más de 14 direcciones empíricas con varianza no nula. No es una prueba de que la física tenga 14 grados de libertad.

**Ejemplo resuelto 2.** Con filas $(1,2),(2,4),(3,6)$, la media es $(2,4)$ y $A$ contiene las filas $(-1,-2),(0,0),(1,2)$. Por ello $S=\begin{pmatrix}1&2\\2&4\end{pmatrix}$. Sus autovalores son 5 y 0. Toda la dispersión está sobre la recta de pendiente 2. Si no centramos, la dirección de la media puede dominar la descomposición: SVD de los datos brutos no equivale en general a PCA.

## 3. Primera componente: máxima varianza

Buscamos una dirección unitaria $v$, y la coordenada escalar del dato centrado es $z_i=v^T(x_i-\mu)$. Su media es cero. La varianza muestral vale

$$
\frac{1}{n-1}\sum_i z_i^2=\frac{v^TA^TAv}{n-1}=v^TSv.
$$

Sin restricción podríamos aumentar arbitrariamente la norma de $v$ para hacer crecer la varianza. Imponemos $v^Tv=1$. La función lagrangiana es $\mathcal L(v,\lambda)=v^TSv-\lambda(v^Tv-1)$. Puesto que $S=S^T$, la derivada vale $2Sv-2\lambda v$. En un punto estacionario se cumple

$$Sv=\lambda v.$$

Multiplicando a la izquierda por $v^T$ obtenemos $v^TSv=\lambda$. Para identificar el máximo global, escribimos $v=\sum_j a_j u_j$ en la base ortonormal de autovectores $u_j$ de $S$. Entonces $\sum_j a_j^2=1$ y

$$v^TSv=\sum_j\lambda_j a_j^2\leq\lambda_1,$$

si ordenamos $\lambda_1\ge\lambda_2\ge\dots\ge\lambda_d$. El máximo se alcanza tomando $v=u_1$. Esta prueba usa la estructura de promedio ponderado, no únicamente la condición necesaria de estacionariedad. Si hay empate en el mayor autovalor, cualquier dirección unitaria de ese autoespacio maximiza la varianza.

**Ejemplo resuelto 3.** Para $S=\begin{pmatrix}4&2\\2&4\end{pmatrix}$, las direcciones $(1,1)/\sqrt2$ y $(1,-1)/\sqrt2$ tienen varianzas 6 y 2. Proyectar sobre el primer sensor conserva varianza 4, mientras que la primera componente conserva 6. La mejora se debe a que los sensores varían conjuntamente.

![Proyecciones ortogonales sobre la primera componente para 500 observaciones sintéticas](figuras/01-proyeccion.png)

En el laboratorio A los autovalores estimados son 5.39658 y 0.39506; la primera componente conserva el 93.18 % de la varianza. Las líneas que conectan mediciones con sus reconstrucciones son perpendiculares al subespacio. No se está prediciendo un sensor a partir de otro: ambos se proyectan conjuntamente.

## 4. Cociente de Rayleigh y componentes sucesivas

La expresión $v^TSv/v^Tv$ se llama cociente de Rayleigh. Es invariante ante el escalado de un vector no nulo. En dos dimensiones tomamos $v=(\cos\theta,\sin\theta)$ y, si $S_{11}=a$, $S_{22}=b$ y $S_{12}=c$, resulta

$$v^TSv=\tfrac12(a+b)+\tfrac12(a-b)\cos(2\theta)+c\sin(2\theta).$$

La dirección principal cumple $2\theta=\operatorname{atan2}(2c,a-b)$ módulo $2\pi$, salvo el caso isotrópico. Usar una función de dos argumentos evita confundir cuadrantes. Las componentes restantes maximizan la varianza con la condición adicional de ser ortogonales a las anteriores. Expandiendo en la misma base espectral, los coeficientes asociados a las direcciones excluidas son cero; se obtiene sucesivamente el mayor autovalor restante.

![Varianza proyectada en función de la orientación](figuras/02-rayleigh.png)

**Ejemplo resuelto 4.** Con $S=\operatorname{diag}(9,4,1)$, la primera componente es $e_1$, la segunda es $e_2$ y la tercera es $e_3$. El cociente de Rayleigh de $(1,1,0)$ vale $(9+4)/2=6.5$. La restricción de ortogonalidad a $e_1$ obliga a que la segunda dirección tenga primera coordenada cero. La máxima varianza restante es 4, no 9 otra vez.

## 5. Subespacio de dimensión k

Formemos $V_k=[u_1,\ldots,u_k]\in\mathbb R^{d\times k}$, con $V_k^TV_k=I_k$. El codificador produce $Z=AV_k$; cada fila contiene las coordenadas reducidas. Su covarianza es

$$S_Z=V_k^TSV_k=\operatorname{diag}(\lambda_1,\ldots,\lambda_k).$$

La varianza total retenida es la traza $\operatorname{tr}(V_k^TSV_k)$. Para cualquier matriz ortonormal $B$ de $k$ columnas, escribimos $B=UQ$, con $Q^TQ=I_k$. Entonces esa traza vale $\sum_j\lambda_j h_j$, donde $h_j=\sum_{\ell=1}^k Q_{j\ell}^2$. Se cumple $0\le h_j\le1$ y $\sum_j h_j=k$. El máximo se obtiene asignando peso uno a los $k$ mayores autovalores y cero a los restantes. Si una dirección menor recibe peso mientras una mayor aún puede recibirlo, trasladar peso aumenta o mantiene el objetivo. Esta es la versión multidimensional de la prueba anterior.

**Ejemplo resuelto 5.** Para un espectro $(8,3,1,0)$, con dos componentes la varianza retenida es 11, y la total es 12. Con una componente se conserva $8/12$, y con tres se obtiene reconstrucción exacta de los datos centrados de entrenamiento si el cuarto autovalor es realmente cero. No se garantiza reconstrucción exacta de observaciones nuevas.

## 6. Segunda deducción: mínimo error de reconstrucción

La reconstrucción de una observación mediante $k$ componentes es $\hat x=\mu+Bz$ con $B^TB=I$. Minimizar $\|x-\mu-Bz\|^2$ respecto de $z$ produce $-2B^T(x-\mu)+2z=0$, así que $z=B^T(x-\mu)$. La reconstrucción es $\mu+P(x-\mu)$, donde $P=BB^T$ es simétrico e idempotente. El residuo es ortogonal a las columnas de $B$.

Si sumamos los errores de todos los datos,

$$
\frac{\|A-AP\|_F^2}{n-1}=\operatorname{tr}(S)-\operatorname{tr}(B^TSB).
$$

En efecto, para cada fila la norma cuadrática se descompone en la suma de norma de la proyección y norma del residuo. La traza de $S$ es constante, así que minimizar el error equivale a maximizar la varianza retenida. En el óptimo se obtiene

$$\frac{\|A-AV_kV_k^T\|_F^2}{n-1}=\sum_{j>k}\lambda_j.$$

Para el MSE por entrada, en cambio, hay que dividir el error total por $nd$. No confundir la suma de cuadrados, la media por observación, la media por coordenada y la suma de autovalores descartados. Cada cantidad tiene un denominador distinto.

**Ejemplo resuelto 6.** Sea $\mu=(2,3)$, $v=(1,1)/\sqrt2$ y $x=(5,4)$. El vector centrado es $(3,1)$, la coordenada es $2\sqrt2$ y la reconstrucción es $(4,5)$. El residuo $(1,-1)$ es ortogonal a $v$ y su norma cuadrática es 2. La reconstrucción se realiza en el espacio original añadiendo la media; no debe confundirse el código escalar con las unidades de la medición reconstruida.

## 7. SVD y aproximación de rango bajo

Recuperamos la descomposición de valores singulares de la Clase 8: $A=L\mathop{\rm diag}(s_j)V^T$. Entonces

$$S=V\operatorname{diag}(s_j^2/(n-1))V^T.$$

Los vectores singulares derechos son las direcciones de PCA; los izquierdos describen las coordenadas de las observaciones normalizadas por sus valores singulares. El código es $Z=L_k\operatorname{diag}(s_1,\ldots,s_k)$. La reconstrucción centrada es la SVD truncada. Por el teorema de Eckart–Young, esa aproximación minimiza el error de Frobenius entre todas las matrices de rango no superior a $k$. Si existe degeneración en el punto de corte, el subespacio óptimo no es único.

En lugar de formar explícitamente $A^TA$, conviene utilizar SVD de $A$, porque el cociente entre valores extremos no nulos se eleva al cuadrado en $A^TA$. Si $d$ es muy grande y $n$ pequeño, puede considerarse el problema dual $AA^T$: para autovector unitario $l_j$ con autovalor $s_j^2>0$, se recupera $v_j=A^Tl_j/s_j$. No se divide por valores singulares cero. En problemas grandes existen aproximaciones aleatorizadas y algoritmos incrementales, que requieren controlar su precisión y memoria.

**Ejemplo resuelto 7.** Si $n=11$ y los valores singulares no nulos son 10, 5 y 1, los autovalores son 10, 2.5 y 0.1. Truncando a dos componentes se pierde un cuadrado singular de 1, es decir, error de Frobenius cuadrático 1 y error normalizado por $n-1$ de 0.1. Si empleamos la covarianza ML, esos autovalores se dividen por 11 en vez de 10 antes de ordenar.

## 8. Varianza explicada, cargas e interpretación

La fracción explicada por la componente $j$ es $\lambda_j/\sum_i\lambda_i$. El acumulado para $k$ componentes es $R_k=\sum_{j\le k}\lambda_j/\sum_i\lambda_i$, siempre que la varianza total sea positiva. Una nube de puntos idénticos tiene varianza total cero; no tiene una fracción de varianza explicada bien definida. El gráfico de autovalores (scree plot) permite observar saltos o un fondo de ruido, pero el codo es heurístico. Un umbral de 95 % no es una ley física ni significa 95 % de exactitud.

Las cargas pueden referirse a los coeficientes $v_{ij}$, o a $\sqrt{\lambda_j}v_{ij}$ según la convención. Para una variable de desviación típica $s_i>0$ y una componente con varianza positiva, su correlación es $\sqrt{\lambda_j}v_{ij}/s_i$, pues $\operatorname{Cov}(x,z_j)=Su_j=\lambda_j u_j$. Indica la convención al publicar un gráfico de cargas. Un coeficiente grande no es causalidad; las unidades, el ruido y las redundancias cambian la magnitud de esos coeficientes.

![Espectro de autovalores y varianza acumulada del experimento de señales](figuras/03-espectro.png)

**Ejemplo resuelto 8.** Con autovalores 7, 2, 0.8 y 0.2, el acumulado vale 70 %, 90 %, 98 % y 100 %. Un criterio de 95 % selecciona tres componentes. Si el cuarto autovalor corresponde a una pequeña señal imprescindible para distinguir estados, ese criterio descarta información relevante. Si en cambio se trata de ruido blanco, descartarlo puede ser beneficioso.

## 9. Señales físicas y reducción de ruido

Un modelo sencillo de señal es $x=\mu+Ba+\epsilon$, donde las columnas ortonormales de $B$ describen modos temporales, $a$ son amplitudes aleatorias y $\epsilon$ ruido independiente de covarianza $\sigma^2 I$. La covarianza es $B\operatorname{Cov}(a)B^T+\sigma^2I$. Si todas las amplitudes tienen varianza positiva, los modos dominantes ocupan el subespacio de $B$, y en la dirección ortogonal solo queda ruido. Si conocemos ese subespacio y la media, el ruido proyectado tiene energía esperada $k\sigma^2$ frente a $d\sigma^2$ sin filtrar. La ventaja desaparece si la señal también tiene componentes fuera del subespacio o el ruido es direccional y fuerte.

![Error de reconstrucción y señal temporal reservada](figuras/04-reconstruccion.png)

El laboratorio B utiliza 800 registros de 64 muestras con tres modos sinusoidales ortogonales y ruido de desviación 0.35. Se ajusta PCA solo a 600 registros; los 200 restantes se reservan. Tres componentes conservan 87.19 % de la varianza de entrenamiento. Para conservar 95 % hacen falta 33 componentes, pero el MSE frente a la señal limpia baja de 0.12448 en la medición a 0.00639 con tres componentes. La señal limpia solo se conoce por tratarse de una simulación. En un experimento real habría que usar réplicas de alta calidad, estándares de calibración o un modelo de ruido validado.

**Ejemplo resuelto 9.** Para ruido blanco de varianza 0.04 y 20 coordenadas, conservar dos direcciones de señal ideal reduce el error esperado por registro de $20(0.04)=0.8$ a $2(0.04)=0.08$. Por coordenada equivale a 0.004. Si la tercera dirección contenía señal con varianza 0.2, descartarla añadiría ese sesgo de reconstrucción a la pérdida esperada. No puede concluirse que dos sea el número óptimo sin conocer el objetivo.

## 10. PCA de covarianza y de correlación

PCA no es invariante al cambio independiente de unidades. Si $x'=Dx$ para matriz diagonal $D$, la covarianza cambia a $DSD^T$. Expresar voltios como milivoltios multiplica la varianza de ese canal por un millón. Si mezclamos frecuencia en Hz y energía en unidades físicas distintas, minimizar directamente la suma de cuadrados implica una métrica implícita. Estandarizar consiste en centrar y dividir cada característica por su desviación de entrenamiento. PCA sobre esos datos equivale, con convenciones coherentes, a PCA sobre la matriz de correlación. Las variables constantes se deben tratar sin dividir por cero.

La elección depende del experimento: para canales de una misma señal en idénticas unidades, conservar su energía física puede justificar no escalar. Para combinar instrumentos con escalas arbitrarias, estandarizar puede tener sentido. Pero un canal extremadamente ruidoso con poca señal no debería recibir el mismo peso que uno preciso solo porque ambos han sido estandarizados. Un modelo de covarianza de ruido proporciona una métrica alternativa: aplicar PCA a $R^{-1/2}(x-\mu)$ cuando $R$ es definida positiva mide cambios relativos a la incertidumbre instrumental.

**Ejemplo resuelto 10.** Para dos variables independientes con varianzas 4 y 1, la primera componente sin escalar es $e_1$. Si multiplicamos la segunda por 100, su varianza pasa a 10000, y la primera componente se convierte en $e_2$. Estandarizar produce identidad; ambas direcciones tienen la misma varianza. Por tanto ni la elección original ni la estandarizada identifican automáticamente una dirección física privilegiada.

## 11. Blanqueamiento y dependencia no lineal

Si $Z=AV_k$ y los autovalores retenidos son positivos, definimos $Z_w=Z\Lambda_k^{-1/2}$. Entonces

$$\operatorname{Cov}(Z_w)=\Lambda_k^{-1/2}\Lambda_k\Lambda_k^{-1/2}=I_k.$$

PCA normal decorrelaciona, mientras el blanqueamiento también iguala las varianzas a uno. El resultado no implica independencia estadística salvo bajo condiciones adicionales, por ejemplo una distribución conjunta gaussiana. Para valores propios muy pequeños, dividir por su raíz amplifica perturbaciones. Podemos truncar o utilizar $1/\sqrt{\lambda+\eta}$, cuyo resultado es un blanqueamiento regularizado, no exacto. La normalización también modifica las distancias que se emplearán en KNN, GMM o K-means.

![Escala original, estandarización y blanqueamiento de dos sensores](figuras/05-blanqueo.png)

**Ejemplo resuelto 11.** Si una componente tiene varianza 9, se divide entre 3; otra con varianza 0.01 se divide entre 0.1. Esta última amplifica diez veces las perturbaciones de su coordenada. Por otra parte, si $U$ es uniforme en $[-1,1]$ y $V=U^2-1/3$, entonces $E(UV)=E(U^3)-(1/3)E(U)=0$ pero $V$ depende determinísticamente de $U$. Tras escalarlas a varianza unitaria no se vuelven independientes. La covarianza solo captura dependencia lineal.

## 12. Varianza no equivale a información predictiva

PCA optimiza una función sin etiquetas. Una componente puede representar vibraciones ambientales de gran amplitud y no guardar ninguna relación con el estado del sistema. Otra de amplitud pequeña puede ser el único indicador de un cambio de fase o de una condición de riego. Una característica predictiva puede encontrarse precisamente en el subespacio descartado. El laboratorio D genera una variable de ruido de desviación 10 y una señal discriminante pequeña. Ajusta PCA y regresión logística únicamente en entrenamiento.

![Señal discriminante de baja varianza y comparación de clasificadores](figuras/06-senal.png)

La primera componente retiene 99.97498 % de la varianza, pero el clasificador que solo recibe esa componente obtiene exactitud balanceada 0.5; usando las dos variables se alcanza 1 en esta prueba sintética. La comparación no dice que PCA sea inútil, sino que debemos seleccionar dimensiones utilizando el objetivo real. Para clasificación, el número de componentes y el escalado se eligen dentro de validación cruzada; para compresión, se controla error y costo; para inferencia de parámetros físicos se verifica sensibilidad e identificabilidad.

**Ejemplo resuelto 12.** Si $X_1\sim N(0,100)$ es independiente de $Y\in\{-1,1\}$ y $X_2=0.1Y$ con clases equiprobables, $S$ poblacional es diagonal con entradas 100 y 0.01. La primera componente conserva $100/100.01\approx99.99\%$. Dado $X_1$, el posterior de $Y$ permanece igual al prior. La segunda componente permite recuperar $Y$ exactamente. Esta construcción demuestra analíticamente que varianza explicada no es información mutua con una etiqueta.

## 13. PCA probabilístico (PPCA)

El modelo de Bishop formula un código latente $z\sim\mathcal N(0,I_k)$ y un modelo condicional $x|z\sim\mathcal N(\mu+Wz,\sigma^2I_d)$. Si $\epsilon$ es independiente de $z$, entonces $x=\mu+Wz+\epsilon$ es gaussiano con

$$p(x)=\mathcal N(x\mid\mu,C),\qquad C=WW^T+\sigma^2 I.$$

Completando cuadrados en la posterior, definimos $M=W^TW+\sigma^2I$. Los términos cuadráticos en $z$ son $-z^TMz/(2\sigma^2)$ y los lineales $z^TW^T(x-\mu)/\sigma^2$. Así, para $\sigma^2>0$,

$$p(z\mid x)=\mathcal N(z\mid M^{-1}W^T(x-\mu),\sigma^2M^{-1}).$$

La media posterior no coincide en general con una coordenada PCA ortogonal; incluye la escala de $W$ y la contracción por ruido. Para calcularla se resuelve el sistema lineal, sin invertir explícitamente $M$. En el límite apropiado de ruido pequeño, el subespacio de la reconstrucción coincide con el de PCA.

**Ejemplo resuelto 13.** Si $W=(2,1)^T$, $\sigma^2=1$ y $x-\mu=(3,1)^T$, resulta $M=6$. La posterior del escalar latente tiene media $7/6$ y varianza $1/6$. La matriz marginal $C$ vale $\begin{pmatrix}5&2\\2&2\end{pmatrix}$. El ruido isotrópico garantiza que sea invertible y permite evaluar densidades incluso fuera de la recta latente.

## 14. Estimación de PPCA e interpretación

Utilizamos $S_n=A^TA/n$ en la verosimilitud. La log-verosimilitud marginal es, salvo constantes,

$$\ell=-\frac n2[\ln|C|+\operatorname{tr}(C^{-1}S_n)].$$

La media ML es la media muestral. Denotando por $\tilde\lambda_j$ los autovalores de $S_n$, Bishop §12.2.1 presenta la solución ML interior para $k<d$:

$$\hat\sigma^2=\frac1{d-k}\sum_{j>k}\tilde\lambda_j,\qquad \hat W=V_k(\tilde\Lambda_k-\hat\sigma^2I)^{1/2}R,$$

con $R$ ortogonal arbitraria. Para entender las magnitudes, alineamos $C$ con la base de $S_n$. Cada autovalor modelado $c_j$ contribuye $\ln c_j+\tilde\lambda_j/c_j$; su mínimo libre se encuentra en $c_j=\tilde\lambda_j$. Los descartados comparten $c_j=\sigma^2$, y derivar respecto de $\sigma^2$ proporciona el promedio. La justificación general de que el subespacio óptimo es el principal se remite a Bishop; no se demuestra aquí todo el teorema de ML. Si el promedio residual es cero se llega a una frontera singular; no se debe evaluar densidades gaussianas ordinarias con esa covarianza.

**Ejemplo resuelto 14.** Si los autovalores ML son $(5,1,0.5)$ y $k=1$, el ruido estimado es 0.75 y la carga tiene longitud $\sqrt{4.25}$. La covarianza ajustada tiene autovalores 5, 0.75 y 0.75. El modelo conserva el modo principal, pero aproxima las dos varianzas restantes por una común. Si el ruido real es anisótropo, considerar análisis factorial o un modelo instrumental explícito.

## 15. Anomalías: residuo y puntuación dentro del subespacio

Un detector PCA puede utilizar $Q(x)=\|(I-V_kV_k^T)(x-\mu)\|^2$ para medir cuánto se aleja una observación del subespacio. Otra puntuación es $T^2=\sum_{j\le k} z_j^2/\lambda_j$, que mide desplazamientos inusuales dentro de él. El modelo probabilístico permite además evaluar el log-determinante y la forma cuadrática marginal $ (x-\mu)^TC^{-1}(x-\mu)$. Un residuo pequeño no garantiza densidad alta, como ya observamos con las responsabilidades de GMM en la Clase 33.

![Error residual y distancia probabilística para tres observaciones](figuras/07-ppca.png)

En el laboratorio E, un punto situado a diez unidades sobre la primera dirección tiene residuo prácticamente cero, pero distancia de Mahalanobis cuadrática 19.54 según PPCA. Otro punto situado a dos unidades fuera del subespacio tiene residuo 4 y distancia 45.42. El umbral de alarma debe calibrarse en observaciones representativas reservadas, considerando el costo de falsos positivos y los cambios de distribución. No se deben eliminar automáticamente eventos atípicos: pueden ser precisamente los fenómenos buscados.

**Ejemplo resuelto 15.** Para $S=\operatorname{diag}(4,0.1)$ y $k=1$, una medición centrada $(8,0)$ tiene $Q=0$, $T^2=16$. Otra $(0,1)$ tiene $Q=1$, $T^2=0$. Un detector solo residual no detecta el primer evento aunque se encuentre a cuatro desviaciones típicas de la media sobre PC1. Una combinación de puntuaciones permite distinguir mecanismos diferentes de rareza.

## 16. Estabilidad, degeneración y modos físicos

Los autovectores admiten cambio de signo: $v$ y $-v$ representan el mismo eje y producen reconstrucciones idénticas si el código cambia de signo. Si dos autovalores iguales están dentro del subespacio retenido, podemos rotar su base. Incluso con autovalores casi iguales, pequeñas perturbaciones pueden cambiar considerablemente las direcciones individuales. Se comparan proyectores $VV^T$ o ángulos principales entre subespacios, obtenidos mediante los valores singulares de $V^TB$; no necesariamente se compara columna por columna. La separación espectral ayuda a la estabilidad. Una brecha pequeña exige cautela.

En un sistema de osciladores, los modos normales se calculan mediante matrices de rigidez y masa, a menudo resolviendo $Kv=\omega^2Mv$. PCA diagonaliza la covarianza observada, no la matriz dinámica. Si los modos son excitados de manera independiente y el ruido es adecuado, los subespacios pueden coincidir; si las amplitudes están correlacionadas, el modo más variable puede mezclar varios modos físicos. En coordenadas con métrica de masa, una transformación por $M^{1/2}$ puede ser necesaria para interpretar energías. No se identifica una frecuencia propia únicamente a partir de un autovalor de covarianza.

**Ejemplo resuelto 16.** Si $S=\operatorname{diag}(2,2,0.1)$, la primera dirección no es única: cualquier vector unitario en el plano de las dos primeras coordenadas sirve. Para dos componentes el proyector es $\operatorname{diag}(1,1,0)$, único porque existe brecha respecto a la tercera. Un ajuste repetido puede intercambiar los dos primeros ejes sin que cambie la reconstrucción. Esto explica por qué la estabilidad debe medirse al nivel del objeto identificable.

## 17. Evaluación por unidades experimentales y flujo de trabajo

En registros de plantas, cada ventana de una planta puede compartir una huella instrumental y biológica. Ajustar PCA con todas las ventanas antes de dividir permite que la base incorpore las unidades reservadas, incluso si el algoritmo no consulta etiquetas. Es fuga de información en una evaluación inductiva. Divide primero por planta, sesión o instrumento, según el objetivo; ajusta imputación, centrado, escalado y PCA dentro de los datos de entrenamiento. Si se selecciona $k$ con un criterio predictivo, utiliza validación interna, y reserva una evaluación final que no intervenga en esa decisión.

![Reconstrucción dentro y fuera de unidades experimentales](figuras/08-grupos.png)

El laboratorio F simula 40 unidades y 20 ventanas por unidad, con huellas aleatorias fuertes. PCA con 12 componentes obtuvo MSE por característica de prueba 1.5581 por ventanas frente a 4.2304 por unidades reservadas. La diferencia mide reconstrucción, no exactitud de tratamiento. El diseño depende de si el objetivo es reconstruir nuevos registros de plantas conocidas o generalizar a nuevas plantas. Una visualización de todas las unidades con PCA puede ser válida en un análisis exploratorio transductivo, siempre que no se presente como validación independiente de un modelo predictivo.

## 18. Laboratorios y proyecto integrador

Ejecuta las seis prácticas en orden. A: compara SVD, autodescomposición y sklearn mediante el proyector. B: examina el espectro de señales de 64 muestras, elige dimensión para compresión y para denoising por separado. C: analiza cómo cambian los ejes al cambiar las unidades y comprueba el blanqueamiento. D: explica el contraejemplo de señal débil. E: calcula la media posterior y una puntuación de anomalía en PPCA. F: compara estrategias de partición para reconstrucción. Repite al menos dos experimentos cambiando una semilla y una magnitud del ruido; no confundas una realización con una ley general.

Proyecto adicional: simula o utiliza registros de un oscilador amortiguado. Construye una matriz con un registro por fila y muestras temporales alineadas en columnas; documenta unidades, muestreo y normalización. Separa realizaciones independientes antes de ajustar la representación. Compara tres dimensiones latentes y dos estrategias de escalado, incluye error por registro, espectro, dos formas de onda reconstruidas y un análisis de estabilidad entre submuestras. Si existen etiquetas, añade una evaluación predictiva independiente y comprueba si la compresión pierde información. Para datos sintéticos compara también con señal limpia; para datos reales declara que no conoces esa verdad y justifica el criterio alternativo. Entrega código reproducible, tablas, figuras y una discusión de incertidumbre. Rúbrica en [evaluación](evaluacion.md).

## 19. Formulario y errores frecuentes

| Cantidad | Fórmula |
|---|---|
| Covarianza muestral | $A^TA/(n-1)$ |
| Primera dirección | $Sv_1=\lambda_1v_1$ |
| Código | $Z=AV_k$ |
| Reconstrucción | $\hat X=ZV_k^T+\mathbf1\mu^T$ |
| Error normalizado de entrenamiento | $\sum_{j>k}\lambda_j$ |
| Autovalor mediante SVD | $s_j^2/(n-1)$ |
| Fracción acumulada | $\sum_{j\le k}\lambda_j/\operatorname{tr}(S)$ |
| Blanqueamiento | $Z\Lambda_k^{-1/2}$ |
| Covarianza PPCA | $WW^T+\sigma^2I$ |

Errores frecuentes: olvidar el centrado; confundir filas con características; comparar cargas sin fijar unidades; elegir siempre 95 % sin revisar el propósito; equiparar decorrelación con independencia; dividir por un autovalor cero; ajustar PCA antes de separar datos; interpretar el signo como orientación física absoluta; reportar varianza explicada como exactitud; confundir error sobre datos ruidosos con error respecto a señal limpia; atribuir a una componente una causa o frecuencia sin contrastarla con un modelo físico. Comprueba además que $V_k^TV_k\approx I$ y que los residuos de entrenamiento sean ortogonales a las direcciones retenidas.

## 20. Cierre y autoevaluación

Resuelve los diez [ejercicios](ejercicios.ipynb) antes de abrir las [soluciones](soluciones.ipynb). Luego realiza la evaluación sobre 20 puntos. PCA completa esta unidad de aprendizaje no supervisado: hemos pasado de particiones geométricas a densidades, mezclas y representaciones lineales. En la próxima unidad estudiaremos evaluación y selección de modelos de manera sistemática. Métodos no lineales como Kernel PCA, t-SNE, UMAP y autoencoders tienen otros objetivos y propiedades; aquí solo se enuncian como continuaciones, no se presentan como sustitutos equivalentes de PCA ni se implementan.

Pregunta de cierre: si una representación conserva casi toda la varianza y produce reconstrucciones visualmente excelentes, ¿qué evidencia adicional necesitarías para asegurar que conserva información sobre el estado físico? La respuesta debe incluir un criterio relacionado con el fenómeno, unidades independientes y evaluación fuera de muestra. La geometría sola no basta.
