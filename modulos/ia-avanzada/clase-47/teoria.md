# Clase 47 — Machine Learning probabilístico avanzado

**Módulo IV · Unidad 23 · Nivel universitario · 12–14 horas sugeridas.**

## 0. Ruta de aprendizaje

En las clases anteriores aprendimos a construir predictores, redes neuronales y modelos generativos. Ahora vamos a estudiar cómo una distribución de probabilidad puede representar simultáneamente lo que conocemos, lo que medimos con ruido y lo que todavía desconocemos. Una predicción puntual no basta para diseñar un experimento físico: importa distinguir el error de medición de la incertidumbre sobre una ley, reconocer las dependencias entre observaciones y saber cuándo una aproximación probabilística deja de ser confiable. El material se apoya en Murphy, capítulos 4, 9, 10, 11, 17 y 18. Las aplicaciones, deducciones complementarias y simulaciones son elaboración didáctica. Recupera las clases 13–20 (probabilidad, inferencia y KL), 27 (kernels), 35 (evaluación) y 44 (ELBO). Estudia primero las secciones 1–7, ejecuta A y B, y luego C–F; dedica tiempo a resolver los ejercicios sin consultar soluciones. No se necesitan bibliotecas nuevas ni datos descargados.

## 1. De una predicción puntual a una distribución predictiva

En un modelo determinista la salida es una función $f_\theta(x)$. En uno probabilístico especificamos una distribución $p(y\mid x,\theta)$. La diferencia es sustantiva: dos sensores pueden predecir la misma temperatura y tener precisiones muy distintas. Si los parámetros también son inciertos, se obtiene mediante Bayes

$$p(\theta\mid D)=\frac{p(D\mid\theta)p(\theta)}{p(D)},\qquad p(y_*\mid x_*,D)=\int p(y_*\mid x_*,\theta)p(\theta\mid D)d\theta.$$

La evidencia $p(D)$ normaliza la distribución posterior y puede servir para comparar modelos si los priors están correctamente especificados. En general no se puede reemplazar la integral predictiva por $p(y_*\mid x_*,E[\theta\mid D])$: la esperanza no conmuta con una transformación no lineal. Los métodos de esta clase atacan dos dificultades distintas: representar la distribución conjunta de variables relacionadas y calcular marginales o predicciones cuando la integral no es sencilla. La incertidumbre posterior es condicional al modelo; si la dinámica real no pertenece a la familia especificada, el modelo puede predecir con gran seguridad y equivocarse.

**Ejemplo 1.** Un parámetro toma valores -1 y 1 con igual probabilidad. Su media es cero, pero la media de su cuadrado es uno. Si la respuesta física es proporcional al cuadrado del campo, sustituir la distribución del campo por su media produce una predicción energética errónea. Este ejemplo también muestra por qué el promedio de predicciones de redes no equivale a la predicción con los pesos medios.

## 2. Incertidumbre aleatoria y epistémica

Sea $m_\theta(x)=E[Y\mid x,\theta]$ y $v_\theta(x)=\operatorname{Var}(Y\mid x,\theta)$. Por esperanza total, la media predictiva es $m(x)=E_\theta[m_\theta(x)]$. Escribimos $Y-m=(Y-m_\theta)+(m_\theta-m)$. Al elevar al cuadrado y promediar, el término cruzado desaparece, puesto que $E[Y-m_\theta\mid\theta,x]=0$. Resulta

$$\operatorname{Var}(Y\mid x,D)=E_\theta[v_\theta(x)]+\operatorname{Var}_\theta[m_\theta(x)].$$

El primer sumando describe variabilidad condicional (aleatoria); el segundo representa incertidumbre sobre la media (epistémica). La distinción depende del modelo y de las variables observadas. Si conocemos una temperatura ambiental antes desconocida, parte de lo que parecía ruido puede explicarse mediante esa variable. La incertidumbre epistémica puede reducirse con datos informativos en regiones pertinentes, aunque no necesariamente mediante observaciones repetidas de la misma unidad. En clasificación, la entropía predictiva mide incertidumbre total y la diferencia entre ella y la entropía condicional promedio mide información mutua entre etiqueta y parámetros. La entropía no se descompone como una varianza, sino según esa identidad de información mutua.

**Ejemplo 2.** Tres modelos equiprobables predicen medias 1, 2 y 3, todos con varianza condicional .25. La media predictiva es 2 y la varianza de medias es 2/3. La varianza total es .9167, no .25. Si los modelos predicen probabilidades, hay que promediar las probabilidades, no necesariamente los logits. La incertidumbre entre miembros de un ensemble es una aproximación, no una posterior exacta por definición.

## 3. Redes bayesianas y factorización

Una red bayesiana es un grafo dirigido acíclico (DAG) cuyos nodos representan variables aleatorias. No es necesariamente una red neuronal ni implica por sí sola un análisis bayesiano de parámetros. Si $\mathrm{pa}(i)$ indica los padres del nodo $i$, la factorización es

$$p(x_1,\ldots,x_d)=\prod_{i=1}^d p(x_i\mid x_{\mathrm{pa}(i)}).$$

Se deduce aplicando la regla de la cadena en un orden topológico y utilizando la independencia de un nodo respecto de sus predecesores no parentales dados sus padres. Cada factor debe estar normalizado en su variable de salida. Sumando o integrando desde las hojas hacia las raíces se comprueba que la conjunta está normalizada. Para variables binarias, la representación completa necesita $2^d-1$ probabilidades libres; si cada nodo posee a lo sumo $k$ padres, las tablas condicionales requieren como máximo $d2^k$ parámetros. Esta economía depende de que las independencias sean apropiadas. En física una arista puede expresar una hipótesis sobre una interacción; identificar una arista estadística con una relación causal exige supuestos adicionales o intervenciones. No se deduce automáticamente del ajuste.

**Ejemplo 3.** Dos causas independientes A (falla de sensor) y B (pulso físico) producen una alarma C. La conjunta es $p(A)p(B)p(C\mid A,B)$. Con probabilidades previas .15 y .20, los cuatro pesos de A,B son .68,.17,.12,.03. Si las probabilidades de alarma en esas configuraciones son .02,.75,.85,.98, la probabilidad marginal de alarma es .2725. La posterior se calcula multiplicando cada peso por su probabilidad de alarma y dividiendo por .2725. Es el modelo del laboratorio A, no una estimación de fallas reales.

## 4. Independencia condicional, colisionadores y evidencia

Las estructuras de tres variables ilustran por qué condicionar no siempre elimina dependencias. En la cadena A→B→C, A y C son independientes dados B bajo la factorización. En la bifurcación A←B→C, condicionar B también bloquea el camino. En el colisionador A→C←B ocurre lo contrario: A y B pueden ser independientes marginalmente y dependientes al observar C o un descendiente de C. La d-separación generaliza estas reglas a caminos arbitrarios: un camino es activo dado un conjunto de observaciones si todos sus no colisionadores están sin condicionar y cada colisionador tiene un descendiente observado (incluyéndose a sí mismo). Si ningún camino está activo, hay independencia condicional implicada por el grafo. El recíproco no obliga a dependencia en toda parametrización: pueden existir cancelaciones especiales. Esta precisión es importante para inferir qué mediciones aportan información.

**Ejemplo 4.** Con la red anterior, $P(A=1\mid C=1)=.48220$. Cuando sabemos además que B ocurrió, $P(A=1\mid B=1,C=1)=.18738$. Conocer una explicación alternativa modifica la plausibilidad de A. Seleccionar solo mediciones que activaron la alarma también crea una asociación entre las causas. No debe interpretarse la asociación resultante como prueba de una interacción física entre ambas.

![Tablas de probabilidad antes y después de observar la alarma](figuras/01-red.png)

## 5. Inferencia exacta mediante eliminación de variables

Para obtener $p(x_q\mid e)$ debemos multiplicar los factores compatibles con la evidencia, marginalizar las variables no consultadas y normalizar. La enumeración directa requiere recorrer todas las configuraciones. La eliminación de variables reutiliza resultados parciales. Supongamos tres factores $f(a,b),g(b,c),h(c,d)$ y queremos marginalizar b,c. Primero calculamos $u(a,c)=\sum_b f(a,b)g(b,c)$; luego $v(a,d)=\sum_c u(a,c)h(c,d)$. Es equivalente a la suma doble, por distributividad, pero evita construir la tabla de cuatro variables. El orden de eliminación modifica los tamaños intermedios. En grafos dispersos con anchura de árbol limitada puede ser eficiente; un grafo con pocas aristas no necesariamente tiene pequeña anchura de árbol. En un árbol, sum-product intercambia mensajes de hojas a raíces y de vuelta, obteniendo marginales exactas. En grafos con ciclos, repetir las actualizaciones es una aproximación que puede no converger o converger a valores inexactos.

**Ejemplo 5.** Sean $p(A=1)=.3$, $P(B=1\mid A=0)=.1$, $P(B=1\mid A=1)=.8$. Entonces $P(B=1)=.7(.1)+.3(.8)=.31$. Al observar B=1, $P(A=1\mid B=1)=.24/.31=.77419$. El mensaje de B a A es el vector (.1,.8). Multiplicarlo por el prior de A y normalizar equivale a Bayes. Con evidencia de probabilidad cero no existe esa normalización: se debe revisar la especificación, no dividir por un epsilon arbitrario.

## 6. Modelos ocultos de Markov (HMM)

Cuando el estado físico no es observable directamente, podemos representar una dinámica latente discreta $Z_t$ y mediciones $Y_t$. Bajo Markov de primer orden y emisiones condicionalmente independientes,

$$p(z_{1:T},y_{1:T})=p(z_1)p(y_1\mid z_1)\prod_{t=2}^T p(z_t\mid z_{t-1})p(y_t\mid z_t).$$

Con matriz de transición $P_{ij}$ y likelihood de emisión $e_t(j)$, el filtro normalizado $f_t(j)=p(z_t=j\mid y_{1:t})$ se obtiene en dos pasos: predicción $\hat f_t(j)=\sum_i f_{t-1}(i)P_{ij}$ y actualización $f_t(j)=\hat f_t(j)e_t(j)/c_t$, donde $c_t=\sum_j\hat f_t(j)e_t(j)$. Para $t=1$ se usa el prior inicial como predicción. El producto de los normalizadores es la evidencia de la secuencia, y sumar sus logaritmos evita subdesbordamiento. El costo para transiciones densas es $O(TK^2)$ con K estados, en vez de $K^T$ trayectorias. Filtrar es causal. Suavizar significa estimar $p(z_t\mid y_{1:T})$ usando observaciones futuras y no es una opción para decisiones en tiempo real.

**Ejemplo 6.** Si $f_{t-1}=(.8,.2)$ y $P=((.9,.1),(.2,.8))$, la predicción del estado 1 es .24. Con likelihoods (.2,.7) para la observación nueva, el posterior de estado 1 es $.168/(.152+.168)=.525$. Una sola medición puede invertir la decisión más probable. Si las mediciones son ambiguas, la persistencia temporal de P estabiliza la inferencia.

## 7. Suavizado y propagación de mensajes temporales

Definimos el mensaje retrospectivo escalado $b_t(i)=\sum_jP_{ij}e_{t+1}(j)b_{t+1}(j)/c_{t+1}$, inicializando $b_T(i)=1$. La marginal suavizada se obtiene normalizando $s_t(i)\propto f_t(i)b_t(i)$. Para justificarlo, factoriza $p(z_t,y_{1:T})$ en el peso conjunto de la historia y la probabilidad de las observaciones futuras dado $z_t$. La recursión hacia atrás integra precisamente esa segunda cantidad. El escalado de b comparte los normalizadores del filtro y es independiente del índice de estado. No se debe confundir la secuencia de estados marginalmente más probables con la trayectoria conjunta de máxima probabilidad (Viterbi); son dos objetivos de decisión distintos. En un HMM con parámetros desconocidos, EM puede estimarlos a partir de conteos posteriores esperados, pero no lo implementaremos aquí. El laboratorio B usa las transiciones y emisiones verdaderas, para aislar la inferencia del aprendizaje.

**Ejemplo 7.** Se simulan 120 mediciones de un sensor con dos regímenes persistentes y emisiones gaussianas superpuestas. El filtro identifica correctamente 103 estados (85.83 %) y el suavizado 112 (93.33 %). Las observaciones futuras mejoran la reconstrucción retrospectiva en esta realización; no son evidencia de rendimiento predictivo causal. La log evidencia es -202.524. Con emisiones continuas los factores son densidades, no probabilidades de eventos puntuales.

![Filtrado y suavizado de regímenes ocultos](figuras/02-hmm.png)

## 8. Inferencia aproximada y objetivo variacional

Muchas posteriores no pueden normalizarse o marginalizarse de manera eficiente. Podemos introducir una familia tractable $q_\lambda(z)$ y minimizar $D_{KL}(q\Vert p(z\mid x))$. Como $\log p(z\mid x)=\log p(x,z)-\log p(x)$, obtenemos

$$\log p(x)=E_q[\log p(x,z)-\log q(z)]+D_{KL}(q\Vert p(z\mid x)).$$

El primer término es ELBO, una cota inferior de la log evidencia. Maximizar ELBO respecto de parámetros variacionales equivale a reducir KL inversa para un modelo fijo. En campo medio se postula $q(z)=\prod_i q_i(z_i)$. Manteniendo los demás factores fijos, la parte relevante de ELBO es $E_{q_i}[E_{q_{-i}}\log p(x,z)-\log q_i]$. Al reconocer el negativo de una KL, resulta $\log q_i^*(z_i)=E_{q_{-i}}[\log p(x,z)]+\mathrm{constante}$. Esta es la actualización CAVI. Cada actualización exacta no disminuye ELBO, pero una solución local no tiene por qué ser global. La familia de aproximación puede excluir correlaciones cruciales; un valor alto de ELBO no basta para garantizar una buena calibración marginal. En modelos no conjugados pueden utilizarse gradientes estocásticos y reparametrización, como estudiamos en VAE.

## 9. Campo medio gaussiano: deducción de la pérdida de varianza

Supongamos una posterior exacta $p=\mathcal N(m,S)$ y una aproximación $q=\mathcal N(\mu,V)$, con $V$ diagonal. Sea $\Lambda=S^{-1}$. Al calcular la esperanza del log cociente de gaussianas obtenemos

$$2D_{KL}(q\Vert p)=\operatorname{tr}(\Lambda V)+(\mu-m)^T\Lambda(\mu-m)-d+\log|S|-\log|V|.$$

Diferenciar respecto a $\mu$ da $2\Lambda(\mu-m)=0$ y, por positividad definida, $\mu=m$. Para cada varianza $v_i$ la derivada es $\Lambda_{ii}-1/v_i=0$ y la segunda derivada $1/v_i^2>0$. Por tanto $v_i=1/\Lambda_{ii}$, la varianza condicional de la gaussiana y no su varianza marginal. Para una posterior bivariada de varianzas uno y correlación $\rho$, $v_i=1-\rho^2$. El resultado depende de KL inversa y de esta familia concreta; no es una ley universal de toda inferencia variacional.

**Ejemplo 8.** Con $\rho=.92$, las varianzas aproximadas son .1536 frente a las marginales verdaderas de 1. La KL es .93670 nats. Aunque la media sea exacta, el intervalo de incertidumbre marginal es demasiado estrecho. Además, en la dirección diferencia de parámetros, la aproximación puede tener más varianza que la posterior exacta. No basta con mirar solo una diagonal: hay que analizar las correlaciones y la magnitud física derivada.

![Contornos de la posterior exacta y aproximación diagonal](figuras/03-variacional.png)

## 10. Monte Carlo e importancia

Sea $I=E_p[g(X)]$. Si podemos extraer muestras iid de p, el promedio muestral es insesgado y su varianza es $\operatorname{Var}_p(g)/N$ cuando el segundo momento existe. Si extraer de p es difícil pero podemos muestrear una propuesta q con soporte que cubre el objetivo, escribimos $I=E_q[g(X)p(X)/q(X)]$. Con objetivo no normalizado $\tilde p$ se utiliza el estimador autonormalizado

$$\hat I=\sum_i w_i g(x_i),\qquad w_i=\frac{\tilde p(x_i)/q(x_i)}{\sum_j\tilde p(x_j)/q(x_j)}.$$

Este estimador es generalmente sesgado para N finito, aunque consistente bajo condiciones de integrabilidad y soporte. En cómputo trabajamos con log pesos y logsumexp. El tamaño efectivo diagnóstico es $ESS=1/\sum_i w_i^2$. Si todos los pesos son iguales vale N; si uno domina vale casi uno. No proporciona por sí solo una garantía de precisión de una función g: una región importante que no se visitó no puede aparecer como peso grande. Una propuesta de colas demasiado ligeras puede causar enormes varianzas aunque tenga soporte correcto. Se debe analizar también estabilidad entre semillas y momentos del cociente.

**Ejemplo 9.** Para pesos normalizados (.7,.2,.1), ESS=1/.54=1.85185, no 3. En el laboratorio D, una mezcla de dos gaussianas centradas en ±2 con desviación .5 tiene segundo momento 4.25. Con 40 000 muestras, la propuesta N(0,.65²) obtiene ESS 186 y estima 3.862; con desviación 3 alcanza ESS 15062 y estima 4.246. La propuesta ancha cubre ambos modos con mayor frecuencia en este ejemplo.

![Diagnóstico de pesos de importancia y momento estimado](figuras/04-importancia.png)

## 11. MCMC, Laplace y otros métodos aproximados

En MCMC se construye una cadena con distribución estacionaria objetivo. Metropolis–Hastings propone $z'\sim q(z'\mid z)$ y acepta con probabilidad $\min(1,\tilde p(z')q(z\mid z')/[\tilde p(z)q(z'\mid z)])$. La normalización desconocida se cancela. Para cadenas ergódicas, los promedios convergen; las muestras sucesivas son dependientes. El ESS de autocorrelación es diferente del ESS de pesos de importancia. Hamiltonian Monte Carlo usa gradientes de la log densidad para proponer movimientos lejanos con ayuda de variables auxiliares de momento; requiere diagnóstico y adaptación cuidadosa. Recupera la Clase 19 antes de aplicarlo. La aproximación de Laplace expande el log posterior alrededor de su modo: si $H=-\nabla^2\log p(\theta\mid D)$ allí es positivo definido, se aproxima por $\mathcal N(\hat\theta,H^{-1})$. Es local; no captura múltiples modos alejados. En altas dimensiones invertir H de forma densa puede ser prohibitivo. VI optimiza una familia paramétrica, MCMC intenta explorar la distribución y Laplace representa la curvatura local. No existe una jerarquía universal de superioridad. En esta clase ejecutamos VI analítica e importancia; no repetimos el entrenamiento de MCMC de la Clase 19.

**Ejemplo 10.** Si una posterior unidimensional tiene modo 3 y curvatura negativa -25 en ese punto, Laplace estima varianza .04 y desviación .2. Una segunda moda de masa comparable situada lejos del modo seleccionado haría insuficiente esa aproximación, aunque la curvatura sea calculada exactamente.

## 12. Procesos gaussianos y distribuciones sobre funciones

Un proceso gaussiano (GP) se define de modo que cualquier colección finita de valores de una función sea conjuntamente gaussiana. Escribimos $f\sim GP(m,k)$ con media $m(x)$ y covarianza $k(x,x')$. Para entradas $X=(x_1,\dots,x_n)$, $f_X\sim\mathcal N(m_X,K_{XX})$. La matriz de Gram debe ser semidefinida positiva para todo conjunto finito. Eso no obliga a que cada covarianza sea no negativa; kernels lineales y periódicos pueden codificar anticorrelaciones dependiendo de su forma. Un GP no necesita una dimensión fija de características explícitas. Si $f(x)=w^T\phi(x)$ con $w\sim\mathcal N(0,\Sigma_w)$, entonces $k(x,x')=\phi(x)^T\Sigma_w\phi(x')$. Este ejemplo conecta una distribución de pesos con una distribución de funciones. Los kernels RBF tienen correlaciones que decaen con distancia y trayectorias muy suaves; Matérn permite otros grados de regularidad. Un kernel periódico puede ser apropiado para señales que se repiten, pero no para toda oscilación amortiguada. La elección expresa hipótesis físicas y debe verificarse.

**Ejemplo 11.** Con kernel RBF de amplitud 1 y longitud $\ell=2$ s, dos instantes separados 2 s tienen covarianza $e^{-1/2}=.60653$. Si $\ell=.5$ s, la misma separación produce $e^{-8}=.0003355$. Cambiar las unidades temporales exige cambiar también la longitud de correlación; no es un parámetro sin dimensiones.

## 13. Regresión GP: deducción del posterior

Supongamos observaciones $y=f_X+\epsilon$, con $\epsilon\sim\mathcal N(0,\sigma_n^2I)$ independiente del proceso. La conjunta de y y los valores latentes $f_*$ es normal con bloques de covarianza $C=K_{XX}+\sigma_n^2I$, $K_{X*}$ y $K_{**}$. Define $r=f_*-m_*-K_{*X}C^{-1}(y-m_X)$. Al calcular $\operatorname{Cov}(r,y)$ se obtiene cero. Al ser conjuntamente gaussianos, r e y son independientes. Su media es cero y su covarianza es el complemento de Schur. Así se obtiene

$$m_{*\mid y}=m_*+K_{*X}C^{-1}(y-m_X),$$

$$S_{*\mid y}=K_{**}-K_{*X}C^{-1}K_{X*}.$$

La covarianza posterior de una observación futura independiente es $S_{*\mid y}+\sigma_n^2I$. Es importante distinguir la banda para f latente de la banda de mediciones nuevas. Las bandas punto a punto de 95 % no son bandas simultáneas para toda una trayectoria. Las correlaciones de la posterior importan al simular funciones completas: extraer independientemente de cada normal marginal destruye la estructura temporal.

**Ejemplo 12.** Para una observación y=2, media previa cero, varianza previa 1, ruido .25 de varianza y covarianza con el nuevo punto .8, se tiene $m_*=.8(2)/1.25=1.28$ y varianza latente $1-.64/1.25=.488$. La varianza observacional es .738. La misma observación sería menos informativa si su error instrumental fuera mayor.

## 14. Evidencia, optimización y estabilidad numérica

La marginal de y es normal con media m y covarianza C, de modo que

$$\log p(y\mid X,\eta)=-\tfrac12(y-m)^TC^{-1}(y-m)-\tfrac12\log|C|-\tfrac n2\log(2\pi).$$

El primer término favorece el ajuste y el segundo normaliza el volumen de la distribución. Para hiperparámetros de covarianza, con media fija, las identidades $dC^{-1}=-C^{-1}(dC)C^{-1}$ y $d\log|C|=\operatorname{tr}(C^{-1}dC)$ dan el gradiente $\tfrac12\operatorname{tr}((aa^T-C^{-1})\partial C/\partial\eta)$, con $a=C^{-1}(y-m)$. No es necesario formar la inversa en la predicción: Cholesky $C=LL^T$ permite resolver sistemas y calcular $\log|C|=2\sum_i\log L_{ii}$. El costo denso es cúbico en n y la memoria cuadrática. Una pequeña diagonal adicional (jitter) puede estabilizar la factorización, pero no equivale conceptualmente a ruido físico. Seleccionar hiperparámetros mediante evidencia es Bayes empírico; las bandas posteriores condicionan en los valores seleccionados, ignorando su incertidumbre. Kernels dispersos o variables inductoras permiten aproximar problemas grandes; la precisión de estas aproximaciones debe verificarse por separado.

**Ejemplo 13.** En el laboratorio E se usan 24 mediciones de $e^{-.12t}\sin(2t)$ con ruido de desviación .12. La longitud elegida solo con datos de entrenamiento es 1.00734 s. El RMSE frente a la ley verdadera es .17110 dentro de 0–5 s y .73167 fuera, considerando tanto el lado izquierdo como el derecho. La incertidumbre latente crece lejos de las mediciones: desviación .05727 cerca de 2.5 s y .99981 a 8 s. No se ha validado la cobertura de bandas GP sobre múltiples oscilaciones.

![Media posterior y bandas puntuales de GP](figuras/05-gp.png)

![Verosimilitud marginal en función de la longitud](figuras/06-evidencia.png)

## 15. Redes neuronales bayesianas y ensembles

En una red bayesiana neuronal los pesos poseen prior y posterior. La distribución predictiva integra la salida de todas las redes según la posterior. Monte Carlo dropout mantiene máscaras estocásticas durante inferencia y promedia predicciones; los ensembles entrenan varios modelos con diferentes semillas o datos. Ambos son aproximaciones prácticas que no deben identificarse con una posterior exacta sin justificar el procedimiento. Una alternativa es Bayesian last layer: congelar una representación aprendida y efectuar inferencia gaussiana sobre la capa final lineal, cuando la likelihood es normal. Esta estrategia es tractable y permite cuantificar incertidumbre en las combinaciones de características, pero omite la incertidumbre de la representación. Para una salida normal heteroscedástica, una red puede predecir simultáneamente media $m$ y logvarianza $a$; la pérdida por observación es $\tfrac12[e^{-a}(y-m)^2+a+\log(2\pi)]$. El término a evita aumentar arbitrariamente la varianza sin penalización. Si la especificación del ruido es incorrecta, los intervalos también pueden serlo. En esta clase se discuten estas estrategias; no se entrena una BNN profunda.

## 16. Modelos jerárquicos y pseudorreplicación

Sea $y_{ij}=\theta+b_i+\epsilon_{ij}$ con $b_i\sim N(0,\tau^2)$ y $\epsilon_{ij}\sim N(0,\sigma^2)$ independientes entre unidades. Dentro de una unidad la covarianza de dos lecturas diferentes es $\tau^2$; cada lectura tiene varianza $\tau^2+\sigma^2$. Para G instrumentos con M lecturas, la media global tiene varianza condicional

$$v=\frac{\tau^2+\sigma^2/M}{G}.$$

Se obtiene al escribir la media como $\theta+G^{-1}\sum b_i+(GM)^{-1}\sum\epsilon_{ij}$. Tratar las lecturas como independientes daría $v_{naive}=(\tau^2+\sigma^2)/(GM)$, que puede ser demasiado pequeño. Aumentar M reduce ruido de lectura, pero no elimina la heterogeneidad entre unidades. Con prior $\theta\sim N(0,s_0^2)$ y varianzas conocidas, completar cuadrados da $s_D^2=(s_0^{-2}+v^{-1})^{-1}$ y $m_D=s_D^2\bar y/v$. Una lectura de un instrumento nuevo tiene varianza predictiva $s_D^2+\tau^2+\sigma^2$, mientras que predecir el mismo instrumento requiere condicionar también en su efecto individual.

**Ejemplo 14.** Para G=12, M=20, $\tau=1.2$, $\sigma=.4$, $s_0=3$, la desviación posterior correcta es .34507 y la ingenua .08162. El prior es conocido por construcción, como las dos varianzas; en investigación real se deben estimar o modelar. Si se duplican las lecturas sin añadir instrumentos, la reducción de incertidumbre global es pequeña cuando domina $\tau^2$.

![Intervalos posteriores de medias globales en experimentos simulados](figuras/07-intervalos.png)

## 17. Calibración, decisiones y evaluación científica

Un intervalo predictivo nominal del 95 % debe evaluarse según qué variable pretende cubrir y bajo qué distribución de experimentos. La cobertura empírica es el promedio de indicadores de pertenencia. Intervalos muy anchos pueden alcanzar alta cobertura pero no ser informativos; se debe informar anchura, cobertura y log densidad predictiva o puntuaciones propias. Para verificar un algoritmo bayesiano se pueden simular parámetros desde el prior, generar observaciones desde el modelo y comprobar el comportamiento posterior bajo esa distribución conjunta. Esto no certifica adecuación a la realidad. La calibración puede fallar por cambio de distribución, selección sesgada de unidades, ruido correlacionado, priors inadecuados o aproximación numérica. Las medidas repetidas deben mantenerse juntas en pruebas de generalización a nuevas unidades; si la tarea es anticipar el futuro, la partición también debe respetar tiempo.

**Ejemplo 15.** En F, 5000 réplicas prior-predictivas dieron cobertura de la media global 95.54 % para el modelo jerárquico y 35.58 % para el ingenuo. Para una nueva lectura, las coberturas fueron 95.06 % y 94.12 %, respectivamente. El ruido aleatorio dominante puede ocultar la mala estimación de incertidumbre sobre parámetros si evaluamos solo predicciones individuales. No podemos afirmar que estos porcentajes se reproduzcan para un prior incorrecto o un modelo de ruido distinto.

![Cobertura empírica de medias y nuevas lecturas](figuras/08-cobertura.png)

**Ejemplo 16.** Un experimento estima una magnitud física con posterior normal de media 1.5 y desviación .4. El riesgo de que exceda 2 es $1-\Phi(1.25)\approx .10565$. Si una decisión tiene costo alto por falsos negativos, no basta comparar la media con 2: se necesita una regla basada en probabilidades y costos, como en Clase 35. Una posterior mal calibrada afecta directamente ese cálculo.

## 18. Laboratorios y proyecto integrador

| Práctica | Objetivo | Tiempo sugerido |
|---|---|---:|
| A | Enumerar una red bayesiana y condicionar evidencia | 35 min |
| B | Inferir estados ocultos mediante forward-backward | 45 min |
| C | Demostrar el efecto de campo medio sobre covarianza | 35 min |
| D | Diagnosticar importance sampling por ESS y momentos | 40 min |
| E | Implementar regresión GP y evidencia por Cholesky | 75 min |
| F | Evaluar cobertura jerárquica en mediciones repetidas | 60 min |

Proyecto: diseña una simulación de sensores con tres niveles de variación (entre unidades, dentro de unidades y ruido). Define el objetivo de inferencia y predicción, selecciona un modelo jerárquico o GP apropiado y compara con una referencia sencilla. Reserva unidades completas, documenta los priors, reporta cobertura y anchura de intervalos y verifica sensibilidad al cambio de ruido. No utilices el conjunto reservado para seleccionar hiperparámetros. Entrega código reproducible, una explicación física, dos figuras y una discusión de limitaciones. Consulta la rúbrica de evaluación para los veinte puntos adicionales del proyecto. Los datos del cuaderno son exclusivamente sintéticos; sustituirlos por señales reales exige revisar unidades, muestreo y diseño experimental.

## 19. Formulario y errores frecuentes

| Concepto | Expresión o advertencia |
|---|---|
| Predictiva | Integrar likelihood respecto a posterior |
| Varianza total | Esperanza de varianza + varianza de esperanza |
| DAG | Producto de condicionales parentales |
| HMM | Predicción por transición, actualización por emisión |
| VI | Maximizar ELBO o minimizar KL inversa |
| ESS de importancia | $1/\sum_iw_i^2$ |
| GP | Media condicional y complemento de Schur |
| Cholesky | Resolver sistemas, no invertir explícitamente |
| Varianza jerárquica | $(\tau^2+\sigma^2/M)/G$ |

Errores a evitar: confundir red bayesiana con BNN; interpretar una correlación condicionada como causalidad; evaluar filtrado usando información futura; equiparar una buena media con una distribución correcta; confundir ESS de importancia con ESS de cadena; aplicar bandas puntuales como simultáneas; contar todas las ventanas de un sensor como experimentos independientes; juzgar incertidumbre usando solo RMSE; y creer que una distribución posterior estrecha prueba que el modelo representa correctamente la física. Antes de presentar una gráfica, indica exactamente qué variable, condicionamiento y fuente de variación representa.

## 20. Cierre del Módulo IV

Concluimos las seis unidades del módulo: atención, LLM, autoencoders, difusión, refuerzo y aprendizaje probabilístico avanzado. La siguiente etapa será Scientific Machine Learning: utilizaremos modelos de Boltzmann, funciones de partición, métodos Monte Carlo y sistemas de Ising para vincular aprendizaje e inferencia con física estadística. Antes de avanzar, resuelve los diez ejercicios, realiza la evaluación de veinte puntos y revisa los procedimientos que no puedas reproducir. El material disponible no significa que hayas aprobado las evaluaciones. Una idea que debe quedar clara es que la incertidumbre es una parte de la predicción científica, no un añadido gráfico: requiere definir una distribución, explicitar sus hipótesis y someterla a comprobación. En el próximo módulo las leyes de conservación, simetrías y restricciones físicas serán componentes explícitos de las arquitecturas y objetivos.
