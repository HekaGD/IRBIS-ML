# Clase 48 · Física estadística y Machine Learning

**Módulo V — Scientific Machine Learning · Unidad 24 · 12–14 horas sugeridas.**

## 0. Ruta de aprendizaje

Iniciamos el estudio del aprendizaje automático como instrumento de investigación física. Una configuración microscópica puede contener millones de grados de libertad; una descripción macroscópica utiliza pocas magnitudes como energía, temperatura y magnetización. El objetivo no es sustituir las leyes físicas por una red neuronal, sino aprovechar la estructura probabilística del problema para construir modelos que puedan contrastarse con resultados analíticos, simulaciones y experimentos. Recuperaremos probabilidad, inferencia, optimización, información y validación de las clases anteriores. El tema central es el ensamble canónico y el modelo de Ising ferromagnético. Trabajaremos con redes pequeñas enumerables y luego con redes mayores, cuyo espacio de estados exige muestreo.

Al terminar podrás derivar la distribución de Gibbs, calcular observables mediante la función de partición, implementar Metropolis, diagnosticar autocorrelación, aprender parámetros de una energía y distinguir clasificación de regímenes de identificación rigurosa de una transición de fase. Las lecturas de Rauf y Murphy fundamentan los conceptos; las deducciones ampliadas y simulaciones de esta clase son desarrollos didácticos propios. Usa el [laboratorio](laboratorio.ipynb) después de la teoría, resuelve los [ejercicios](ejercicios.ipynb) sin mirar las [soluciones](soluciones.ipynb), y realiza la [evaluación](evaluacion.md).

## 1. Microestados, macroestados y ensambles

Sea $x$ una configuración microscópica, $E(x)$ su energía y $A(x)$ cualquier observable. Un ensamble es una distribución de probabilidad sobre configuraciones compatibles con determinadas restricciones. En el ensamble microcanónico la energía está fijada (o pertenece a una ventana estrecha), en el canónico el sistema intercambia energía con un baño de temperatura fijada, y en el gran canónico puede intercambiar también partículas. Aquí fijaremos el tamaño y los parámetros externos. El promedio de ensamble es $\langle A\rangle=\sum_x p(x)A(x)$. No se debe confundir con una medición individual ni con el promedio temporal de una trayectoria cualquiera: la equivalencia práctica exige que el muestreo represente la distribución relevante.

La multiplicidad de un nivel es la cantidad de microestados que comparten la energía. Si $g(E)$ es esa cantidad, la distribución de energías tiene un factor de degeneración. Una red neuronal que toma configuraciones como entradas no observa automáticamente la multiplicidad; aprende de las configuraciones que recibe. Si el simulador no visita una región importante, los datos serán insuficientes aunque el conjunto de entrenamiento sea grande.

**Ejemplo 1.** Dos espines independientes en campo $h>0$ tienen energías $-2h,0,0,2h$. Hay cuatro microestados pero solo tres niveles. A temperatura infinita cada microestado tiene probabilidad $1/4$ y el nivel intermedio probabilidad $1/2$. Asignar la misma probabilidad a los tres niveles sería incorrecto.

## 2. Deducción canónica desde un reservorio

Considera un sistema pequeño S y un baño B, aislados conjuntamente con energía total $E_{tot}$. Su interacción es suficientemente débil para escribir $E_B=E_{tot}-E(x)$. La probabilidad de un microestado de S es proporcional al número de estados accesibles del baño. Por la definición $S_B=k_B\log\Omega_B$, se obtiene

$$p(x)\propto \exp\{S_B(E_{tot}-E(x))/k_B\}.$$

Expandimos la entropía del baño cerca de $E_{tot}$: $S_B(E_{tot}-E)=S_B(E_{tot})-E\partial S_B/\partial E_B+O(E^2)$. Usando $\partial S_B/\partial E_B=1/T$, la primera contribución que depende del microestado es $-E/(k_BT)$. La constante independiente de $x$ se cancela al normalizar. De ahí resulta

$$p_\beta(x)=\frac{e^{-\beta E(x)}}{Z(\beta)},\quad Z(\beta)=\sum_x e^{-\beta E(x)},\quad \beta=(k_BT)^{-1}.$$

El producto $\beta E$ es adimensional. Esta aproximación exige un baño suficientemente grande y una interacción débil. Rauf §2.5 presenta el factor de Boltzmann en el contexto de gases clásicos diluidos; aquí extendemos la discusión al ensamble discreto de espines. No confundas la distribución canónica de microestados con la densidad de velocidades de Maxwell, que incluye la medida de volumen en el espacio de velocidades.

**Ejemplo 2.** Dos estados con diferencia de energía $2k_BT$ presentan razón de probabilidades $e^{-2}\approx0.1353$. Si el nivel superior tiene diez microestados y el inferior uno, la razón de probabilidades de niveles es $10e^{-2}\approx1.353$; el nivel superior puede ser más probable por razones entrópicas.

## 3. Máxima entropía y familia exponencial

Una segunda deducción utiliza el principio de máxima entropía. Conocemos únicamente la normalización y la energía promedio $U$. Buscamos una distribución sobre un conjunto finito de microestados con medida uniforme que maximice $H=-\sum_x p(x)\log p(x)$. Definimos

$$\mathcal J=-\sum_x p_x\log p_x-\lambda(\sum_xp_x-1)-\beta(\sum_xp_xE_x-U).$$

Derivando respecto a $p_x$ en el interior, obtenemos $-\log p_x-1-\lambda-\beta E_x=0$. Por tanto $p_x=e^{-1-\lambda}e^{-\beta E_x}$. La normalización fija $e^{-1-\lambda}=1/Z$. La entropía es estrictamente cóncava sobre el interior del simplex; las restricciones son afines. Si la energía media deseada es interior al intervalo accesible y la energía no es constante, la solución es única y el multiplicador se determina por $U$.

Con una referencia no uniforme $q$, el problema adecuado es minimizar $D_{KL}(p\Vert q)$ con restricciones de momentos. La solución general es $p_\theta(x)=q(x)\exp(\theta^Tf(x)-A(\theta))$, donde $A=\log\sum_xq(x)e^{\theta^Tf(x)}$. En espacio continuo importa la medida de referencia; la entropía diferencial no es invariante ante cambios de coordenadas. Murphy §2.4.7 deriva esta familia exponencial bajo restricciones. En ML, los momentos pueden ser correlaciones, densidades, funciones de orden o características aprendidas.

**Ejemplo 3.** Un sistema de dos niveles 0 y $\Delta$ tiene $U=\Delta p_1$. Para $U=\Delta/4$, resulta $p_1=1/4$, $p_0=3/4$ y $\beta=\log3/\Delta$. No fue necesario suponer una dinámica de colisiones. Si $U$ excede $\Delta/2$, el multiplicador sería negativo; eso solo tiene interpretación de temperatura negativa en sistemas apropiados con espectro acotado.

![Distribuciones factibles y máxima entropía](figuras/02-maxent.png)

## 4. Función de partición y energía libre

La normalización es una suma sobre microestados, no una constante irrelevante cuando se ajustan parámetros. Diferenciando $Z$ respecto a $\beta$, para una energía que no depende de la temperatura, $\partial_\beta Z=-\sum_x E_xe^{-\beta E_x}$. Dividir por $Z$ produce

$$U=-\partial_\beta\log Z,\qquad \partial_\beta^2\log Z=\langle E^2\rangle-\langle E\rangle^2.$$

La segunda igualdad se obtiene derivando el cociente $U$ y muestra que $\log Z$ es convexa en $\beta$. La energía libre de Helmholtz es $F=-k_BT\log Z$. Sustituyendo $\log p=-\beta E-\log Z$ en la definición de entropía física, $S=k_B(\beta U+\log Z)$, de modo que $F=U-TS$. La distribución canónica minimiza el funcional $\mathcal F[p]=\langle E\rangle_p-TS[p]$: restando el valor de equilibrio se obtiene $k_BT D_{KL}(p\Vert p_\beta)$. Esta identidad es un puente con inferencia variacional y la ELBO de la Clase 44.

**Ejemplo 4.** Para niveles $0,\Delta$ no degenerados, $Z=1+e^{-\beta\Delta}$ y $U=\Delta/(1+e^{\beta\Delta})$. Para $\beta\Delta=1$, $U/\Delta\approx0.269$ y $S/k_B=-p\log p-(1-p)\log(1-p)\approx0.582$. La energía libre puede ser negativa aunque ambas energías sean no negativas; no hay contradicción porque se ha fijado un origen de energía.

## 5. Fluctuaciones y respuesta

Con $C=\partial U/\partial T$, la regla de la cadena da $\partial_T\beta=-1/(k_BT^2)$. Por tanto

$$C=\frac{\operatorname{Var}(E)}{k_BT^2}.$$

En presencia de un campo $h$ que multiplica a la magnetización $M$, $E=E_0-hM$. A temperatura fija, $\partial_h\log Z=\beta\langle M\rangle$ y $\chi=\partial_h\langle M\rangle=\beta\operatorname{Var}(M)$. Estas expresiones son extensivas; dividir por el número de espines permite comparar tamaños. La respuesta magnética se deriva de $M$ con signo, no de $|M|$. Algunos estudios de tamaño finito usan fluctuaciones de $|M|$ como diagnóstico alternativo; no es exactamente la susceptibilidad definida por derivada de campo.

**Ejemplo 5.** Si a $T=2$ y $k_B=1$ una red de 16 espines presenta varianza de energía 40, su calor específico por espín es $40/(16\cdot4)=0.625$. No divides otra vez por 16. Si la muestra está autocorrelacionada, la fórmula termodinámica permanece válida pero el estimador posee incertidumbre mayor que en muestras IID.

![Probabilidad, energía, capacidad calorífica y entropía de dos niveles](figuras/01-boltzmann.png)

## 6. Modelo de Ising y geometría

Definimos espines $s_i\in\{-1,+1\}$ en los nodos de una red cuadrada periódica. Cada enlace no dirigido se cuenta exactamente una vez:

$$E(s)=-J\sum_{\langle i,j\rangle}s_i s_j-h\sum_i s_i.$$

Para $J>0$ se favorece alineación; para $J<0$ se favorece antialineación. Esta clase emplea $J>0$ y usualmente $h=0$. Una red cuadrada de lado $L\ge3$ y periodicidad posee $N=L^2$ espines y $2N$ enlaces. En código, sumar los productos con el vecino de arriba y el de la izquierda cuenta cada enlace una vez. Para el caso $L=2$ esta convención corresponde a enlaces periódicos duplicados entre pares, por lo que debe declararse explícitamente si se usa. Evitaremos esa ambigüedad en los experimentos.

El modelo tiene simetría global $s\mapsto-s$ a campo cero. Para una red finita, el promedio exacto de $M$ es cero incluso cuando existen estados muy ordenados. El valor absoluto $\langle|M|\rangle/N$ describe orden sin elegir arbitrariamente una dirección. Los dos estados totalmente alineados tienen energía mínima $-2JN$. En una muestra de baja temperatura, una cadena local puede permanecer mucho tiempo en un solo sector magnético; observar una media no nula en una cadena corta no contradice la simetría del ensamble.

**Ejemplo 6.** Para $L=4$, $J=1$, $h=0$, una configuración totalmente positiva tiene $E=-32$ y $M=16$. Invertir un espín rompe cuatro enlaces: cada uno pasa de -1 a +1, de modo que $\Delta E=8$ y $M=14$. El resto de enlaces no cambia. El cálculo local evita recomputar la energía de toda la red.

## 7. Enumeración exacta y límites

Una red de $N$ espines tiene $2^N$ configuraciones. La enumeración usa un entero como patrón binario y transforma cada bit en un espín. Para 16 espines hay 65 536 estados: podemos normalizar exactamente y evaluar todos los observables. Para 64 espines hay aproximadamente $1.84\times10^{19}$ estados; una enumeración directa resulta impracticable. La complejidad aumenta exponencialmente en el área de la red. Esta es la razón matemática para recurrir a Monte Carlo o métodos aproximados.

Para evitar desbordamientos, si $l_x=-\beta E(x)$ y $a=\max l_x$, calculamos $\log Z=a+\log\sum_x\exp(l_x-a)$. El factor máximo se cancela sin cambiar la distribución. Esta técnica de logsumexp es la misma usada en softmax y modelos de lenguaje. Para calcular varianzas, preferimos diferencias respecto a la media en vez de restar dos cantidades casi iguales. En el laboratorio C se enumera exactamente la red $4\times4$ a $T=2.5$ para obtener energía media, magnetización absoluta y fluctuaciones de energía, y se compara con Monte Carlo. Para una red de espines equiprobables el límite de alta temperatura es $S/(Nk_B)\to\log2$.



**Ejemplo 7.** A temperatura muy alta los espines son prácticamente independientes y equiprobables: $E[M]=0$, $\operatorname{Var}(M)=N$. Por tanto $\langle M^2\rangle/N^2=1/N$. A temperatura muy baja, para una red finita sin campo, dominan dos estados alineados; $S\to k_B\log2$, no exactamente cero para el ensamble simétrico.

## 8. Monte Carlo y balance detallado

Para muestrear una distribución $\pi$, construimos una cadena de Markov de transición $P$. La condición estacionaria es $\pi^TP=\pi^T$. El balance detallado $\pi(x)P(x,y)=\pi(y)P(y,x)$ es suficiente (no necesario) para estacionariedad: sumando respecto a $x$ obtenemos la igualdad anterior. La convergencia al objetivo requiere además condiciones como irreducibilidad y aperiodicidad; la estacionariedad por sí sola no garantiza una mezcla rápida.

Metropolis-Hastings propone $y$ desde $q(y|x)$ y acepta con probabilidad $a=\min[1,\pi(y)q(x|y)/(\pi(x)q(y|x))]$. El flujo aceptado es el mínimo de los dos flujos de propuesta opuestos, por lo que es simétrico. Para inversión de un espín con propuesta simétrica, la función de partición se cancela y queda $a=\min(1,e^{-\beta\Delta E})$. Una transición rechazada conserva el estado y debe contarse como parte de la cadena. Guardar solo estados aceptados cambia la distribución visitada en general.

En el laboratorio se propone invertir cada espín de la subred activa; la aceptación depende del cambio de energía. En redes periódicas de lado par, los nodos se dividen en dos subredes de paridad. No existen enlaces internos a una subred, por lo que las actualizaciones condicionadas a la otra pueden realizarse en paralelo. Se actualiza una paridad y luego la otra, recomputando los vecinos. Cada subpaso preserva el ensamble y la composición también; no se requiere que el barrido compuesto sea reversible. Una variante perezosa, que añade una probabilidad explícita de conservar el estado, puede evitar problemas de periodicidad; no es la variante ejecutada aquí. En particular, no extrapoles la validez del muestreo al límite de temperatura infinita, en que todas las propuestas se aceptan.

**Ejemplo 8.** Para un espín con $\Delta E=8$ a $T=2$ en unidades reducidas, Metropolis acepta una propuesta de inversión con probabilidad $e^{-4}=0.01832$. Si se añadiera una propuesta perezosa con probabilidad de inversión de 1/2, la probabilidad de inversión por visita sería $0.00916$. Para $\Delta E=-8$ la aceptación condicionada a proponer invertir es uno.

## 9. Gibbs sampling y condicionales locales

Fijando todos los espines excepto $s_i$, la parte relevante de la energía es $-s_i(J\sum_{j\in N(i)}s_j+h)$. Denotamos el campo local por $a_i$. Dividir la masa de $s_i=+1$ por la suma de ambas masas da

$$P(s_i=+1\mid s_{-i})=\frac{e^{\beta a_i}}{e^{\beta a_i}+e^{-\beta a_i}}=\operatorname{sigmoid}(2\beta a_i).$$

Gibbs sustituye el espín por una muestra de esta distribución. No necesita aceptar o rechazar una propuesta adicional. Murphy §12.3.3 explica este esquema para redes de Ising y la actualización de tablero de ajedrez. El parentesco con regresión logística es exacto: las entradas son los vecinos y el campo local es un logit escalado. No obstante, el conjunto de condicionales pertenece a una distribución conjunta con restricciones de simetría entre acoplamientos. Entrenar modelos logísticos independientes sin controlar compatibilidad puede generar condicionales que no corresponden a la misma energía global.

**Ejemplo 9.** Tres vecinos positivos y uno negativo dan $a_i=2J+h$. Para $J=1$, $h=0$ y $T=2$, $P(+)=\operatorname{sigmoid}(2)\approx0.881$. Si hay dos vecinos de cada signo y campo cero, la probabilidad es 1/2. El calor térmico introduce fluctuaciones incluso en regiones ordenadas.

## 10. Autocorrelación e incertidumbre

En cadenas estacionarias, el promedio de $n$ observaciones correlacionadas tiene varianza aproximada $\sigma_A^2\tau_A/n$, con $\tau_A=1+2\sum_{k\ge1}\rho_A(k)$ bajo sumabilidad y condiciones regulares. Definimos el tamaño efectivo aproximado $n_{eff}=n/\tau_A$. La autocorrelación es específica del observable: la energía puede mezclar mucho más rápido que el signo de la magnetización. En el laboratorio C estimamos la autocorrelación de energía, centrando por cadena y truncando antes del primer valor no positivo. Esta es una heurística, no un intervalo garantizado; centrar cada cadena puede ocultar diferencias lentas entre cadenas.

La fase inicial de calentamiento busca reducir dependencia de la condición inicial. No existe un número de barridos universal. Compara arranques ordenados y aleatorios, múltiples cadenas, trazas, medias por bloques y estabilidad de observables. El adelgazamiento reduce almacenamiento, pero no crea información; suele ser mejor aprovechar las muestras disponibles con un estimador de incertidumbre que tenga en cuenta su dependencia. Cerca de la transición puede aparecer ralentización crítica. Algoritmos de clúster pueden mejorar la mezcla, pero quedan como ampliación.

![Traza Monte Carlo y calentamiento](figuras/03-trazas.png)

![Autocorrelación de energía](figuras/04-autocorrelacion.png)

En C, 16 000 registros posteriores al calentamiento producen una energía media de -1.37406 frente a -1.37912 exacta. El factor estimado de autocorrelación de energía es 2.369 y el tamaño efectivo aproximado 6753. Para $|m|$ se obtiene 0.76195 frente a 0.76471 exacto. Estos acuerdos no garantizan que todos los observables estén equilibrados.

**Ejemplo 10.** Con 40 000 muestras y $\tau_A=20$, el tamaño efectivo es aproximadamente 2000, no 40 000. Un error estándar calculado como IID sería unas $\sqrt{20}\approx4.47$ veces demasiado pequeño. Si el muestreo no es estacionario, ni siquiera esta corrección elimina el sesgo.

## 11. Transiciones de fase y tamaño finito

En el límite termodinámico de Ising bidimensional cuadrado, isotrópico, de primeros vecinos, ferromagnético y sin campo, la temperatura crítica exacta satisface $k_BT_c/J=2/\log(1+\sqrt2)\approx2.269185$. Este resultado conocido se usa como referencia externa teórica, sin deducir la solución de Onsager en esta clase. Para cualquier red finita $Z$ es una suma finita de exponenciales positivas; la energía libre es analítica para $T>0$. No existe una singularidad verdadera a tamaño finito. Los máximos de respuesta y los cambios rápidos de orden son señales de un cruce que se aproxima a una transición en el límite adecuado.

El parámetro de orden describe la ruptura de simetría. Cerca de la transición, la longitud de correlación crece y las fluctuaciones de energía se intensifican. Comparar $L=8,16$ permite observar el redondeo de las curvas, pero el máximo de calor específico depende de la malla de temperaturas, el tiempo de equilibración y la variación muestral. No interpretes diferencias pequeñas en la posición de los máximos como estimaciones precisas de exponentes críticos.

![Curvas de orden y capacidad calorífica por tamaño](figuras/06-observables.png)

![Configuraciones de espines simuladas](figuras/05-ising.png)

En la malla simulada el máximo de calor específico se observa en 2.35 para ambos tamaños. La magnetización absoluta media pasa de 0.98018 a 0.24398 para $L=8$ y de 0.97915 a 0.11957 para $L=16$, entre $T=1.6$ y $T=3.6$.

**Ejemplo 11.** Si el máximo muestreado se sitúa en $T=2.35$ y la malla tiene pasos del orden de 0.1, no es razonable declarar $T_c=2.3500$ con cuatro decimales. Debemos refinar la malla, aumentar réplicas, estimar errores correlacionados y ajustar una ley de tamaño finito con un rango de tamaños justificado.

## 12. Modelos basados en energía

Un EBM define $p_\theta(x)=e^{-\mathcal E_\theta(x)}/Z_\theta$. La energía del modelo puede ser una cantidad adimensional aprendida; no necesariamente corresponde a julios. En un modelo físico canónico, $\mathcal E=\beta E$. Sumar una constante a todas las energías no altera las probabilidades. En dominios continuos hay que garantizar que $Z$ sea finita. Una red arbitraria que asigna energía pequeña a todas las entradas lejanas podría no definir una densidad normalizable.

Murphy capítulo 24 estudia los EBM y la dificultad de calcular su normalización. A diferencia de un modelo discriminativo que calcula $p(y|x)$, aquí se aprende una distribución sobre configuraciones. Un estado de energía baja es relativamente probable por microestado; una región con gran volumen puede acumular más masa aunque sus energías sean mayores. Para generar datos necesitamos un procedimiento de muestreo válido, no simplemente minimizar la energía para encontrar un modo.

**Ejemplo 12.** Si una energía discreta tiene valores $[0,1,2]$, la distribución se obtiene de pesos $[1,e^{-1},e^{-2}]$. Agregar 100 a todos los valores multiplica el numerador y denominador por $e^{-100}$; las probabilidades no cambian. Por eso la constante aditiva de una energía no es identificable mediante muestras de equilibrio.

## 13. Deducción del gradiente de máxima verosimilitud

Sea $\widehat p$ la distribución empírica. La pérdida media es $J(\theta)=E_{\widehat p}[\mathcal E_\theta]+\log Z_\theta$. Al diferenciar la función de partición, suponiendo que sea válido intercambiar derivación y suma o integral,

$$\nabla_\theta\log Z=-E_{p_\theta}[\nabla_\theta\mathcal E_\theta],$$

$$\nabla J=E_{\widehat p}[\nabla\mathcal E_\theta]-E_{p_\theta}[\nabla\mathcal E_\theta].$$

El primer término usa datos y el segundo exige muestras del modelo. Si la energía es $-\theta^Tf(x)$, $J=A(\theta)-\theta^T\bar f$, $\nabla J=E_\theta[f]-\bar f$ y el Hessiano es $\operatorname{Cov}_\theta(f)$. Es semidefinido positivo. Para una red neuronal no lineal en los parámetros no se garantiza convexidad. En modelos grandes, el término del modelo puede estimarse mediante MCMC; contrastive divergence usa cadenas cortas iniciadas en datos y no es en general un gradiente exacto de máxima verosimilitud. En la Clase 45 aprendimos una alternativa mediante score matching.

En el laboratorio E ajustamos $K=\beta J$ y $H=\beta h$ de Ising de 9 espines (3×3). Las características suficientes son la suma de enlaces $B$ y la magnetización $M$. La maximización de likelihood iguala sus esperanzas modeladas con los momentos observados. La enumeración permite evaluar el gradiente sin ruido Monte Carlo; las estimaciones aún tienen error estadístico porque los datos son finitos.

![Ajuste de parámetros de energía](figuras/07-inversa.png)

Con 2500 muestras de ajuste y 1000 reservadas, los parámetros verdaderos $(0.31,0.14)$ se estiman como $(0.30789,0.14303)$. La NLL reservada pasa de 6.23832 para el modelo uniforme a 3.63136 para el ajustado, en nats por configuración. El error máximo del gradiente comprobado por diferencias finitas es $2.30\times10^{-9}$.

**Ejemplo 13.** Si $\bar B=12$ y $E_\theta[B]=8$, el gradiente de NLL respecto a $K$ es -4. Descenso de gradiente incrementa $K$, favoreciendo configuraciones alineadas. Si no conocemos la temperatura, observaciones de equilibrio solo identifican $\beta J$ y $\beta h$, no los tres valores por separado.

## 14. Pseudolikelihood y Boltzmann machines

Una alternativa al cálculo de $Z$ es maximizar la suma de log-probabilidades condicionales locales. Para Ising, cada término utiliza la sigmoide del campo local. Esto permite ajustar redes grandes sin enumerar todos los estados, aunque pseudolikelihood y likelihood global son objetivos diferentes. La consistencia requiere hipótesis sobre el modelo y el régimen de datos; no garantiza resultados exactos con muestras finitas correlacionadas. Una Boltzmann machine extiende el modelo de interacciones con variables ocultas, y una RBM restringe las conexiones a dos conjuntos sin enlaces internos. En la arquitectura bipartita, las condicionales de las unidades de una capa se factorizan dada la otra, permitiendo Gibbs por bloques. Murphy §4.3.3 presenta esta conexión. No entrenaremos una RBM completa en esta sesión: el propósito es comprender su base estadística.

**Ejemplo 14.** Con $K=0.4$, $H=0.1$ y suma de vecinos 2, el logit para espín positivo es $2(0.4\cdot2+0.1)=1.8$, de modo que su probabilidad condicional es 0.858. La pseudolikelihood evalúa esa probabilidad en cada nodo observado, pero no mide directamente la probabilidad conjunta de toda la configuración.

## 15. Clasificación de regímenes y simetría

La tarea supervisada consiste en distinguir configuraciones de dos grupos de temperaturas alejadas de la región crítica. Una regresión logística sobre la magnetización con signo no respeta necesariamente la inversión global; un predictor lineal sobre $m$ asigna puntuaciones de signo opuesto a configuraciones invertidas, aunque ambas representen el mismo régimen. En cambio, $|m|$ y $E/N$ son invariantes ante esa simetría. El uso de conocimiento físico puede aportar más que aumentar el número de parámetros. Una CNN puede aprender características locales, pero conviene comparar con una referencia interpretable antes de justificar su complejidad. Podemos incorporar periodicidad en padding y simetrías mediante aumento de datos o arquitectura.

La partición se realiza por cadenas independientes completas: si dos configuraciones cercanas de la misma cadena aparecen en entrenamiento y prueba, una alta exactitud puede reflejar dependencia temporal. El laboratorio F reutiliza las 88 cadenas de la red 16×16 del laboratorio D: ocho por cada una de once temperaturas. Para las seis temperaturas extremas (T ≤ 2 o T ≥ 3) se usan cinco cadenas por temperatura para entrenamiento, una para validación y dos para prueba. Cada cadena aporta 200 configuraciones guardadas. Se aplica escalado únicamente dentro del pipeline de entrenamiento. Luego se evalúan probabilidades promedio en cadenas reservadas de todas las temperaturas, incluyendo las intermedias que no se usan en entrenamiento. La etiqueta significa temperatura de procedencia, no una verdad binaria de fase en una red finita. La temperatura donde la probabilidad es 1/2 depende del clasificador, temperaturas usadas para entrenar y distribución de datos.

![Clasificación con características físicas y temperaturas intermedias](figuras/08-clasificacion.png)

La exactitud balanceada reservada para $m$ con signo, $|m|$ y $|m|$ junto a energía por espín es 53.04 %, 99.83 % y 99.96 %, respectivamente. Los resultados corresponden a una sola simulación de temperaturas extremas separadas, no a la identificación universal de fases.

**Ejemplo 15.** Una muestra a $T=2.2$ con magnetización casi nula puede ser una configuración con dominios opuestos; un modelo entrenado solo en 1.6 y 3.5 podría asignarle probabilidad alta de clase caliente. Eso no demuestra que el sistema esté por encima de la temperatura crítica.

## 16. Del modelo de Ising a investigación científica

Un problema de materiales puede requerir predecir una fase, estimar un parámetro de interacción o generar microestructuras. Son objetivos distintos: clasificación, inferencia inversa y modelado generativo. Diseña las métricas según el objetivo. Para inferencia de parámetros, evalúa error de $K,H$ y su incertidumbre; para generación, compara energía, correlaciones, histogramas de magnetización y cobertura de sectores; para clasificación, evalúa por unidades independientes y reporta calibración si utilizas probabilidades como decisiones. Un generador que produce únicamente estados positivos a baja temperatura puede obtener energía correcta y aun así ignorar la mitad de la distribución simétrica.

El mismo razonamiento sirve para señales físicas: una ventana no equivale a una realización independiente, y aprender la distribución de un observable no garantiza conocer la dinámica que lo produjo. En datos de sensores conviene documentar temperatura ambiental, instrumento, frecuencia de muestreo y variación entre unidades, para distinguir cambio de régimen de cambio instrumental. Si una ley física conocida explica los datos, úsala como referencia o incorpórala al modelo. Una red más compleja requiere una motivación concreta y una comparación justa.

**Ejemplo 16.** Dos simuladores producen las mismas energías promedio pero uno no cambia nunca el signo de $M$. Para energía quizá ambos sean útiles, pero para estimar susceptibilidad y simetría de la distribución el segundo puede fallar. La validación debe considerar varios observables, no solamente uno que sea fácil de reproducir.

## 17. Protocolo reproducible y lectura de resultados

Primero registra unidades: en los notebooks $J=k_B=1$, la temperatura se expresa en $J/k_B$, el campo en unidades de $J$ y la energía por espín en $J$. Segundo, verifica la implementación en un sistema enumerable. Tercero, establece semillas, número de cadenas, calentamiento, separación de muestras y observables antes de examinar resultados. Cuarto, compara tamaños sin confundir error de discretización térmica con error Monte Carlo. Quinto, conserva configuraciones de prueba por cadenas y usa referencias simples. El resultado de clasificación no se emplea para ajustar retrospectivamente temperaturas de entrenamiento. Reporta las limitaciones de cualquier afirmación crítica.

En esta sesión el muestreo es local y de duración moderada. Los laboratorios A y B utilizan sumas o soluciones numéricas de problemas finitos, y C proporciona además una referencia por enumeración (salvo redondeo de punto flotante), mientras que los laboratorios C, D y F son simulaciones. Las cifras no constituyen una determinación de exponentes ni una medición experimental. Para un trabajo de publicación serían necesarias pruebas de equilibración más exhaustivas, incertidumbre por cadena, mayor variedad de tamaños, análisis de escalamiento, y comparación de algoritmos de actualización. El laboratorio E usa muestras independientes de la enumeración, para separar el error de estimación del error de MCMC.

## 18. Laboratorios y proyecto integrador

| Laboratorio | Meta | Evidencia |
|---|---|---|
| A | Dos niveles con degeneración | Curvas de probabilidad, energía, calor y entropía |
| B | Máxima entropía | Distribuciones factibles y KL |
| C | Metropolis | Comparación con referencia exacta y autocorrelación |
| D | Tamaño finito | Curvas para dos tamaños y microestados |
| E | Aprender energía | Ajustar K,H y verificar gradiente |
| F | Clasificación | Comparar magnetización con signo y observables invariantes |

Proyecto: construye un estudio de equilibrio de Ising a campo cero. Declara una pregunta y un protocolo, compara enumeración y Monte Carlo, estima errores por bloques o réplicas independientes, amplía el rango de tamaños y compara un modelo de clasificación con un umbral físico. Explora el efecto de la simetría global. No utilices el rendimiento sobre estados intermedios para afirmar una temperatura crítica exacta. Presenta código reproducible, datos resumidos, figuras con unidades y conclusiones limitadas a los resultados. La rúbrica se encuentra en la evaluación. Como extensión, implementa Gibbs y compara autocorrelación por barrido y por tiempo de cómputo.

## 19. Formulario y errores frecuentes

- Gibbs: $p=e^{-\beta E}/Z$, $Z=\sum_xe^{-\beta E}$.
- Energía: $U=-\partial_\beta\log Z$; fluctuación: $C=\operatorname{Var}(E)/(k_BT^2)$.
- Magnetización: $M=\sum_i s_i$; respuesta: $\chi=\beta\operatorname{Var}(M)$.
- Ising: $E=-JB-hM$; $\Delta E=2s_i(J\sum_j s_j+h)$.
- Metropolis simétrico: $a=\min(1,e^{-\beta\Delta E})$.
- Gibbs local: $P(+)=\operatorname{sigmoid}(2\beta a_i)$.
- EBM: $\nabla J=E_{datos}[\nabla\mathcal E]-E_{modelo}[\nabla\mathcal E]$.

Errores frecuentes: contar cada enlace dos veces; confundir degeneración con probabilidad de un microestado; guardar únicamente estados aceptados; actualizar todos los nodos simultáneamente con condicionales antiguas; usar paridad en una red periódica impar; suponer que calentamiento fijo garantiza equilibrio; tratar configuraciones correlacionadas como IID; confundir $\langle M\rangle$ con $\langle|M|\rangle$; interpretar una red finita como una singularidad termodinámica; interpretar una probabilidad del clasificador como temperatura física. Antes de aplicar ML, verifica límites de temperatura, energía mínima, simetría y normalización. Estas comprobaciones reducen el riesgo de entrenar una red con datos producidos por un simulador incorrecto.

## 20. Cierre y autoevaluación

Has conectado una distribución de equilibrio con una familia exponencial, una función objetivo y una cadena de Markov. Puedes interpretar la derivada de la función de partición como momento físico y el gradiente de likelihood como diferencia de momentos. En la siguiente clase estudiaremos PINNs: en lugar de aprender únicamente distribuciones de equilibrio, incorporaremos ecuaciones diferenciales y condiciones iniciales o de frontera a la función de pérdida. Antes de avanzar, explica sin consultar fórmulas por qué se cancela Z en Metropolis, pero no al aprender la energía; por qué el signo de M se anula en un ensamble simétrico; y por qué una clasificación de temperaturas extremas no determina una transición crítica. Resuelve los diez ejercicios y registra tus resultados únicamente cuando hayas realizado las evaluaciones.
