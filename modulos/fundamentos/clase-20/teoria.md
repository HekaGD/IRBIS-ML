# Clase 20 — Teoría de la información, entropía y divergencia KL

## 0. Ruta de aprendizaje

**Módulo I · Unidad 5 · Probabilidad, estadística e inferencia.** Tiempo recomendado: 12–14 horas. Dedica cinco horas a teoría, tres a laboratorios, tres a ejercicios y una o dos a evaluación y repaso. Necesitas distribuciones conjuntas (clase 15), convergencia (16), verosimilitud (17), optimización restringida (12) e inferencia bayesiana (19). Esta clase cierra el módulo de fundamentos; no sustituye la evaluación personal.

Lecturas principales: Bishop, *Pattern Recognition and Machine Learning*, §1.6, pp. 48–58; Murphy, *Probabilistic Machine Learning: Advanced Topics*, cap. 5, pp. 217–254 y §10.1, pp. 433–436. Rauf, *Physics of Data Science and Machine Learning*, §6.1, complementa la motivación física. Las deducciones y experimentos siguientes son desarrollos didácticos propios. Convención: logaritmo natural salvo indicación de bits; $0\ln 0=0$ por continuidad. Todas las mediciones computacionales son sintéticas.

Estudia §§1–8 y ejecuta A–B; §§9–14 y C–D; §§15–20 y E–F. Después resuelve los ejercicios sin consultar las soluciones. El objetivo es poder justificar una función de pérdida probabilística, interpretar información mutua, derivar una distribución de equilibrio y comprender por qué KL tiene dos orientaciones diferentes.

## 1. Del fenómeno físico a la información

Imagina un instrumento que registra si una partícula cruzó una región en una ventana temporal. Si conocemos con certeza que siempre la atraviesa, la lectura aporta poca información nueva. Si la ocurrencia es muy rara, una detección inesperada modifica considerablemente nuestra descripción del sistema. La teoría de la información cuantifica esta sorpresa sin depender del significado semántico del mensaje. No mide si una noticia es importante, si una medición es verdadera o si un sensor está bien calibrado: depende de un modelo de probabilidades.

Queremos una cantidad $s(p)$ asociada a un evento con probabilidad $p$, decreciente y continua, con $s(1)=0$. Para eventos independientes exigimos aditividad: $s(pq)=s(p)+s(q)$. Escribimos $p=e^{-t}$ y definimos $g(t)=s(e^{-t})$. Entonces $g(t+u)=g(t)+g(u)$ para tiempos no negativos. Para racionales positivos la aditividad da $g(m/n)=m g(1)/n$; por continuidad se extiende a todos los reales positivos. Luego $g(t)=ct$, y la monotonía requiere $c>0$. Obtenemos $s(p)=-c\ln p$. La constante fija unidades, no el contenido físico de un evento. Para bits usamos $c=1/\ln 2$.

**Ejemplo 1.** Una alarma tiene probabilidad 0.01 bajo condiciones normales. Su sorpresa es $-\ln 0.01=4.6052$ nats, o 6.6439 bits. Una alarma de probabilidad 0.5 aporta un bit. Dos alarmas independientes de probabilidad 0.01 aportan 13.2877 bits; si la segunda es una copia exacta de la primera, la probabilidad conjunta sigue siendo 0.01 y no se duplica la información. Esta diferencia importa en adquisiciones acústicas con ventanas solapadas.

## 2. Entropía discreta de Shannon

Sea una variable discreta $X$ con probabilidades $p_i$ en un conjunto finito de $K$ estados. Su entropía es la sorpresa esperada:

$$H(X)=-\sum_{i=1}^K p_i\ln p_i.$$

Cada sumando es no negativo, de modo que $H\geq0$. La igualdad ocurre solo si un estado tiene probabilidad uno. En una distribución Bernoulli,

$$H_b(p)=-p\ln p-(1-p)\ln(1-p).$$

Derivamos en el interior del intervalo: $H_b'(p)=\ln((1-p)/p)$ y $H_b''(p)=-1/p-1/(1-p)<0$. Por tanto el único máximo es $p=1/2$, con valor $\ln 2$ nats. Al acercarnos a los extremos, la sorpresa de un evento raro aumenta pero su contribución promedio tiende a cero. No confundas información de una realización con entropía del mecanismo.

**Ejemplo 2.** Cuatro estados tienen probabilidades 1/2, 1/4, 1/8, 1/8. La sorpresa en bits es 1, 2, 3, 3. La media es $0.5+0.5+0.375+0.375=1.75$ bits. Una distribución uniforme sobre los mismos estados tiene 2 bits. El código prefijo 0, 10, 110, 111 representa esos estados con longitud esperada exactamente 1.75 bits; no todo conjunto de probabilidades admite longitudes enteras ideales.

![Entropía y sorpresa para una Bernoulli](figuras/01-entropia.png)

## 3. Concavidad y máxima entropía discreta

La función $f(t)=-t\ln t$ tiene segunda derivada $-1/t<0$ en el interior. La entropía es suma de funciones cóncavas y es estrictamente cóncava en el simplex de probabilidad. Por Jensen, para la uniforme $u_i=1/K$:

$$\frac{1}{K}\sum_i f(p_i)\leq f\left(\frac{1}{K}\sum_i p_i\right)=f(1/K).$$

Multiplicando por K resulta $H(p)\leq\ln K$. La igualdad exige todos los $p_i$ iguales. También podemos usar Lagrange: al extremar $-\sum p_i\ln p_i-\alpha(\sum p_i-1)$ obtenemos $-\ln p_i-1-\alpha=0$, así que todos son iguales; la concavidad demuestra optimalidad global. La desigualdad incluye la frontera por continuidad. Esta demostración permite interpretar el número efectivo de estados $\exp H$, que varía entre 1 y K. No es necesariamente entero.

**Ejemplo 3.** Un sensor digital de 8 niveles tiene máximo de 3 bits por lectura. Si solo usa dos niveles equiprobables, entrega un bit de entropía por lectura. La resolución nominal del ADC no es su contenido de información útil. Si los niveles contienen ruido independiente del estado que deseamos estimar, incluso esos bits pueden no ayudar a inferirlo.

## 4. Entropía conjunta y condicional

Con una tabla conjunta $p_{ij}=P(X=i,Y=j)$, definimos

$$H(X,Y)=-\sum_{ij}p_{ij}\ln p_{ij},\qquad H(Y\mid X)=\sum_i p_i H(Y\mid X=i).$$

La regla del producto $p_{ij}=p_i p_{j\mid i}$ implica, en el soporte positivo,

$$-\sum_{ij}p_{ij}\ln p_{ij}=-\sum_i p_i\ln p_i-\sum_{ij}p_{ij}\ln p_{j\mid i}.$$

Por tanto $H(X,Y)=H(X)+H(Y\mid X)$. La identidad se generaliza inductivamente a una secuencia: $H(X_1,\ldots,X_n)=\sum_t H(X_t\mid X_1,\ldots,X_{t-1})$. Esto fundamenta la modelización autorregresiva de señales y texto: no hay que modelar cada posible secuencia mediante una única tabla gigantesca. Las condicionales se multiplican para obtener la conjunta y sus sorpresas se suman.

**Ejemplo 4.** Sea X un bit uniforme y $Y=X\oplus E$ donde E es independiente y Bernoulli de parámetro 0.1 (canal binario simétrico). Y es uniforme, pero $H(Y\mid X)=H_b(0.1)/\ln 2=0.4690$ bits; $H(X,Y)=1.4690$ bits. Las lecturas no aportan dos bits independientes. Si un sensor se copia sin errores, la conjunta conserva solo un bit.

## 5. Divergencia de Kullback–Leibler

Dos distribuciones p y q pueden describir el mismo espacio de estados, pero con probabilidades diferentes. Definimos

$$D_{KL}(p\Vert q)=\sum_{i:p_i>0}p_i\ln\frac{p_i}{q_i}.$$

Si existe $p_i>0$ y $q_i=0$, la divergencia es infinita. La distribución que genera las observaciones es p; q es el modelo que las describe. Esta orientación es importante. Para probar no negatividad usamos $\ln t\leq t-1$, igualdad solo en t=1. Aplicamos a $q_i/p_i$:

$$D_{KL}(p\Vert q)\geq\sum_{p_i>0}(p_i-q_i)=1-\sum_{p_i>0}q_i\geq0.$$

La igualdad exige $q_i=p_i$ en todo soporte de p y ninguna masa de q fuera de él. Es la desigualdad de Gibbs. En densidades la misma prueba funciona integrando con respecto a p, bajo las condiciones de existencia; si p no es absolutamente continua respecto de q, KL es infinita. La prueba no necesita asumir que todos los estados de q son positivos si se manejan correctamente los ceros.

**Ejemplo 5.** Sean p=(0.9,0.1) y q=(0.5,0.5). Entonces $D(p\Vert q)=0.9\ln1.8+0.1\ln0.2\approx0.3681$ nats, mientras que $D(q\Vert p)=0.5\ln(5/9)+0.5\ln 5\approx0.5108$. La divergencia no es simétrica y no es una distancia métrica. No se puede aplicar directamente la desigualdad triangular. Por ejemplo para Bernoulli con parámetros 0.1, 0.5, 0.9, $D(0.1\Vert0.9)=0.8\ln9\approx1.758$, mayor que la suma de las dos divergencias anteriores.

![Asimetría de KL y entropía cruzada](figuras/02-kl.png)

## 6. Entropía cruzada y máxima verosimilitud

La entropía cruzada es $H(p,q)=-\sum_i p_i\ln q_i$, de donde inmediatamente

$$H(p,q)=H(p)+D_{KL}(p\Vert q).$$

Si p no cambia, minimizar la entropía cruzada respecto de q equivale a minimizar KL. Para una muestra IID discreta de N observaciones, la frecuencia empírica $\hat p_i=n_i/N$ permite escribir $-\ln L(\theta)/N=-\sum_i\hat p_i\ln q_\theta(i)$. El MLE minimiza esa entropía cruzada empírica. Para datos continuos, la pérdida es la log-densidad negativa promedio; no debemos interpretar la distribución empírica atómica como una densidad continua ni afirmar que su KL respecto a una gaussiana es finita. La motivación poblacional es minimizar $E_p[-\ln q_\theta(X)]$ si existe; coincide con minimizar KL cuando las entropías están bien definidas.

Para clasificación condicional con etiquetas Y y atributos X, la pérdida esperada es $E_X H(p(Y\mid X),q(Y\mid X))$. Separando H y KL por cada X se prueba que el mínimo poblacional sobre predicciones sin restricciones se alcanza en $q=p(Y\mid X)$ casi seguramente. Esto se denomina propiedad estrictamente propia de la pérdida logarítmica. La exactitud de clasificación solo utiliza la etiqueta de mayor probabilidad; ignora si el modelo anunció 0.51 o 0.999. La entropía cruzada sí penaliza la confianza errónea. Una red muy expresiva puede minimizar la pérdida de entrenamiento sin calibrar bien en datos nuevos; necesitamos validación independiente.

**Ejemplo 6.** En 100 ensayos se observan 80 éxitos. Un modelo Bernoulli con q=0.8 obtiene una pérdida promedio $-0.8\ln0.8-0.2\ln0.2=0.5004$. Con q=0.99, la exactitud al decidir siempre éxito permanece en 80 %, pero la pérdida aumenta a 0.9291. El segundo modelo subestima de manera extrema el evento minoritario.

## 7. Clasificación binaria y multiclase desde los logits

Para una observación con etiqueta $y\in\{0,1\}$, la pérdida binaria es $\ell=-y\ln q-(1-y)\ln(1-q)$. Tomamos $q=\sigma(z)=1/(1+e^{-z})$. Reescribiendo obtenemos

$$\ell(z,y)=\ln(1+e^z)-yz,\qquad \frac{\partial\ell}{\partial z}=\sigma(z)-y.$$

La segunda derivada es $q(1-q)\geq0$; la pérdida es convexa en el logit, no necesariamente en todos los parámetros de una red profunda. En código usamos `np.logaddexp(0,z)-y*z` para evitar desbordamiento en la exponencial; para casos extremos puede preferirse `np.logaddexp(0,(1-2*y)*z)` con etiquetas binarias. Para K clases, $q_j=e^{z_j}/\sum_k e^{z_k}$. Con etiqueta one-hot $y_j$, $\ell=\operatorname{logsumexp}(z)-\sum_j y_j z_j$. La derivada es $q_j-y_j$. El Hessiano es $\mathrm{diag}(q)-qq^T$, una covarianza positiva semidefinida. Restar el máximo de los logits no cambia q y estabiliza la exponencial.

**Ejemplo 7.** Para logits (2,0,-1), las probabilidades son aproximadamente (0.8438,0.1142,0.0420). Si la etiqueta real es la primera, la pérdida es 0.16985 y el gradiente es (-0.1562,0.1142,0.0420). Si es la tercera, la pérdida es 3.16985; la predicción errónea y segura debe corregirse con más intensidad. La suma del gradiente es cero, consecuencia de la invariancia a desplazamientos comunes en los logits.

![Pérdida logarítmica y gradiente](figuras/03-perdida.png)

## 8. Entropía diferencial y cambios de unidades

Para densidades continuas se define $h(X)=-\int p(x)\ln p(x)dx$, cuando la integral existe. Esta cantidad puede ser negativa. Una uniforme en [0,a] tiene $h(X)=\ln a$: si a=0.1, es -2.3026 nats en esa coordenada. No contradice H discreta. Al cuantizar X en intervalos de ancho $\Delta$, bajo regularidad suficiente $p_i\approx p(x_i)\Delta$, por lo que

$$H(X_\Delta)\approx h(X)-\ln\Delta.$$

La entropía discreta crece al refinar la medición. Para $Y=aX+b$ con $a\ne0$, el Jacobiano de la densidad da $h(Y)=h(X)+\ln|a|$. Para un vector transformado linealmente por A invertible, se suma $\ln|\det A|$. Así, cambiar de m a cm añade $\ln100$ a la entropía diferencial unidimensional, pero no aumenta la información física. KL entre dos densidades transformadas conjuntamente es invariante: los Jacobianos se cancelan en el cociente y se compensan en la integración. Esta propiedad también se aplica a información mutua bajo transformaciones invertibles separadas. En física conviene fijar unidades de referencia al comparar entropías diferenciales.

**Ejemplo 8.** Para una normal unidimensional, $-\ln p(X)=\ln(\sqrt{2\pi}\sigma)+(X-\mu)^2/(2\sigma^2)$. Al tomar esperanza queda $h=\frac12\ln(2\pi e\sigma^2)$. En d dimensiones, si $\Sigma$ es definida positiva, el término cuadrático medio es d: $E[(X-\mu)^T\Sigma^{-1}(X-\mu)]=\operatorname{tr}(\Sigma^{-1}\Sigma)=d$. Resulta $h=\frac12\ln((2\pi e)^d\det\Sigma)$. Una gaussiana singular no tiene densidad respecto al volumen d-dimensional.

![Cuantización y entropía diferencial](figuras/04-cuantizacion.png)

## 9. Información mutua

Definimos la información mutua como la divergencia entre una conjunta y el producto de sus marginales:

$$I(X;Y)=D_{KL}(p_{XY}\Vert p_Xp_Y).$$

Expandiendo el logaritmo de un cociente y sumando sobre las marginales, para variables discretas finitas resulta $I=H(X)+H(Y)-H(X,Y)=H(X)-H(X\mid Y)$. Es simétrica y no negativa, y se anula exactamente cuando X e Y son independientes. Como la entropía condicional discreta es no negativa, $I\leq\min(H(X),H(Y))$. La última cota no debe trasladarse sin cambios a entropías diferenciales, que pueden ser negativas; el resultado de KL no negativa sí se mantiene. La información mutua es una propiedad de la distribución conjunta, no evidencia por sí sola de causalidad.

**Ejemplo 9.** En el canal del ejemplo 4, $I=1-H_b(0.1)/\ln2=0.5310$ bits. Si el error es 0.5, salida y entrada son independientes y I=0. Si el error es 1, Y es el complemento exacto de X: pese a que siempre se altera el bit, se conserva un bit de información porque la transformación es invertible. La capacidad de un canal binario simétrico es $1-H_b(e)/\ln2$, pues la entropía de salida está acotada por 1 bit y se alcanza con entrada uniforme.

## 10. Dependencia no lineal y gaussianas correlacionadas

En una normal bivariada con correlación $\rho$ y varianzas positivas, $\det\Sigma=\sigma_x^2\sigma_y^2(1-\rho^2)$. Usando las entropías gaussianas y cancelando sus constantes:

$$I(X;Y)=-\frac12\ln(1-\rho^2),\qquad |\rho|<1.$$

En el caso gaussiano conjunto, correlación cero implica independencia. Fuera de él no es así. Toma X uniforme discreto en {-2,-1,0,1,2} y $Y=X^2$. Por simetría $E[X]=E[X^3]=0$, luego $\operatorname{Cov}(X,Y)=0$. Sin embargo Y es función de X, $H(Y\mid X)=0$, y $I(X;Y)=H(Y)$ con probabilidades (0.2,0.4,0.4), aproximadamente 1.5219 bits. Para X continuo y una relación determinista no trivial, la conjunta puede ser singular y la información mutua incluso infinita; la discretización o el ruido cambian la pregunta estadística.

**Ejemplo 10.** Si dos sensores gaussianos tienen $\rho=0.8$, I=0.510826 nats. Reducir el ruido y aumentar $|\rho|$ eleva la información mutua. No equivale a reducir de forma automática el error de un clasificador: depende de qué variable se intenta predecir, qué parte del ruido se comparte y qué información ya se conoce.

![Dependencia no lineal e información mutua](figuras/05-mutua.png)

## 11. Información condicional y desigualdad de procesamiento de datos

La información condicional se define como el promedio $I(X;Z\mid Y)=E_Y[D_{KL}(p_{XZ\mid Y}\Vert p_{X\mid Y}p_{Z\mid Y})]\geq0$. Para variables discretas, usando la regla de la cadena se obtiene $I(X;Y,Z)=I(X;Y)+I(X;Z\mid Y)=I(X;Z)+I(X;Y\mid Z)$. Si X, Y, Z forman una cadena de Markov $X\to Y\to Z$, entonces X y Z son condicionalmente independientes dado Y, por lo que $I(X;Z\mid Y)=0$. Sustituyendo, $I(X;Y)=I(X;Z)+I(X;Y\mid Z)\geq I(X;Z)$. Así ningún procesamiento determinista o aleatorio que solo dependa de Y puede crear información nueva sobre X. Puede facilitar el acceso a esa información para un algoritmo limitado o reducir ruido irrelevante, pero no aumentarla en sentido de Shannon. Si añadimos otra observación independiente o conocimiento externo, cambia el sistema de variables y la cota original deja de ser aplicable tal cual.

**Ejemplo 11.** Una señal binaria pasa por dos canales independientes con errores 0.1 y 0.2. El error equivalente es $0.1(0.8)+0.9(0.2)=0.26$. La información baja de 0.5310 bits tras el primer canal a $1-H_b(0.26)/\ln 2\approx0.1733$ bits. Un filtro de señales no puede recuperar información que el sensor nunca registró. La reconstrucción puede utilizar priors externos, pero entonces las estimaciones dependen de esos supuestos.

## 12. Estimación de información a partir de datos

En una muestra finita, sustituir p por las frecuencias relativas produce un estimador de sustitución (plug-in). Es útil y sencillo, pero la concavidad de H implica $E[H(\hat p)]\leq H(p)$; el sesgo puede ser considerable cuando hay muchos estados y pocos registros. La expansión de Taylor para K categorías de probabilidad estrictamente positiva, con K fijo y n grande, da un sesgo de primer orden $-(K-1)/(2n)$ nats. En efecto, el término cuadrático medio es $-\tfrac12\sum_i \operatorname{Var}(\hat p_i)/p_i=-(K-1)/(2n)$; la corrección Miller–Madow suma esa cantidad positiva. No resuelve automáticamente el problema de estados raros o desconocidos. Para MI el sesgo de las tablas conjuntas puede producir una asociación aparente incluso con variables independientes.

En variables continuas la discretización introduce dependencia del tamaño y ubicación de los bins. Un estimador por vecinos cercanos o densidades tiene otras hipótesis y parámetros; no existe un estimador universal exacto para muestras arbitrarias. En un experimento con etiquetas de condición hídrica y características acústicas, el cálculo de MI para seleccionar atributos debe hacerse en entrenamiento. Una permutación de etiquetas puede estimar una distribución nula si existe intercambiabilidad; con ventanas de una misma planta, permutar ventanas individuales no es válido cuando las etiquetas fueron asignadas por planta. Debemos respetar unidades experimentales y evitar fugas de información. Una asociación elevada puede deberse a ruido ambiental o a diferencias entre instrumentos, no al fenómeno investigado.

## 13. Máxima entropía y distribuciones exponenciales

Dados estados discretos i y restricciones de momentos $\sum_i p_i T_j(i)=m_j$, buscamos la distribución más entrópica compatible. Introducimos multiplicadores $\lambda_j$ y un multiplicador de normalización. La condición estacionaria interior es $-\ln p_i-1-\alpha-\sum_j\lambda_j T_j(i)=0$. Entonces

$$q_i=\frac{\exp(-\sum_j\lambda_j T_j(i))}{Z(\lambda)},\qquad Z=\sum_i\exp(-\sum_j\lambda_j T_j(i)).$$

No basta con encontrar una estacionaria: para cualquier p factible con los mismos momentos, $-\sum_i p_i\ln q_i=\ln Z+\sum_j\lambda_jm_j=H(q)$. Por Gibbs, $D(p\Vert q)=H(q)-H(p)\geq0$. Así q es el único máximo cuando existe y es factible. Si las restricciones fuerzan la frontera, los multiplicadores pueden no ser finitos. En un continuo, con medida de referencia especificada, el mismo razonamiento puede aplicarse si existe la normalización y las integrales pertinentes. La familia exponencial surge del principio de máxima entropía, pero este principio depende de qué restricciones y referencia se eligen.

**Ejemplo 12.** Entre densidades de soporte positivo con media m, la exponencial $q(x)=m^{-1}e^{-x/m}$ tiene $-E_p\ln q=\ln m+1$ para cualquier p con esa media. Por KL, $h(p)\leq1+\ln m=h(q)$. Entre densidades reales con media μ y varianza σ² fijas, la misma prueba usando la log-densidad cuadrática de la gaussiana da $h(p)\leq\frac12\ln(2\pi e\sigma^2)$. No significa que cualquier ruido real sea gaussiano; solo identifica el máximo para las restricciones elegidas.

## 14. Entropía de Gibbs y ensamble canónico

Conectamos con física estadística. Para microestados discretos i de energía $E_i$, la entropía de Gibbs es $S=-k_B\sum_i p_i\ln p_i=k_B H(p)$. El factor de Boltzmann $k_B$ convierte una cantidad adimensional en J/K. Si hay $\Omega$ microestados equiprobables, $S=k_B\ln\Omega$ (Boltzmann). No debe confundirse la entropía de un histograma arbitrario de un sensor con la entropía termodinámica del sistema. En el ensamble canónico (sistema en equilibrio térmico débilmente acoplado a un baño), fijamos la energía media y obtenemos

$$p_i=\frac{e^{-\beta E_i}}{Z},\qquad Z=\sum_i e^{-\beta E_i},\qquad \beta=\frac1{k_BT}.$$

Con niveles degenerados, la probabilidad de un nivel de energía es $g_i e^{-\beta E_i}/Z$ si $g_i$ cuenta microestados. Al derivar $\ln Z$ respecto a β, obtenemos $U=-\partial_\beta\ln Z$; derivando nuevamente, $\partial_\beta^2\ln Z=\langle E^2\rangle-U^2$. La entropía es $S/k_B=\ln Z+\beta U$. La energía libre de Helmholtz es $F=-k_BT\ln Z$. Para cualquier distribución q sobre los mismos microestados y T positiva, $F[q]=\langle E\rangle_q-TS[q]$ satisface

$$F[q]-F[p]=k_BT D_{KL}(q\Vert p)\geq0.$$

Esta identidad se prueba sustituyendo $\ln p_i=-\beta E_i-\ln Z$ y agrupando. Equilibrio es el mínimo de energía libre bajo estas hipótesis, no el mínimo de energía interna a cualquier temperatura. La capacidad calorífica canónica para espectro independiente de T es $C=\partial U/\partial T=\operatorname{Var}(E)/(k_BT^2)\geq0$.

**Ejemplo 13.** Dos niveles no degenerados, 0 y ε. Usamos $b=\beta\epsilon$. La ocupación excitada es $p_1=1/(1+e^b)$, $U/\epsilon=p_1$, $S/k_B=\ln(1+e^{-b})+bp_1$, $C/k_B=b^2p_1(1-p_1)$. A $b=1$, $p_1=0.26894$, $S/k_B=0.58220$, $C/k_B=0.19661$. A temperaturas altas p tiende a 1/2 y S a $k_B\ln2$; a bajas temperaturas el estado fundamental domina y S tiende a cero (si es único). La capacidad calorífica presenta un máximo intermedio (anomalía de Schottky). El laboratorio expresa T en unidades de ε/$k_B$ para evitar mezclar escalas.

![Ocupación, entropía y capacidad calorífica](figuras/06-canonico.png)

## 15. Información y diseño de mediciones

En inferencia bayesiana, si Θ es el parámetro aleatorio y D los datos futuros, la información esperada de un experimento es $I(\Theta;D)=E_D[D_{KL}(p(\theta\mid D)\Vert p(\theta))]$. La igualdad se obtiene expandiendo $p(\theta,D)=p(D)p(\theta\mid D)$. Es una expectativa antes de observar los datos, no un KL calculado a partir de una única realización. Permite comparar configuraciones de un sensor cuando existe un modelo probabilístico de los resultados.

En un modelo lineal gaussiano escalar $Y=a\Theta+\varepsilon$, $\Theta\sim N(0,s^2)$, $\varepsilon\sim N(0,r^2)$ independiente, el marginal de Y tiene varianza $a^2s^2+r^2$ y su condicional varianza $r^2$. Por diferencia de entropías, $I=\frac12\ln(1+a^2s^2/r^2)$. La expresión conecta la relación señal-ruido con la reducción de incertidumbre. Para un vector y=Aθ+ε con covarianzas definidas positivas S y R, generalizamos a $I=\frac12\ln\det(I+R^{-1/2}ASA^TR^{-1/2})$. Medir en direcciones nuevas puede ser mejor que replicar una sola dirección, incluso con el mismo número de lecturas; la matriz debe representar también la correlación del ruido.

**Ejemplo 14.** Dos parámetros independientes de varianza unitaria y ruido unitario. Diseño A mide dos veces θ₁; diseño B mide θ₁ y θ₂. Las matrices de precisión posterior son diag(3,1) y diag(2,2). La información es $\tfrac12\ln3=0.5493$ y $\ln2=0.6931$ nats respectivamente. Si el objetivo era exclusivamente θ₁, el criterio de utilidad sería diferente. La elección del diseño requiere especificar qué incertidumbre deseamos reducir.

## 16. KL gaussiana, orientación y geometría local

Para p=N(μ₁,σ₁²), q=N(μ₂,σ₂²), integrando el cociente de log-densidades bajo p:

$$D(p\Vert q)=\ln\frac{\sigma_2}{\sigma_1}+\frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}-\frac12.$$

Para un modelo regular $p_\theta$, el desarrollo local de $D(p_\theta\Vert p_{\theta+\delta})$ alrededor de δ=0 tiene término constante cero y gradiente cero porque el score tiene esperanza cero. Su Hessiano es la información de Fisher $I(\theta)=-E_\theta\nabla_\theta^2\ln p_\theta$ (clase 17). Bajo diferenciación bajo la integral y regularidad suficiente, $D=\tfrac12\delta^T I(\theta)\delta+o(\|\delta\|^2)$. Esto no convierte KL en métrica global: solo describe la geometría infinitesimal. La información de Fisher debe ser no singular para definir una métrica local estricta; problemas no identificables pueden tener direcciones nulas.

Cuando p es una mezcla bimodal y q una sola gaussiana, minimizar $D(p\Vert q)$ penaliza no cubrir masa de p. La esperanza de la log-densidad de q implica que el óptimo iguala media y varianza de p. Minimizar $D(q\Vert p)$ penaliza asignar masa donde p es pequeña y puede seleccionar uno de los modos, según separación y familia. No es una regla absoluta: depende del modelo. El laboratorio E utiliza una mezcla simétrica de gaussianas y cuadratura para comparar ambos objetivos; múltiples inicializaciones son esenciales porque el objetivo inverso puede ser no convexo.

![Aproximaciones gaussianas con ambas orientaciones de KL](figuras/07-orientacion.png)

## 17. Introducción a la inferencia variacional y ELBO

La clase 19 aproximó posteriores con MCMC. Una alternativa es escoger una familia tratable $q_\phi(z)$ y buscar el miembro más cercano a la posterior $p(z\mid x)$. Para $p(x)>0$, la identidad exacta es

$$\begin{aligned}D_{KL}(q_\phi\Vert p(z\mid x))&=E_q[\ln q_\phi(z)-\ln p(x,z)+\ln p(x)]\\&=\ln p(x)-\mathcal L(\phi).\end{aligned}$$

Aquí $\mathcal L=E_q[\ln p(x,z)-\ln q_\phi(z)]$ es la cota inferior de la evidencia (ELBO). Como KL es no negativa, $\mathcal L\leq\ln p(x)$. Maximizar ELBO equivale a minimizar la KL inversa si el modelo p permanece fijo. También $\mathcal L=E_q\ln p(x\mid z)-D(q\Vert p(z))$. La primera parte favorece explicación de datos; la segunda penaliza alejamiento del prior. La brecha cuantifica error de aproximación, no error de medición. La optimización puede introducir otro error si no alcanza el máximo disponible. En familias no suficientemente expresivas la posterior verdadera queda fuera del conjunto permitido.

**Ejemplo 15.** Sean $z\sim N(0,1)$ y $x\mid z\sim N(z,1)$; observamos x=2. La posterior exacta es N(1,0.5) (varianza 0.5). La evidencia es N(0,2) evaluada en 2, con logaritmo $-\tfrac12\ln(4\pi)-1$. Si q=N(0,1), KL hacia posterior es $-\tfrac12\ln2+2-0.5\approx1.1534$. Así la ELBO queda a 1.1534 nats del log de evidencia. Si q coincide con la posterior, la brecha es cero. La inferencia variacional avanzada, reparametrización y modelos VAE se desarrollarán después.

## 18. Aproximación de campo medio

En dos dimensiones, una posterior normal correlacionada puede aproximarse por una normal con covarianza diagonal (campo medio). Si p=N(m,Σ), sea Λ=Σ⁻¹. Para q=N(μ,D) con D diagonal positiva, KL inversa es

$$\frac12[\operatorname{tr}(\Lambda D)+(\mu-m)^T\Lambda(\mu-m)-d+\ln\det\Sigma-\ln\det D].$$

El mínimo respecto de μ es m. Respecto a la diagonal $D_{ii}=v_i$, la derivada es $(\Lambda_{ii}-1/v_i)/2$ y la segunda derivada $1/(2v_i^2)>0$. Luego $v_i=1/\Lambda_{ii}$. No es lo mismo que igualar varianzas marginales: el resultado coincide con varianzas condicionales en el modelo gaussiano. En dos dimensiones con correlación ρ, estas varianzas son las marginales multiplicadas por $1-\rho^2$. El campo medio puede subestimar incertidumbres y elimina correlaciones físicas relevantes; no debe interpretarse como una posterior exacta.

**Ejemplo 16.** Si Σ tiene unos en la diagonal y 0.9 fuera de ella, entonces D=0.19I. El área de las elipses de probabilidad de q es menor y su orientación no reproduce la conjunta. La KL óptima es $-\tfrac12\ln(1-0.9^2)\approx0.83037$ nats. El laboratorio F verifica esta solución y la identidad ELBO, incluyendo cómo cambia la brecha con ρ.

![Campo medio y elipses de incertidumbre](figuras/08-elbo.png)

## 19. Integración con Machine Learning y física experimental

Hasta aquí el curso ha establecido tres ideas unificadoras. Primero, los modelos asignan probabilidades a datos o parámetros; la verosimilitud mide compatibilidad con observaciones. Segundo, la pérdida logarítmica es una regla de puntuación propia, de modo que el entrenamiento probabilístico busca una aproximación a una distribución condicional, no solo una etiqueta. Tercero, las restricciones físicas y la incertidumbre pueden expresarse mediante modelos generativos y regularización. En el Módulo II derivaremos regresión y clasificación desde estos principios en vez de usar modelos como cajas negras.

En procesamiento de señales, medir entropía de amplitudes o energía espectral puede ayudar a caracterizar un estado. Para usar energía relativa espectral como distribución, normaliza pesos no negativos de bins: $p_k=P_k/\sum_jP_j$ si la suma es positiva. La entropía espectral mide la dispersión relativa de potencia, no la energía total ni necesariamente la entropía termodinámica. Un cambio de FFT, ventana, frecuencia de muestreo o ancho de banda altera el conjunto de bins y puede alterar los valores; fija el protocolo antes de comparar grupos. Para evaluar una característica acústica como predictor, usa particiones por unidad experimental, ajuste en entrenamiento y evaluación independiente. Una entropía baja no implica un material más ordenado sin una relación física justificada entre estados y medición. En particular no se han usado mediciones reales de plantas en esta clase.

## 20. Laboratorios y proyecto integrador

A. Sorpresa y entropía, código binario y sesgo de estimación. B. KL, entropía cruzada, logits y estabilidad. C. Entropía diferencial, cuantización y gaussiana. D. Información mutua, canales, dependencia no lineal y permutaciones. E. Ensamble canónico y orientación de KL. F. Inferencia variacional, información esperada y campo medio. Las figuras anteriores se generan en el laboratorio; puedes volver a ejecutar los cuadernos. No necesitas GPU ni PyTorch.

Proyecto: simula un detector que produce una característica continua Y condicionada a dos estados físicos X (normal/alterado). Genera al menos 40 unidades independientes, cada una con varias ventanas correlacionadas por un desplazamiento común de sensor. Compara dos características con distinta relación señal-ruido. Estima MI mediante una tabla discretizada con bordes fijados únicamente en entrenamiento, calcula la pérdida logarítmica de un predictor probabilístico sobre unidades de prueba y estudia cómo cambia al aumentar el ruido. Compara con una referencia que predice la prevalencia de entrenamiento. Reporta cómo afecta el número de bins y por qué una permutación por planta difiere de una por ventana. No interpretes el experimento como validación empírica de una planta real. Entrega código reproducible, figuras con ejes y unidades, deducción del modelo, supuestos y limitaciones. Si prefieres un sistema de equilibrio, compara el resultado de máxima entropía canónica con una distribución perturbada q y verifica la identidad de energía libre.

## 21. Formulario y errores frecuentes

| Cantidad | Expresión |
|---|---|
| Sorpresa | $-\ln p(x)$ |
| Entropía | $-E_p\ln p(X)$ |
| Entropía cruzada | $-E_p\ln q(X)$ |
| KL | $E_p\ln(p(X)/q(X))$ |
| Información mutua | $D(p_{XY}\Vert p_Xp_Y)$ |
| Entropía normal | $\tfrac12\ln((2\pi e)^d\det\Sigma)$ |
| Canónica | $p_i=e^{-\beta E_i}/Z$ |
| ELBO | $E_q\ln p(x,z)-E_q\ln q(z)$ |

No confundir: bit con nat (dividir por ln 2 para convertir nats en bits), densidad con masa de probabilidad, KL con distancia simétrica, correlación nula con independencia general, información mutua con causalidad, entropía de señal con entropía termodinámica, incertidumbre paramétrica con ruido, y ELBO con evidencia exacta. No reemplaces probabilidades cero arbitrariamente sin explicar el cambio de modelo. En cálculos de pérdida usa logits o log-probabilidades; un recorte puede alterar el valor y el gradiente. No elijas bins a partir del resultado de prueba, ni cuentes observaciones dependientes como independientes. Comprueba convergencia numérica y soporte al calcular una KL por cuadratura. Para comparar distribuciones continuas en diferentes unidades, usa una referencia común o una cantidad invariante.

## 22. Cierre del Módulo I

Hemos desarrollado las bases computacionales, álgebra lineal, cálculo, optimización y probabilidad. Repasa el curso mediante tres conexiones: el Hessiano permite estudiar curvatura de una pérdida; la covarianza determina incertidumbre y geometría; la verosimilitud y la entropía cruzada conectan los datos con la optimización. Evalúa tus conocimientos en el cuaderno de ejercicios y la evaluación sobre 20, registra tus resultados personales solo cuando los hayas obtenido. El material redactado no equivale a aprobación del módulo. El siguiente bloque es Machine Learning clásico, comenzando con regresión lineal y evaluación de predicciones. No se modifican retroactivamente tus calificaciones ni las clases anteriores.
