# Clase 44 — Autoencoders y modelos generativos

**Módulo IV · Unidad 20 · IRBIS ML.** Tiempo orientativo: 12–14 horas. Requisitos: PCA (34), inferencia variacional (20), GMM/EM (33), redes densas (36–38) y probabilidad multivariada (15). La lectura principal es Prince, capítulos 14, 15 y 17. Las deducciones y experimentos de esta clase son desarrollos didácticos complementarios.

## 0. Ruta de aprendizaje

En esta sesión distinguiremos comprimir, reconstruir, eliminar ruido, estimar densidad y generar muestras. Aunque estas actividades se parezcan en una figura, representan objetivos matemáticos diferentes. Un sistema puede reconstruir muy bien las entradas que conoce y ser incapaz de producir ejemplos realistas de manera autónoma. También puede producir observaciones plausibles sin asignar una densidad explícita a las mismas.

Primero estudiaremos la geometría de un autoencoder determinista y su relación con la descomposición espectral. Después introduciremos la incertidumbre mediante un modelo latente probabilístico. Deduciremos la cota variacional ELBO y calcularemos sus gradientes, incluyendo la reparametrización de gaussianas. Finalmente compararemos la formulación variacional con la adversarial y aplicaremos los modelos a señales físicas. Al terminar, deberías poder escribir la pérdida de un VAE sin confundir la escala del ruido, la varianza posterior y la dispersión del prior; además, deberías saber qué experimento realizar para verificar la calidad de las muestras generadas.

## 1. Modelar observaciones y aprender representaciones

Sea $x\in\mathbb R^d$ una medición. En aprendizaje supervisado se estudia $p(y\mid x)$ o una función predictiva; un modelo generativo pretende describir cómo aparecen las observaciones, por ejemplo mediante $p_\theta(x)$ o una transformación de ruido aleatorio. El objetivo no es necesariamente clasificar. En física, una señal de 32 muestras puede depender solamente de una fase, una amplitud y un parámetro de amortiguamiento. Esta estructura sugiere representar la señal usando menos coordenadas que las observaciones originales.

Hay que distinguir dimensión del espacio ambiente y dimensión intrínseca. Un conjunto de ondas de fase variable puede vivir en un espacio de 32 dimensiones y formar una curva de una sola dimensión. Esa curva puede ser cerrada, de modo que una coordenada real global continua e inyectiva no basta para describirla sin discontinuidades. Dos coordenadas, seno y coseno, son una elección natural. Una red puede aprender coordenadas diferentes, sin que cada una tenga una interpretación física independiente.

**Ejemplo 1.** Sean $x(t)=A\cos(\omega t+\phi)$, $\omega$ conocida, $A>0$ y fase variable. Expandiendo el coseno, $x(t)=a\cos(\omega t)+b\sin(\omega t)$, donde $a=A\cos\phi$, $b=-A\sin\phi$. Dos coeficientes describen todos los vectores muestreados sin ruido. Si $A$ es fija, $(a,b)$ pertenece a una circunferencia: dimensión intrínseca uno, subespacio ambiente de dimensión dos. El ruido llena parte del espacio de medición y rompe esta estructura exacta.

## 2. Autoencoder determinista y cuello de botella

Definimos un codificador $e_\phi:\mathbb R^d\to\mathbb R^k$ y un decodificador $g_\theta:\mathbb R^k\to\mathbb R^d$. La composición produce $\hat x=g_\theta(e_\phi(x))$. Entrenamos mediante

$$J(\phi,\theta)=\frac1n\sum_i\ell(x_i,g_\theta(e_\phi(x_i))).$$

Con pérdida cuadrática la red debe reconstruir las características, no las etiquetas. Si $k<d$ hablamos de un cuello de botella subcompleto. La dimensión pequeña limita la representación, pero una red con suficiente capacidad aún puede memorizar un conjunto finito. Incluso un código escalar puede indexar muchos ejemplos discretos. Por eso el error de entrenamiento no certifica la existencia de una representación física útil.

Para una MLP con dimensiones $d\to h\to k\to h\to d$, los parámetros son $h(d+1)+k(h+1)+h(k+1)+d(h+1)$, incluyendo sesgos. No confundir la compresión por observación con el tamaño del modelo: guardar el código puede ocupar poco, pero el decodificador también consume memoria. Si se desea transmitir información, importa el número de bits, la precisión y el costo de almacenar parámetros compartidos.

**Ejemplo 2.** Una red $32\to48\to2\to48\to32$ tiene $1584+98+144+1568=3394$ parámetros. Un código de dos flotantes ocupa 8 bytes en FP32 frente a 128 bytes de la entrada. La relación nominal es 16:1 sin contar pesos, metadatos ni error de reconstrucción. No se trata de compresión sin pérdida.

## 3. Autoencoder lineal: deducción de la relación con PCA

Recuperemos la matriz centrada $X_c\in\mathbb R^{n\times d}$. Usando observaciones por filas, $Z=X_c E$, $\hat X_c=ZD$, con $E\in\mathbb R^{d\times k}$ y $D\in\mathbb R^{k\times d}$. Minimizamos $\|X_c-X_cED\|_F^2$. El producto $ED$ tiene rango a lo sumo $k$, así que la reconstrucción también tiene rango a lo sumo $k$. Si $X_c=U\Sigma V^T$, el teorema de Eckart–Young proporciona la menor distancia de Frobenius entre $X_c$ y cualquier matriz de rango a lo sumo $k$. Su valor cuadrático es $\sum_{j>k}s_j^2$.

La cota se alcanza eligiendo $E=V_k$ y $D=V_k^T$, pues $X_cV_kV_k^T=U_k\Sigma_kV_k^T$. Por tanto el óptimo global del autoencoder lineal con pérdida cuadrática coincide en valor con PCA; esto no implica que el descenso de gradiente alcance el óptimo ni que cada columna aprendida sea un autovector. Si existe un sesgo, puede representar la media. El argumento usa datos centrados y no incorpora regularización ni restricciones adicionales.

**Ejemplo 3.** Con valores singulares $5,3,1,0.5$ y $k=2$, el mínimo error cuadrático total es $1^2+0.5^2=1.25$. Si hay diez observaciones, el error medio por vector vale 0.125; por entrada, 0.03125. La normalización es decisiva al comparar implementaciones.

![Espectro PCA y reconstrucción de prueba](figuras/01-pca.png)

En el laboratorio A, el error de entrenamiento por vector es 0.358372 y coincide con la suma de cuadrados de los valores singulares descartados dividida por el tamaño de entrenamiento. El MSE reservado por entrada es 0.029768. La prueba usa media y direcciones calculadas exclusivamente con el conjunto de ajuste.

## 4. No linealidad, identificabilidad y geometría

Una red no lineal puede aproximar una variedad curva mediante un mapa a coordenadas latentes. No obstante, las coordenadas no son únicas. Si $T$ es una transformación invertible en el espacio latente, $e'=T\circ e$ y $g'=g\circ T^{-1}$ producen exactamente la misma reconstrucción. Para el autoencoder lineal, basta una matriz invertible $R$: $E'=ER$ y $D'=R^{-1}D$. No solo las rotaciones, sino también escalas y cizallamientos pueden dejar inalterada la composición.

La distancia euclídea en el espacio aprendido puede carecer de significado físico. Localmente la transformación del decodificador induce una métrica $G(z)=J_g(z)^TJ_g(z)$, porque $\|g(z+\delta)-g(z)\|^2\approx\delta^TG(z)\delta$. Una distancia pequeña en coordenadas latentes puede provocar un gran cambio en las observaciones cuando el Jacobiano tiene valores singulares elevados. Para interpolar, hay que verificar las observaciones reconstruidas y sus magnitudes físicas, no solamente dibujar la trayectoria de los códigos.

**Ejemplo 4.** Si $z=(2,1)$, $R=\operatorname{diag}(10,0.1)$, el nuevo código es $(20,0.1)$. Aplicando la inversa antes del decodificador recuperamos exactamente la salida. Ninguna magnitud del código, por sí sola, demuestra que se haya aprendido una variable física calibrada.

## 5. Denoising autoencoder: derivación del estimador óptimo

Introducimos una corrupción $\tilde x\sim c(\tilde x\mid x)$ y entrenamos $f(\tilde x)$ para recuperar $x$. La pérdida esperada es $E\|X-f(\widetilde X)\|^2$. Condicionemos sobre $\widetilde X=u$ y definamos $m(u)=E[X\mid\widetilde X=u]$. Expandiendo $X-f=(X-m)+(m-f)$, el término cruzado tiene esperanza cero dado $u$. Entonces

$$E[\|X-f(u)\|^2\mid u]=\operatorname{tr}\operatorname{Cov}(X\mid u)+\|m(u)-f(u)\|^2.$$

El segundo término se minimiza en cero: $f^*(u)=E[X\mid\widetilde X=u]$. Esta es una afirmación poblacional para pérdida cuadrática y capacidad suficiente. La media condicional puede mezclar soluciones incompatibles si la distribución posterior es multimodal; una reconstrucción suavizada no necesariamente representa un estado físicamente posible.

**Ejemplo 5.** Si $X\sim N(0,4)$, $\tilde X=X+\epsilon$ y $\epsilon\sim N(0,1)$ independiente, completar el cuadrado da $E[X\mid\tilde x]=4\tilde x/5$, varianza posterior $4/5$. Una lectura de 5 se contrae hacia 4. Este efecto es consecuencia del prior, no de un filtro arbitrario.

![Eliminación de ruido y comparación con referencia bayesiana](figuras/02-denoising.png)

En B, el ruido isotrópico de desviación 0.5 produce MSE 0.25336. La proyección de rango dos lo reduce a 0.01128; la referencia gaussiana que conoce los modos y varianzas verdaderos obtiene 0.00993. Esta última dispone de información privilegiada. Si un evento de interés estuviera fuera del subespacio aprendido, podría desaparecer junto con el ruido. Por eso es necesario comprobar sensibilidad frente a pulsos débiles, no solamente error promedio.

## 6. Del autoencoder a un modelo latente probabilístico

Un AE ordinario no define por sí mismo una distribución de códigos para generar muestras. Si tomamos $z\sim N(0,I)$ arbitrariamente, podemos caer en regiones nunca visitadas durante el entrenamiento. Para definir un modelo generativo, especificamos un prior $p(z)$ y una likelihood $p_\theta(x\mid z)$. La distribución marginal se obtiene integrando las variables no observadas:

$$p_\theta(x,z)=p(z)p_\theta(x\mid z),\qquad p_\theta(x)=\int p(z)p_\theta(x\mid z)\,dz.$$

El modelo generativo es el par prior y decodificador probabilístico. El encoder variacional ayuda a entrenarlo, pero no es necesario cuando se generan nuevas muestras desde el prior. Esto diferencia la generación incondicional de la reconstrucción de una observación conocida. En GMM el latente era discreto y la marginal era una suma; ahora $z$ suele ser continuo.

**Ejemplo 6.** Sea $z\sim N(0,1)$ y $x\mid z\sim N(2z,0.25)$. Escribimos $x=2z+\epsilon$ con $\epsilon\sim N(0,0.25)$ independiente. Entonces $x\sim N(0,4.25)$. La marginal contiene incertidumbre tanto por variabilidad latente como por ruido condicional. Un decodificador no lineal produce generalmente una marginal que no es gaussiana.

## 7. Posterior exacto y problema de inferencia

Aplicamos Bayes: $p_\theta(z\mid x)=p(z)p_\theta(x\mid z)/p_\theta(x)$. El denominador involucra una integral de dimensión $k$. Aunque evaluar la densidad condicional para un valor de $z$ sea sencillo, integrar una red no lineal puede resultar costoso. La inferencia variacional propone una familia tratable $q_\phi(z\mid x)$ que aproxima el posterior. El encoder produce parámetros de esa familia, y no solamente una coordenada.

En el caso lineal gaussiano, $x=Wz+\mu+\epsilon$ con $\epsilon\sim N(0,\sigma_x^2I)$, la logdensidad posterior es, salvo constantes,

$$-\tfrac12z^T(I+W^TW/\sigma_x^2)z+z^TW^T(x-\mu)/\sigma_x^2.$$

Completando cuadrados, la covarianza posterior es $C=(I+W^TW/\sigma_x^2)^{-1}$ y la media $m=CW^T(x-\mu)/\sigma_x^2$. Recuperamos el caso PPCA de la clase 34. La generalización no lineal pierde generalmente esta solución cerrada.

**Ejemplo 7.** Para $w=1.7$, $\sigma_x=0.6$ y $x=1.2$, el posterior escalar tiene varianza $0.36/(2.89+0.36)=0.110769$ y media $1.7(1.2)/3.25=0.627692$. La distribución previa estaba centrada en cero; la observación aporta información y reduce la incertidumbre posterior.

## 8. ELBO: derivación por Jensen y por KL

Supongamos que $q$ tiene soporte adecuado y que las esperanzas son finitas. Insertando $q$ en la integral marginal y aplicando la concavidad del logaritmo:

$$\log p_\theta(x)=\log E_q\left[\frac{p_\theta(x,z)}{q(z\mid x)}\right]\ge E_q[\log p_\theta(x,z)-\log q(z\mid x)].$$

La expresión de la derecha es la cota inferior de evidencia, ELBO, denotada $\mathcal L(\theta,\phi;x)$. Al factorizar la conjunta:

$$\boxed{\mathcal L=E_{q_\phi}[\log p_\theta(x\mid z)]-D_{KL}(q_\phi(z\mid x)\Vert p(z)).}$$

Existe una segunda deducción que revela cuándo la cota es exacta. Por definición de KL,

$$D_{KL}(q\Vert p_\theta(z\mid x))=E_q[\log q-\log p_\theta(x,z)+\log p_\theta(x)].$$

Reordenando:

$$\boxed{\log p_\theta(x)=\mathcal L+D_{KL}(q\Vert p_\theta(z\mid x)).}$$

La divergencia es no negativa y se anula cuando $q$ coincide con el posterior casi en todas partes. Por ello maximizar ELBO busca aumentar la evidencia y reducir la brecha variacional, pero no asegura maximizar exactamente la evidencia si la familia es restrictiva. Esta identidad es la misma estructura que analizamos en EM; en VAE la inferencia se amortiza a través de una red compartida.

![ELBO analítico en función de media y varianza](figuras/03-elbo.png)

**Ejemplo 8.** En el modelo anterior, $\log p(x)=-1.7298045$. Si elegimos $q=N(0,1)$, ELBO vale -6.4220018 y la brecha es 4.6921973 nats. Al sustituir la media y varianza posteriores exactas, la cota coincide con la evidencia. El laboratorio C comprueba esta identidad en una malla bidimensional.

## 9. Arquitectura variacional e inferencia amortizada

Usualmente $q_\phi(z\mid x)=N(\mu_\phi(x),\operatorname{diag}(\sigma_\phi^2(x)))$. El encoder calcula un vector de medias y otro de logvarianzas $\ell=\log\sigma^2$. El decodificador produce parámetros de la likelihood. Para una salida gaussiana de varianza fija, basta una media de dimensión $d$. Si la incertidumbre de observación es heteroscedástica, debe predecirse una varianza positiva y conservarse el término logarítmico correspondiente.

A diferencia de una optimización variacional independiente para cada observación, la inferencia amortizada reutiliza el encoder. Reduce el costo de inferencia, aunque introduce un posible error adicional por capacidad limitada de la red. Si el posterior verdadero tiene correlaciones, la familia diagonal no las expresa; si presenta varios modos, una sola gaussiana puede ignorar alguno. La exactitud del encoder y la calidad del generador son cuestiones relacionadas pero distintas.

**Ejemplo 9.** Con $d=32$, $h=48$, $k=2$, el encoder variacional termina en cuatro números: dos medias y dos logvarianzas. En comparación con el AE de ejemplo 2, la última capa del encoder aumenta de 98 a 196 parámetros. La salida de la red generativa tiene 32 medias. El prior contiene dos coordenadas estándar; no confundirlas con los cuatro parámetros de la distribución posterior.

## 10. KL gaussiana: deducción cerrada

Sea $q=N(\mu,\operatorname{diag}(\sigma^2))$ y $p=N(0,I)$. Desarrollamos las dos logdensidades y tomamos la esperanza bajo $q$. Para cada dimensión, $E[(z_j-\mu_j)^2/\sigma_j^2]=1$ y $E[z_j^2]=\mu_j^2+\sigma_j^2$. Por tanto,

$$\boxed{D_{KL}(q\Vert p)=\frac12\sum_j(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2).}$$

Usando $\ell_j=\log\sigma_j^2$,

$$\partial K/\partial\mu_j=\mu_j,\qquad \partial K/\partial\ell_j=\tfrac12(e^{\ell_j}-1).$$

La penalización es mínima cuando $\mu=0$ y $\ell=0$. No obliga a cada código a ser cero, sino que penaliza apartarse de la distribución previa. La KL de cada posterior y el ajuste de la distribución latente agregada al prior son propiedades diferentes: promediar las KL incluye también información sobre las observaciones.

**Ejemplo 10.** Con $\mu=1$, $\sigma^2=0.25$, KL = $(1+0.25-1-\log 0.25)/2=0.818147$ nats. Su derivada respecto a la media es 1 y respecto a logvarianza es -0.375. Aumentar ligeramente la logvarianza reduce la penalización localmente; la pérdida de reconstrucción puede empujar en otra dirección.

## 11. Reparametrización y diferenciación

La muestra $z\sim q_\phi$ depende de parámetros entrenables. Para derivar la esperanza de forma práctica, escribimos

$$\boxed{z=\mu_\phi(x)+\exp(\ell_\phi(x)/2)\odot\epsilon,\quad \epsilon\sim N(0,I).}$$

La fuente de aleatoriedad ya no depende de $\phi$. Para una pérdida diferenciable $r(z)$, el gradiente por la ruta de la muestra es $\partial r/\partial\mu=\nabla_zr$ y $\partial r/\partial\ell=\frac12\nabla_zr\odot\exp(\ell/2)\odot\epsilon$. Debe sumarse el gradiente analítico de KL. Bajo condiciones que permiten intercambiar derivación e integración, el promedio de muestras estima el gradiente de la esperanza. No se debe volver a muestrear el ruido en cada evaluación de una diferencia finita: se estaría comparando ruido aleatorio además de la perturbación del parámetro.

**Ejemplo 11.** Si $\mu=0.7$, $\ell=-0.6$, $\epsilon=1$, $z=1.440818$. Con objetivo $a=1.2$ y $r=(z-a)^2/2$, el gradiente de reconstrucción respecto a $\mu$ es 0.240818 y respecto a $\ell$ vale $0.5(0.240818)(0.740818)\approx0.08920$. A ambos se añaden los términos KL si estamos minimizando la pérdida variacional.

![Error Monte Carlo de la estimación de gradiente](figuras/04-reparam.png)

El laboratorio D compara ambas derivadas con diferencias finitas usando 80 000 muestras fijas. El error relativo es $3.83\times10^{-11}$. La curva de error Monte Carlo de una sola realización no tiene por qué disminuir monótonamente; la escala $1/\sqrt M$ describe el comportamiento típico bajo varianza finita.

## 12. Likelihood, unidades y función objetivo del VAE

Para $p_\theta(x\mid z)=N(g_\theta(z),\sigma_x^2I_d)$, la logdensidad negativa es

$$-\log p_\theta(x\mid z)=\frac{\|x-g_\theta(z)\|^2}{2\sigma_x^2}+\frac d2\log(2\pi\sigma_x^2).$$

Minimizamos la negativa de ELBO. Con escala fija, podemos omitir la constante para actualizar parámetros, pero debemos conservarla para reportar una cota de logdensidad comparable. Sumar la pérdida de reconstrucción por características y la KL por dimensiones latentes, y luego promediar por observación, mantiene esta formulación. Usar MSE por entrada junto a KL por vector sin corregir factores modifica el objetivo. Si la likelihood es Bernoulli, adecuada para variables binarias, la reconstrucción usa BCE; una intensidad continua normalizada entre cero y uno no es automáticamente una variable Bernoulli.

**Ejemplo 12.** Con 32 características, MSE por entrada 0.01 y $\sigma_x=0.2$, la suma de errores por vector es 0.32, y el término cuadrático negativo de loglikelihood es $0.32/0.08=4$ nats. Añadiendo KL = 2, la pérdida sin constante vale 6. Usar 0.01 + 2 no es la misma función objetivo.

## 13. Compromiso reconstrucción–regularización y colapso posterior

Una modificación frecuente es $J_\beta=E_q[-\log p_\theta(x\mid z)]+\beta D_{KL}(q\Vert p)$. Con $\beta=1$ recuperamos negativa de ELBO; otros valores cambian el compromiso. Para $\beta>1$ la penalización adicional conserva una cota inferior al maximizar la versión negativa, aunque no es el ELBO estándar. Para $\beta<1$ no hay garantía general de que la expresión sea una cota inferior de evidencia. No confundir $\beta$ con la varianza de ruido: ambos alteran el peso relativo, pero una likelihood con escala diferente representa otro modelo probabilístico.

Si un decodificador potente ignora $z$, el encoder puede producir $q=p$ y KL cero. Este colapso posterior no significa que la inferencia sea exitosa para aprender una representación útil. Conviene registrar KL por dimensión, reconstrucción, sensibilidad del decodificador ante cambios de $z$ y muestras del prior. Un código con varianza posterior baja tampoco garantiza identificabilidad física. El diseño del prior, la capacidad y el conjunto experimental influyen en las coordenadas que aparecen.

**Ejemplo 13.** Supongamos dos soluciones con pares (reconstrucción, KL) iguales a (1,4) y (2,1). A $\beta=1$ los objetivos son 5 y 3; a $\beta=0.1$ son 1.4 y 2.1. La preferencia cambia, pese a utilizar los mismos datos. No existe una elección universal de beta basada únicamente en el nombre del modelo.

## 14. Generación, reconstrucción e interpolación

En reconstrucción se obtiene $z$ del posterior aproximado correspondiente a $x$ (o se usa su media para una reconstrucción determinista). Para generar, se toma $z\sim p(z)$ y después $x\sim p_\theta(x\mid z)$. El valor $g_\theta(z)$ es solo la media de la likelihood gaussiana. Si queremos muestras del modelo completo, hay que añadir el ruido condicional de la escala especificada. La interpolación lineal entre dos códigos no equivale a muestrear el prior y puede atravesar regiones poco representadas.

En un sistema físico debemos evaluar conservación de energía, relaciones de simetría, espectro, distribuciones marginales y cobertura de estados, según corresponda. Las muestras sintéticas pueden ser útiles en pruebas de software o análisis de hipótesis, pero no constituyen nuevas mediciones independientes. El modelo puede reproducir sesgos del conjunto de entrenamiento. Una pérdida baja no garantiza que las colas de una distribución, los eventos raros o la fase de una señal se representen correctamente.

## 15. GAN: juego adversarial y discriminador óptimo

Una GAN aprende un generador $G_\theta(z)$ que transforma ruido en datos y un discriminador $D_\psi(x)\in(0,1)$ que estima la probabilidad de que una observación proceda de datos reales bajo proporciones iguales. El juego minimax original es

$$\min_G\max_D V(D,G)=E_{p_d}\log D(x)+E_{p_g}\log(1-D(x)).$$

Con generador fijo y densidades respecto a una medida común, podemos maximizar punto a punto. Derivando $p_d\log D+p_g\log(1-D)$ obtenemos $p_d/D-p_g/(1-D)=0$. La segunda derivada es negativa si las densidades son positivas. Así,

$$\boxed{D^*(x)=\frac{p_d(x)}{p_d(x)+p_g(x)}.}$$

En regiones con solo una distribución, el óptimo se alcanza en el límite correspondiente de cero o uno. Si ambas son nulas, el valor no afecta la función. Sustituyendo y definiendo $m=(p_d+p_g)/2$,

$$V(D^*,G)=-\log4+D_{KL}(p_d\Vert m)+D_{KL}(p_g\Vert m)=-\log4+2D_{JS}(p_d,p_g).$$

El mínimo ideal se alcanza cuando las distribuciones coinciden. Esto supone discriminador óptimo y capacidad suficiente, no un resultado de convergencia del entrenamiento alternado. Con un discriminador que rechaza fácilmente las muestras del generador, la pérdida saturante puede proporcionar gradientes débiles. La variante no saturante minimiza $-E_z\log D(G(z))$, conservando el equilibrio deseado pero cambiando los gradientes durante el entrenamiento.

**Ejemplo 14.** Para un estado con $p_d=0.25$, $p_g=1$, $D^*=0.2$. Para otro estado con $p_d=0.25$, $p_g=0$, $D^*=1$. Un generador que produce exclusivamente el primer estado puede generar ejemplos individualmente válidos pero ignora tres cuartas partes de los estados posibles.

![Distribuciones discretas y divergencia Jensen–Shannon](figuras/05-gan.png)

El laboratorio E verifica exactamente la identidad minimax y obtiene JS 0 para cobertura perfecta, 0.380396 nats para un único modo y 0.215762 para dos modos. Es un experimento de distribuciones discretas prescritas, no entrenamiento de una GAN neuronal.

## 16. Evaluar modelos generativos y anomalías

Una GAN estándar no proporciona necesariamente una densidad evaluable; un VAE proporciona una cota de logdensidad, no la evidencia exacta en general. La calidad visual es distinta de la diversidad. Evaluar solo un promedio puede ocultar que un modelo reproduce siempre un estado frecuente. Comparar momentos, histogramas y propiedades físicas, usando datos reservados independientes, permite detectar algunos fallos. Métricas de distancias en representaciones requieren justificar la representación; una métrica entrenada para imágenes naturales no necesariamente mide fidelidad de un espectro físico.

Un autoencoder también puede detectar anomalías por error de reconstrucción. Debe calibrarse el umbral en datos normales reservados, estimar falsos positivos y probar anomalías relevantes. Una anomalía que viva sobre el subespacio aprendido puede reconstruirse bien. La densidad bajo un modelo generativo tampoco es una garantía de que una observación pertenezca a la población física de interés. La rareza depende del modelo y las coordenadas; una señal nueva puede ser ruido, un fallo instrumental o un descubrimiento. El método no decide por sí solo cuál interpretación es correcta.

**Ejemplo 15.** Un detector acepta señales con MSE menor que 0.02. Un pulso débil en una sola de 100 muestras, de amplitud 1, contribuye 0.01 al MSE si es completamente eliminado. Puede pasar inadvertido aunque sea el evento importante. Complementar el error medio con error máximo y características espectrales predefinidas es razonable; calibrar todos los umbrales en validación y reportar sensibilidad a pulsos conocidos.

## 17. Aplicación física: fase latente y señales generadas

En el laboratorio F usamos $x_j=\sin(t_j+\phi)+0.35\sin(2t_j+2\phi)$, con 32 muestras uniformes en un período y fase uniforme. La combinación de armónicos restringe la forma de cada curva. El conjunto tiene 1600 señales independientes, separadas en 1200, 200 y 200 para entrenamiento, validación y prueba. Se introduce ruido gaussiano de desviación 0.25 para estudiar eliminación de ruido. El AE y el VAE se entrenan con entradas limpias; el DAE tiene acceso a objetivos limpios correspondientes a entradas ruidosas. Esto es posible en simulación, pero no debe suponerse en un laboratorio real.

![Curvas de entrenamiento y error reservado](figuras/06-reconstruccion.png)

El AE obtiene MSE limpio 0.00000666 y ruidoso 0.003833; el DAE, 0.000146 y 0.002752; el VAE, 0.000189 y 0.003180, utilizando la media posterior para reconstruir. La medición ruidosa original tiene MSE 0.062164. El VAE tiene KL media 4.897827 nats. Los objetivos de entrenamiento no son iguales y una sola semilla no permite declarar una arquitectura superior de manera general. El DAE fue entrenado explícitamente para el tipo de corrupción de prueba.

![Representaciones latentes coloreadas según la fase real](figuras/07-latente.png)

Para verificar la generación, calculamos la menor RMSE de cada señal generada respecto a 720 fases de referencia. La mediana para las medias del decodificador fue 0.124286 y para las muestras con ruido de likelihood fue 0.239284. El percentil 90 de las medias fue 0.485809. Por ello, incluso un VAE que reconstruye con precisión puede producir curvas alejadas de la familia física. No seleccionamos solamente ejemplos visualmente agradables. La distancia se aproxima con una malla finita y no mide por sí sola cobertura uniforme de fases.

![Muestras del prior y medias del decodificador](figuras/08-generacion.png)

**Ejemplo 16.** Un oscilador genera mediciones en días diferentes. Dividir ventanas superpuestas al azar introduce réplicas casi idénticas entre entrenamiento y prueba. Debemos separar por corrida o dispositivo antes de normalizar, ajustar PCA o entrenar el AE. Si se simulan nuevas señales, hay que conservar el vínculo entre parámetros compartidos y realizaciones, y evaluar el modelo con corridas reales no utilizadas para aprenderlo. Una colección ampliada mediante muestras generadas no incrementa el número de unidades reales independientes.

## 18. Laboratorios y proyecto integrador

Realiza el [laboratorio](laboratorio.ipynb) A–F en orden. Primero verifica la relación PCA y el estimador condicional. Después deduce ELBO antes de ejecutar C; compara la malla con tu cálculo manual. En D conserva las mismas muestras aleatorias al perturbar parámetros. En E calcula el discriminador óptimo y razona sobre la cobertura. En F repite el entrenamiento con varias semillas y cambia una variable por vez. No necesitas GPU; las cinco primeras prácticas utilizan NumPy y Matplotlib, F requiere PyTorch opcional.

Proyecto: diseña un sistema de representación y generación para señales de un instrumento físico. Define la familia generadora, los parámetros y las unidades. Separa señales completas antes de cualquier transformación. Construye referencias de identidad y PCA, luego AE, DAE o VAE según la pregunta. Registra error por vector y por entrada, KL por dimensión si corresponde, error en amplitud y fase, cobertura de parámetros y tasa de fallos físicos. Mantén un conjunto reservado para la evaluación final. Incluye al menos tres semillas, intervalos por unidades independientes si es apropiado, descripción de limitaciones y comparación con una referencia física. No ajustes el modelo utilizando datos de prueba ni interpretes las muestras generadas como observaciones experimentales reales. La rúbrica está en [evaluación](evaluacion.md).

## 19. Formulario y errores frecuentes

| Concepto | Expresión o advertencia |
|---|---|
| AE | $g(e(x))$; no implica prior |
| AE lineal | error total óptimo = cola de cuadrados singulares |
| DAE cuadrático | $E[X\mid\tilde X]$ |
| Modelo generativo | marginalizar $p(z)p_\theta(x\mid z)$ |
| ELBO | loglikelihood esperada menos KL al prior |
| Brecha variacional | KL al posterior verdadero |
| Logvarianza | desviación = $\exp(\ell/2)$ |
| GAN ideal | discriminador proporcional a densidad real |
| Generación VAE | prior, decodificador y ruido condicional |

Errores que debes evitar: llamar evidencia exacta a ELBO; sumar MSE por píxel y KL por vector sin definir escalas; tratar la reconstrucción por media como muestra completa; cambiar la corrupción entre entrenamiento y prueba sin documentarlo; usar coordenadas latentes como magnitudes físicas sin calibración; juzgar diversidad mirando solo algunas imágenes; creer que la regularización garantiza un posterior identificable; o interpretar resultados sintéticos como evidencia experimental. Al comparar métodos, explicita la capacidad y el conocimiento previo de cada uno.

## 20. Cierre y autoevaluación

Antes de continuar, demuestra sin consultar la solución que un AE lineal alcanza el error óptimo de PCA. Deduce la media condicional de un DAE. Escribe ELBO de las dos formas y especifica cuándo se convierte en igualdad. Deriva el gradiente respecto a logvarianza usando reparametrización. Explica por qué la evaluación de generación no debe limitarse a reconstrucción y por qué el equilibrio ideal de GAN no prueba estabilidad del algoritmo. Resuelve los [ejercicios](ejercicios.ipynb), consulta las [soluciones](soluciones.ipynb) solo después de intentarlos y realiza la evaluación sobre 20. Las lecturas exactas están en [referencias](referencias.md). Próxima clase: modelos de difusión, donde aprenderemos un proceso de corrupción progresiva y su reversión probabilística.
