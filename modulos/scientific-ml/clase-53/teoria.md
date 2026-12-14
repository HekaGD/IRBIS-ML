# Clase 53 — Aplicaciones científicas avanzadas

**IRBIS ML · Módulo V · Unidad 29 · Nivel universitario**

## 0. Ruta de aprendizaje

Tiempo sugerido: 14 horas (4 de teoría y deducciones, 2 de ejercicios, 4 de laboratorios, 3 de proyecto y 1 de evaluación). Requisitos: distribuciones multivariadas e inferencia (Clases 15–20), kernels (27), evaluación (35), ML probabilístico (47), dinámica y EDP (50–51), identificabilidad (52). El objetivo de esta última unidad de Scientific Machine Learning es integrar modelos predictivos con incertidumbre, decisiones experimentales y restricciones físicas. No basta obtener una curva que se parece a los datos: debemos especificar cuándo confiar en ella, qué nuevas mediciones realizar y qué resultados contradicen el modelo.

Al terminar podrás deducir la regresión por procesos gaussianos, cuantificar y comprobar incertidumbre predictiva, implementar optimización bayesiana, detectar anomalías multivariadas, formular un prototipo de gemelo digital mediante asimilación de datos, aprender un potencial conservativo y aplicar una minimización variacional cuántica. Lee [Referencias](referencias.md): Murphy sustenta GP, optimización y filtrado; Rauf sustenta mediciones y mecánica cuántica; Calin aporta aplicaciones de fusión de sensores. Las deducciones y laboratorios originales amplían estas lecturas; no son reproducciones de los experimentos de los autores. Se usan datos sintéticos, no nuevas dependencias. PyTorch no es necesario en esta clase.

## 1. Una predicción científica no es solo una cifra

Sea un sistema descrito por un estado $z$, parámetros $\theta$, un control $a$ y observaciones $y$. El modelo directo puede escribirse $z=G(\theta,a)$ y $y=h(z)+\epsilon$. Un modelo sustituto (surrogate) aproxima el operador $G$ o una magnitud derivada $Q(G)$ cuando su evaluación es cara. Por ejemplo, en un ensayo térmico puede aproximar la temperatura máxima para diversas configuraciones de un aislamiento. La cantidad de interés $Q$ puede no ser observable directamente; en ese caso se necesita un problema inverso y un modelo de medición, como en Clase 52.

Distinguimos incertidumbre aleatoria (ruido y variabilidad irreducible bajo el modelo y la información disponibles), epistémica (falta de conocimiento sobre parámetros o funciones), error de discretización y discrepancia de modelo (la ecuación no describe toda la realidad). Una distribución posterior estrecha no elimina la discrepancia. Si los datos proceden de un sensor saturado, una red bien entrenada puede reproducir su sesgo. No interpretaremos todos los intervalos como errores instrumentales ni todos los residuos como anomalías.

**Ejemplo 1.** Un termómetro con desviación estándar de 0.2 K realiza 25 mediciones independientes de una temperatura constante. La media tiene error estándar $0.2/\sqrt{25}=0.04$ K. Si el instrumento tiene un sesgo desconocido de 0.5 K, aumentar el número de lecturas no elimina ese sesgo. Una calibración independiente resulta más útil que repetir mil veces la misma medición. La independencia tampoco se presume en una serie temporal: un filtro puede correlacionar observaciones sucesivas.

## 2. Propagación de incertidumbre y covarianza

Para $g:\mathbb R^d\to\mathbb R^p$, expandimos alrededor de $\mu=E[X]$:

$$g(X)=g(\mu)+J_g(\mu)(X-\mu)+O(\|X-\mu\|^2).$$

Al tomar esperanza, el término lineal desaparece. Al calcular la covarianza de la parte lineal obtenemos $\Sigma_g\approx J_g\Sigma_XJ_g^T$. La aproximación no garantiza normalidad ni es exacta para funciones muy no lineales. El término de segundo orden de la media de una componente escalar es $\frac12\operatorname{tr}(H_g\Sigma_X)$; por tanto, en general $E[g(X)]\ne g(E[X])$. Para una distribución posterior muestreada, podemos evaluar $g$ en cada muestra y obtener cuantiles sin linealizar; debemos entonces controlar error Monte Carlo y dependencia de las muestras.

**Ejemplo 2.** Para $P=VI$, con $V=10$ V, $I=2$ A, $s_V=0.1$ V, $s_I=0.05$ A y correlación 0.5, el jacobiano es $(I,V)=(2,10)$. Entonces $s_P^2=4(0.01)+100(0.0025)+40(0.0025)=0.39$ W². Resulta $s_P=0.6245$ W, mayor que $\sqrt{0.29}=0.5385$ W si ignorásemos la correlación. La covarianza no puede omitirse solo por comodidad. Además $E[VI]=E[V]E[I]+\operatorname{Cov}(V,I)=20.0025$ W.

En un modelo jerárquico, la ley de varianza total separa dos aportes:

$$\operatorname{Var}(Y\mid D)=E_{\theta\mid D}[\operatorname{Var}(Y\mid\theta,D)]+\operatorname{Var}_{\theta\mid D}(E[Y\mid\theta,D]).$$

La identidad sigue de escribir $Y-E[Y|D]=(Y-E[Y|\theta,D])+(E[Y|\theta,D]-E[Y|D])$ y observar que el producto cruzado tiene esperanza condicional cero. Para una predicción futura con ruido independiente de varianza conocida, el primer término representa el ruido y el segundo la incertidumbre sobre la respuesta latente. La distinción depende de la hipótesis probabilística: si el ruido depende del estado, no se puede sustituir el primer término por una constante universal.

## 3. De regresión lineal bayesiana a procesos gaussianos

Considera $f(x)=\phi(x)^Tw$, $w\sim\mathcal N(0,\Sigma_w)$. En $n$ puntos, $f_X=\Phi w$. La función característica de una transformación lineal gaussiana es $E[e^{it^T\Phi w}]=e^{-t^T\Phi\Sigma_w\Phi^Tt/2}$; por ello el vector es gaussiano con media cero y covarianza $K=\Phi\Sigma_w\Phi^T$. Para dos puntos $k(x,x')=\phi(x)^T\Sigma_w\phi(x')$. El número de observaciones puede superar el de características; entonces la covarianza latente puede ser singular sin dejar de ser válida.

Un proceso gaussiano (GP) $f\sim\mathcal{GP}(m,k)$ generaliza esta representación: toda colección finita de evaluaciones es normal multivariada, con media $m(X)$ y covarianza $K(X,X)$. No hace falta parametrizar explícitamente una base finita. Se trata de una distribución sobre funciones, no de una curva única más una etiqueta de incertidumbre. Un GP prior define qué tipos de funciones consideramos plausibles antes de las mediciones.

**Ejemplo 3.** Sea $\phi(x)=(1,x)^T$ y $\Sigma_w=I$. En $x=0$ y $x=2$, $K=\begin{pmatrix}1&1\\1&5\end{pmatrix}$. La covarianza es 1, pero la correlación es $1/\sqrt5$. El punto alejado tiene mayor varianza porque la pendiente es incierta; el GP no necesita ser estacionario. Con tres puntos la matriz tiene rango como máximo 2; añadir ruido independiente positivo hace que la covarianza de mediciones sea invertible.

## 4. Kernels, escalas físicas y simetrías

Un kernel válido es simétrico y positivo semidefinido: para cualquier conjunto de puntos y vector $c$, $c^TKc\ge0$. Esto se deduce de $c^TKc=\operatorname{Var}(\sum_i c_if(x_i))$. El kernel RBF es

$$k(x,x')=s_f^2\exp[-\|x-x'\|^2/(2\ell^2)].$$

La longitud de correlación $\ell$ tiene las unidades de la coordenada; $s_f^2$ tiene unidades de la magnitud al cuadrado. Para variables de distintas dimensiones, cada coordenada puede tener su propia escala: $\exp[-\frac12\sum_j (x_j-x'_j)^2/\ell_j^2]$. En un sólido anisótropo esto es una hipótesis razonable, aunque las escalas aprendidas no demuestran por sí mismas un mecanismo causal. Un RBF supone gran suavidad; Matérn permite regularidad más limitada. Una periodicidad física conocida puede introducirse con $k_{per}=s_f^2\exp[-2\sin^2(\pi(x-x')/p)/\ell_p^2]$, donde $\ell_p$ es adimensional.

**Ejemplo 4.** Con $s_f=2$ K y $\ell=0.1$ m, la covarianza a distancia 0.1 m vale $4e^{-1/2}=2.4261$ K² y a 0.3 m vale $4e^{-4.5}=0.0444$ K². Un sensor nuevo a más de tres longitudes de correlación aporta información poco redundante bajo este prior. Si existen capas discontinuas, un kernel estacionario suave puede suavizar indebidamente las interfaces.

## 5. Deducción del posterior de un GP

Observamos $y=f_X+\epsilon$, $\epsilon\sim\mathcal N(0,\sigma_n^2 I)$ independiente. Para puntos de prueba $X_*$, definimos $C=K_{XX}+\sigma_n^2I$, $B=K_{X*}$, $D_*=K_{**}$. Centremos los vectores respecto a las medias del prior. Su covarianza conjunta es

$$\begin{pmatrix}C&B\\B^T&D_*\end{pmatrix}.$$

Construimos $r=f_*-m_*-B^TC^{-1}(y-m_X)$. La covarianza con $y$ vale $B^T-B^TC^{-1}C=0$. Al ser ambos vectores conjuntamente gaussianos, covarianza cero implica independencia. Además $\operatorname{Cov}(r)=D_*-B^TC^{-1}B$ (expande los cuatro términos y usa simetría de $C$). Por tanto:

$$\mu_*=m_*+B^TC^{-1}(y-m_X),\qquad \Sigma_*=D_*-B^TC^{-1}B.$$

Esta deducción no exige invertir explícitamente matrices en código. Con Cholesky $C=LL^T$ se resuelven dos sistemas triangulares para cada término. El complemento de Schur es PSD; una varianza negativa significativa revela un problema numérico. El coste de factorización densa es $O(n^3)$ y el almacenamiento $O(n^2)$: para millones de mediciones se requieren métodos aproximados, estructuras dispersas o locales. No confundir jitter numérico con ruido físico.

**Ejemplo 5.** Una observación $y=2$ con prior de media cero, varianza 1 y ruido de varianza 0.25. Un punto objetivo tiene covarianza 0.8 con la observación latente y varianza 1. $C=1.25$, $\mu_*=0.8(2)/1.25=1.28$, $v_*=1-0.64/1.25=0.488$. Para medir de nuevo con el mismo sensor, $v_{y*}=0.738$. Los intervalos gaussianos puntuales de 95 % tienen semianchos $1.96\sqrt{0.488}=1.369$ y $1.96\sqrt{0.738}=1.684$. Reportar la banda latente como banda de futuras observaciones sería un error.

![GP posterior y banda latente](figuras/01-gp.png)

## 6. Verosimilitud marginal y calibración de hiperparámetros

Con media fija y $n$ observaciones, la log-verosimilitud marginal es

$$\log p(y|X,\eta)=-\tfrac12 r^TC^{-1}r-\tfrac12\log|C|-\tfrac n2\log(2\pi),\qquad r=y-m_X.$$

El primer término premia ajuste en la métrica de la covarianza; el segundo penaliza volumen probabilístico. Derivando $C^{-1}C=I$ se obtiene $dC^{-1}=-C^{-1}(dC)C^{-1}$; por la identidad de Jacobi $d\log|C|=\operatorname{tr}(C^{-1}dC)$. Si $\alpha=C^{-1}r$ y la media no depende de $\eta$, entonces

$$\partial_\eta\log p=\tfrac12\operatorname{tr}[(\alpha\alpha^T-C^{-1})\partial_\eta C].$$

Se optimizan habitualmente logaritmos de escalas positivas. La evidencia puede tener óptimos locales; ruido y longitud de correlación pueden confundirse si hay pocos datos. El ajuste puntual de hiperparámetros omite su incertidumbre; para una inferencia plenamente bayesiana se integrarían con su posterior. En el laboratorio A fijamos hiperparámetros deliberadamente para aislar la deducción; la validación del GP generador no demuestra calibración en datos reales.

**Ejemplo 6.** Si dos mediciones centradas tienen $C=\operatorname{diag}(1,4)$ y $r=(1,2)$, $r^TC^{-1}r=2$ y $\log|C|=\log4$. La log-verosimilitud es $-1-\log2-\log(2\pi)\approx-3.531$. Un modelo que haga crecer indefinidamente ambas varianzas reduce el término cuadrático pero paga el determinante; por eso la NLL no se minimiza simplemente inflando las bandas.

## 7. Cuantificar, validar y comunicar incertidumbre

Un intervalo creíble puntual de 95 % para $f(x)$ no significa que toda la curva se encuentre dentro de una banda al 95 %. Para una observación gaussiana individual, un intervalo predictivo es $[\mu-1.96\sqrt{v+\sigma_n^2},\mu+1.96\sqrt{v+\sigma_n^2}]$. Evaluamos cobertura empírica $\hat c=N^{-1}\sum_i\mathbf 1[y_i\in I_i]$, anchura media, RMSE de medias y NLL. Para una normal de media $\mu_i$ y varianza $s_i^2$:

$$\operatorname{NLL}_i=\tfrac12\log(2\pi s_i^2)+\frac{(y_i-\mu_i)^2}{2s_i^2}.$$

La NLL de densidades continuas depende de las unidades y puede ser negativa. Comparar solo cobertura permite que un intervalo enorme parezca ideal; comparar solo anchura favorece intervalos estrechos y falsamente seguros. La calibración marginal tampoco garantiza calibración condicional en todos los regímenes: reporta por rango de temperatura, geometría y sensor. Con observaciones dependientes, usa bloques o ensayos completos; no calcules intervalos binomiales suponiendo independencia falsa.

**Ejemplo 7.** En 200 ensayos independientes, 180 observaciones caen dentro de un intervalo nominal de 95 %. La cobertura es 0.90 y su error estándar aproximado $\sqrt{0.9(0.1)/200}=0.0212$. La diferencia de 0.05 merece revisión. En cambio 950 aciertos de 1000 bajo el modelo generador es compatible con 95 %, pero no demuestra validez ante cambios de dominio. En A se muestrean 1500 realizaciones independientes de un GP coherente para probar la implementación. La cobertura obtenida fue 0.95067; el perfil sinusoidal aparte tiene RMSE 0.1853 en una rejilla que incluye extrapolación.

![Calibración en realizaciones independientes](figuras/02-calibracion.png)

## 8. Diseño experimental secuencial

Supongamos que cada evaluación de una simulación de materiales o de un ensayo de laboratorio cuesta tiempo y recursos. En lugar de recorrer una malla completa, podemos usar un surrogate probabilístico para escoger la siguiente medición. Es importante separar dos objetivos: aprender toda una función (diseño exploratorio) y localizar un óptimo (optimización). El punto de mayor varianza puede ser irrelevante para la decisión final.

Para un nuevo dato escalar en $x$, el GP posterior actual tiene covarianza $k_D$. Condicionando de nuevo, la reducción de varianza en $z$ es $\Delta v(z)=k_D(z,x)^2/(v_D(x)+\sigma_n^2)$. Se puede maximizar la reducción integrada en $z$, ponderando regiones físicamente relevantes. El término ruido impide considerar una lectura imprecisa tan valiosa como una exacta. Una regla de adquisición puede dividir la utilidad esperada entre el coste de medición; en presencia de restricciones físicas, la región admisible debe definirse antes del ensayo. No probar condiciones peligrosas solo porque un algoritmo les asigna alta utilidad.

**Ejemplo 8.** Si $v_D(z)=0.8$, $v_D(x)=0.5$, $k_D(z,x)=0.4$, $\sigma_n^2=0.1$, la reducción es $0.16/0.6=0.2667$. La nueva varianza esperada vale 0.5333, independientemente del valor medido bajo este modelo lineal gaussiano. La media sí depende de la observación. Si la covarianza es cero, medir en $x$ no reduce la incertidumbre en $z$.

## 9. Optimización bayesiana: mejora esperada

Para minimizar $f(x)$, sea $b$ el mejor valor observado sin ruido. Con $F\sim\mathcal N(\mu,s^2)$, mejora $I=(b-F)_+$. Derivamos la adquisición integrando solo donde hay mejora:

$$EI=\int_{-\infty}^b (b-f)\frac1s\varphi((f-\mu)/s)\,df.$$

Con $u=(f-\mu)/s$ y $z=(b-\mu)/s$, queda $(b-\mu)\int_{-\infty}^z\varphi(u)du-s\int_{-\infty}^zu\varphi(u)du$. Como $\varphi'(u)=-u\varphi(u)$, resulta

$$EI=(b-\mu)\Phi(z)+s\varphi(z).$$

Para $s=0$, $EI=\max(b-\mu,0)$. El término de media favorece explotación, el de desviación favorece exploración. Otra regla es minimizar $\mu-\kappa s$ (LCB); $\kappa$ gobierna el balance. Con ruido, el menor valor medido puede ser un extremo accidental: conviene definir el incumbente con la posterior o integrar su incertidumbre, no aplicar mecánicamente el caso sin ruido.

**Ejemplo 9.** Con $b=0.4$, $\mu=0.5$, $s=0.2$, $z=-0.5$. Usando $\Phi(-0.5)=0.30854$ y $\varphi(-0.5)=0.35207$, $EI=-0.03085+0.07041=0.03956$. Aunque la media sea peor que el valor actual, la incertidumbre hace atractiva la consulta. Si otro candidato tiene $\mu=0.39$, $s=0$, su EI es 0.01; el primer punto tiene mayor utilidad esperada según este criterio.

## 10. Evaluar una política de búsqueda

El regret simple después de $n$ consultas sin ruido es $r_n=\min_{i\le n}f(x_i)-\min_{x\in\mathcal X}f(x)$. No es el regret acumulado de decisiones sucesivas. En un experimento real el óptimo global se desconoce: se informa el mejor valor verificado y se reserva presupuesto para confirmarlo. Si se compara con búsqueda aleatoria o una rejilla, deben usar presupuestos equivalentes, mismas restricciones e inicializaciones comparables. El costo de entrenar el GP también cuenta si el simulador es barato.

En B usamos una función determinista no convexa unidimensional, tres consultas iniciales y nueve adicionales, con 20 inicializaciones compartidas. El mínimo de la rejilla se usa exclusivamente en la métrica. La mediana del regret final fue 0 para EI y 0.01049 para aleatoria; cero significa acertar el mínimo de la rejilla, no probar optimalidad continua. Los cuartiles muestran variabilidad entre inicializaciones. No seleccionamos los resultados de un único ensayo favorable.

![Optimización bayesiana y regret](figuras/03-optimizacion.png)

## 11. Anomalías como hipótesis y no como diagnósticos

Una anomalía es una observación poco compatible con un régimen de referencia. Puede representar fallo instrumental, cambio legítimo de régimen o descubrimiento físico. Antes de clasificarla debemos establecer normalidad, datos de ajuste, calibración del umbral y prueba independiente. La distancia de Mahalanobis para $d$ sensores es

$$D^2=(x-\mu)^T\Sigma^{-1}(x-\mu).$$

Si $x\sim\mathcal N_d(\mu,\Sigma)$ con parámetros verdaderos, $L^{-1}(x-\mu)\sim\mathcal N(0,I)$ y $D^2$ es suma de $d$ cuadrados normales independientes, luego $\chi_d^2$. Al estimar media y covarianza con muestras finitas, la distribución cambia. Por ello calibramos empíricamente el umbral con datos normales reservados. En alta dimensión puede ser necesario encoger la covarianza hacia una matriz diagonal; esto reduce varianza de estimación a costa de sesgo. Isolation Forest y autoencoders ofrecen scores no gaussianos; ninguno produce automáticamente probabilidades de fallo.

**Ejemplo 10.** Dos sensores estandarizados tienen correlación 0.9. Para $(1,-1)$ la distancia euclídea al cuadrado es 2, pero $\Sigma^{-1}=(1-0.9^2)^{-1}\begin{pmatrix}1&-0.9\\-0.9&1\end{pmatrix}$ da $D^2=20$. Para $(1,1)$ resulta $D^2=2/1.9\approx1.053$. El patrón opuesto contradice la correlación normal aun cuando cada sensor aislado se encuentre dentro de su rango.

![Anomalías multivariadas y contorno de decisión](figuras/04-anomalias.png)

## 12. Métricas, alertas y cambio de dominio

Sea $TP$ el número de fallos detectados, $FP$ las falsas alarmas, $FN$ los fallos omitidos y $TN$ la normalidad aceptada. Sensibilidad $TP/(TP+FN)$, especificidad $TN/(TN+FP)$, precisión $TP/(TP+FP)$. El umbral debe ajustarse al coste de falsas alarmas y omisiones. ROC-AUC mide ordenamiento de scores a través de umbrales y no la calidad del umbral desplegado; con fallos raros la curva precisión-recall resulta especialmente informativa. Para alarmas temporales puede ser más importante el retraso de detección, número de episodios de alarma y duración de falsas alertas que la exactitud por instante.

**Ejemplo 11.** Con prevalencia 1 %, sensibilidad 0.95 y falsa alarma 0.02, la precisión esperada es $0.0095/(0.0095+0.0198)=0.324$. Incluso un detector aparentemente preciso genera más falsos avisos que fallos reales. En C, el umbral se calibra con 400 casos normales y la prueba contiene 600 normales y 100 fallos sintéticos; obtuvimos TN=597, FP=3, FN=0, TP=100. La separación es deliberadamente fácil. No equivale a certificar un sistema en producción. Para cambios de dominio, congela la versión del detector y evalúa bajo diferentes temperaturas, cargas, sensores y fallos; ajusta un nuevo umbral solo con una partición de calibración apropiada.

## 13. Gemelos digitales: modelo, datos y estado

Un simulador aislado no constituye por sí solo un gemelo digital operativo. Un prototipo de gemelo combina modelo del activo, intercambio de datos, estado actualizado, estimación de incertidumbre y reglas de decisión. En ingeniería se añaden trazabilidad de versión, latencia, sincronización de relojes, seguridad, mantenimiento y validación experimental. Aquí construiremos solo la parte matemática de asimilación. Para una barra tratada como un cuerpo con temperatura uniforme $T$ y ambiente $T_a$, la conservación energética da $C_{th}\dot T=hA(T_a-T)$, con capacidad térmica $C_{th}$ [J/K], coeficiente convectivo $h$ [W/(m² K)] y superficie $A$ [m²]. Se requiere aproximadamente Biot pequeño para ignorar gradientes internos. Definimos $\tau=C_{th}/(hA)$ [s]. Si $T_a$ es constante durante el paso $\Delta t$, la solución exacta es

$$T_{k+1}=a T_k+(1-a)T_{a,k},\quad a=e^{-\Delta t/\tau}.$$

El estado discreto incorpora ruido $w_k\sim\mathcal N(0,Q)$ y la observación $y_k=T_k+v_k$ con $v_k\sim\mathcal N(0,R)$. Ambos en K, sus varianzas en K². El modelo usa grados Celsius para diferencias térmicas; para radiación absoluta usar Kelvin. Si falta una medición, el modelo solo pronostica, acumulando incertidumbre según $Q$. Si existe sesgo de sensor, puede añadirse un estado de sesgo, pero debe verificarse que sea observable.

**Ejemplo 12.** Para $\tau=20$ s, $\Delta t=1$ s, $T=20$ °C y $T_a=30$ °C, $a=e^{-0.05}=0.95123$ y $T_{k+1}=20.4877$ °C. El cambio no es lineal para pasos grandes. Si la temperatura ambiente cambia dentro del intervalo, la fórmula supone retención constante y aparece error de entrada. Esta aproximación debe comprobarse antes de atribuir residuos a fallos.

## 14. Deducción del filtro de Kalman y diagnósticos

Para un modelo lineal $z_k=Fz_{k-1}+Bu_{k-1}+w$, $y_k=Hz_k+v$, con ruidos independientes y gaussianos, el pronóstico es $m^-=Fm+Bu$, $P^-=FPF^T+Q$. Para corregirlo proponemos $m^+=m^-+K(y-Hm^-)$. El error es $(I-KH)e^- - Kv$, por independencia su covarianza es

$$P^+=(I-KH)P^-(I-KH)^T+KRK^T.$$

Al expandir y derivar su traza respecto a $K$ se obtiene $-2P^-H^T+2K(HP^-H^T+R)=0$, luego $K=P^-H^TS^{-1}$ con $S=HP^-H^T+R$. La forma de Joseph anterior conserva mejor simetría y PSD numéricamente que una sustracción directa. Para modelos lineales gaussianos, la actualización coincide con el condicionamiento exacto de la sección 5. Para dinámicas no lineales, EKF linealiza y UKF aproxima propagación; el filtro de partículas ofrece una alternativa no gaussiana con otros costes. No son equivalentes bajo no linealidades fuertes.

**Ejemplo 13.** Si $m^-=20$, $P^-=1$, $y=22$, $R=0.25$, $H=1$, entonces $S=1.25$, $K=0.8$, $m^+=21.6$ °C y $P^+=0.2$ K². El residuo previo (innovación) es 2 K y su cuadrado normalizado $NIS=4/1.25=3.2$. Bajo el modelo correcto, NIS tiene distribución $\chi^2_d$ con $d$ dimensión observada. Un único valor superior a un cuantil no prueba fallo; se estudian series de innovaciones, sesgo y autocorrelación. Con datos ausentes se omite la actualización, no se interpreta cero como lectura.

![Fusión de mediciones y pronóstico térmico](figuras/05-gemelo.png)

![Innovaciones normalizadas](figuras/06-innovaciones.png)

En D, RMSE de lazo abierto 0.4679 K frente a 0.3878 K con filtro, cobertura temporal 0.9375 y NIS medio 1.304. Estos 160 instantes correlacionados no constituyen ensayos independientes. La banda crece en ausencia de mediciones según el modelo; no implica un límite garantizado en presencia de deriva desconocida.

## 15. Aprendizaje de potenciales para física de materiales

En una dinámica de partículas, si se aprende una energía $U_\theta(\mathbf r_1,\dots,\mathbf r_N)$ diferenciable, las fuerzas se definen $\mathbf F_i=-\nabla_i U_\theta$. Esto garantiza que la fuerza es conservativa en un sistema autónomo exacto, pero no que la energía aprendida sea la energía verdadera ni que el integrador la conserve. Una energía invariante bajo traslaciones y rotaciones produce fuerzas equivariantes; la invariancia por permutaciones entre átomos idénticos debe respetarse. De $U(\{\mathbf r_i+\mathbf a\})=U(\{\mathbf r_i\})$, derivar en $\mathbf a=0$ da $\sum_i\mathbf F_i=0$. Para rotación infinitesimal $\delta\mathbf r_i=\delta\boldsymbol\omega\times\mathbf r_i$ se obtiene $\sum_i\mathbf r_i\times\mathbf F_i=0$.

En un potencial de pares $U=\sum_{i<j}u(r_{ij})$, las fuerzas son centrales. En materiales reales las contribuciones pueden depender del entorno local y de términos de muchos cuerpos. Las GNN equivariantes y descriptores de vecinos son extensiones; no entrenaremos un potencial interatómico transferible. En Lennard–Jones, $u(r)=4\varepsilon[(\sigma/r)^{12}-(\sigma/r)^6]$. Derivando, $F_r=24\varepsilon[2(\sigma/r)^{12}-(\sigma/r)^6]/r$.

**Ejemplo 14.** En unidades reducidas $\sigma=\varepsilon=1$, $u(1)=0$ y $F_r(1)=24$. La distancia de equilibrio se obtiene de $2r^{-12}=r^{-6}$, $r_e=2^{1/6}=1.12246$, $u(r_e)=-1$. La segunda derivada en equilibrio es $72/r_e^2>0$. Una base $u_\theta=A r^{-12}+B r^{-6}$ aprende dos coeficientes lineales, fuerza $12Ar^{-13}+6Br^{-7}$. En E, a partir de 36 energías ruidosas se recuperan aproximadamente $A=4.00233,B=-3.99332$. El polinomio de grado cinco puede interpolar pero divergir fuera del dominio; la base física conserva el comportamiento asintótico previsto. No generalizar este éxito a interacciones desconocidas.

![Energía, fuerza y extrapolación](figuras/07-materiales.png)

## 16. Física cuántica: principio variacional

Sea $\hat H$ autoadjunto y acotado inferiormente con estado fundamental normalizable de energía $E_0$. Para una función de prueba admisible $\psi$ en el dominio de la forma cuadrática,

$$\mathcal E[\psi]=\frac{\langle\psi|\hat H|\psi\rangle}{\langle\psi|\psi\rangle}\ge E_0.$$

Si los autoestados forman base discreta completa, expandimos $\psi=\sum_n c_n\phi_n$, de modo que el cociente es $\sum_n E_n|c_n|^2/\sum_n|c_n|^2\ge E_0$. En presencia de espectro continuo la demostración se formula mediante medida espectral. La desigualdad no asegura que un mínimo numérico sea exacto: discretización, truncación de dominio y errores de cuadratura pueden alterar la cota. Para estados excitados debe imponerse ortogonalidad a estados inferiores o utilizar un principio min-max.

**Ejemplo 15.** Oscilador armónico con $\hbar=m=\omega=1$, $\hat H=-\frac12\partial_{xx}+\frac12x^2$. La función $\psi_a=(a/\pi)^{1/4}e^{-ax^2/2}$ tiene $\langle x^2\rangle=1/(2a)$ y $\int|\psi_a'|^2dx=a^2\langle x^2\rangle=a/2$. Integrando por partes sin término de frontera, $E(a)=a/4+1/(4a)$. Derivando $E'(a)=1/4-1/(4a^2)=0$ implica $a=1$ para $a>0$, con $E''(1)=1/2>0$. Para $a=2$ obtenemos $E=0.625$, superior a $E_0=0.5$. Restaurar unidades: energía en $\hbar\omega$, longitud en $\sqrt{\hbar/(m\omega)}$.

## 17. Rayleigh–Ritz, redes neuronales y controles de generalización

Si $\psi=\sum_j c_j\phi_j$, definimos $S_{ij}=\langle\phi_i|\phi_j\rangle$ y $H_{ij}=\langle\phi_i|\hat H|\phi_j\rangle$. Minimizar $c^THc$ bajo $c^TSc=1$ para coeficientes reales conduce al lagrangiano $c^THc-E(c^TSc-1)$. Su gradiente es $2(H-ES)c=0$, es decir $Hc=ESc$. Si las bases son linealmente independientes, $S$ es definida positiva; una factorización de Cholesky convierte el problema en uno simétrico estándar. Ampliar una base anidada no puede elevar el mínimo exacto. El laboratorio F usa bases gaussianas centradas con cuatro anchos, integra formas cuadráticas mediante cuadratura y compara con la solución analítica. Una red neuronal puede sustituir la combinación lineal por $\psi_\theta$, minimizar la energía por diferenciación automática y normalizar explícitamente o mediante el cociente. Para dimensión alta, variational Monte Carlo estima la energía local $E_L=(\hat H\psi_\theta)/\psi_\theta$ con muestras de $|\psi_\theta|^2$; nodos y varianza del estimador exigen cuidado. En sistemas de fermiones se necesita antisimetría. No se trata de ejecutar ML en una computadora cuántica.

**Ejemplo 16.** En F, con anchos 0.35, 0.75, 1.5 y 3, las energías aproximadas son 0.801786, 0.506528, 0.500348 y 0.500102, en unidades $\hbar\omega$. El error final es $1.018\times10^{-4}$ y la norma cuadrada 1 dentro de precisión numérica. Un buen valor de energía no implica necesariamente una buena función de onda de un estado excitado; se deben comparar densidad, simetrías, observables y norma. Si dos energías son cercanas, un pequeño error energético puede ocultar mezcla importante de estados.

![Estado fundamental y convergencia variacional](figuras/08-cuantica.png)

## 18. Laboratorios, proyecto y evaluación científica

Abre [Laboratorio](laboratorio.ipynb), ejecuta en orden A–F. A implementa el GP desde cero con Cholesky y una prueba de cobertura; B optimiza una función costosa simulada con EI y compara 20 ensayos; C detecta anomalías correlacionadas con un umbral reservado; D implementa asimilación térmica y una interrupción de sensores; E ajusta energía y fuerza en unidades reducidas y compara extrapolación; F resuelve un problema variacional de autovalores. Las ocho gráficas se generan desde el cuaderno. Los valores impresos dependen de semilla, librerías y precisión. No hay acceso a hardware experimental ni datos reales. El objetivo es controlar la relación entre teoría y cálculo, no presentar aplicaciones listas para producción.

Proyecto integrador: extiende D con un sesgo de sensor lento y una constante térmica incierta. Simula al menos tres regímenes completos, reserva uno para prueba y ajusta parámetros únicamente con los restantes. Compara modelo abierto, filtro estándar y un filtro aumentado o una corrección GP entrenada con residuos. Declara qué parámetros son identificables con las entradas elegidas; diseña una secuencia de ambiente que excite el sistema. Implementa una regla que solicite mediciones extra cuando la varianza supere una cota, con presupuesto equivalente a muestreo periódico. Reporta RMSE, cobertura, NLL, coste de medición, tiempos, falsas alarmas y degradación fuera de dominio. Haz tres semillas como mínimo y reporta dispersión entre escenarios. Entrega cuaderno, figuras, tabla de métricas y una discusión de los supuestos físicos. No es requisito que ML supere el filtro clásico; explicar cuándo no lo hace es un resultado válido.

## 19. Formulario, glosario y errores frecuentes

- GP: $C=K+\sigma_n^2I$, $\mu_*=m_*+B^TC^{-1}(y-m_X)$, $\Sigma_*=K_{**}-B^TC^{-1}B$; varianza predictiva de observación = latente + ruido independiente.
- Propagación lineal: $\Sigma_g\approx J\Sigma J^T$; ley de varianza total separa incertidumbres condicionales y de medias.
- EI para minimización sin ruido: $(b-\mu)\Phi(z)+s\varphi(z)$, $z=(b-\mu)/s$; regret simple no negativo frente a referencia global conocida.
- Anomalía: $D^2=(x-\mu)^T\Sigma^{-1}(x-\mu)$; calibración y prueba separadas.
- Kalman: $P^-=FPF^T+Q$, $S=HP^-H^T+R$, $K=P^-H^TS^{-1}$, $m^+=m^-+K(y-Hm^-)$; NIS $=\nu^TS^{-1}\nu$.
- Potencial: $\mathbf F_i=-\nabla_iU$; Rayleigh–Ritz $Hc=ESc$.

Glosario: **surrogate**, modelo sustituto; **incumbente**, mejor solución de referencia; **adquisición**, utilidad de consultar; **jitter**, estabilización numérica; **cobertura**, proporción de observaciones dentro de intervalos; **innovación**, residuo anterior a la actualización; **regime shift**, cambio de régimen; **equivarianza**, transformación coherente de la salida al transformar la entrada; **Rayleigh–Ritz**, minimización en subespacio finito. Errores comunes: confundir GP con distribución de datos independientes, estimar cobertura usando datos de entrenamiento, tratar intervalos puntuales como simultáneos, elegir umbrales con prueba, interpretar anomalía como causa comprobada, usar grados Celsius en radiación, confundir un simulador con un gemelo conectado, aprender fuerzas sin controlar conservación, confundir minimización variacional con hardware cuántico. En toda aplicación distingue error matemático, numérico y experimental; reporta unidades, escalas y condiciones de medición.

## 20. Cierre del módulo V y autoevaluación

Resuelve los diez [Ejercicios](ejercicios.ipynb) antes de consultar [Soluciones](soluciones.ipynb) y realiza la [Evaluación](evaluacion.md). Debes poder explicar por qué dos modelos con igual RMSE pueden tener diferente utilidad científica, deducir el complemento de Schur y la EI, distinguir la incertidumbre de estado del ruido de sensor y justificar las restricciones físicas en potenciales y funciones de onda. Conecta con Clase 48 (distribuciones y energía), 49 (restricciones), 50 (dinámica), 51 (EDP) y 52 (inversión). El módulo V termina en disponibilidad de materiales, no en aprobación automática. La clase siguiente abre el Módulo VI, arquitectura de sistemas de ML, donde se examinará cómo convertir experimentos reproducibles en sistemas eficientes y mantenibles.
