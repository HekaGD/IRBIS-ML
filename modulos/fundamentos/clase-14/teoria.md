# Clase 14 — Variables aleatorias y distribuciones de probabilidad

**IRBIS ML · Módulo I · Unidad 5 · Edición universitaria extendida**

## 0. Ruta de aprendizaje

**Dedicación sugerida: 12–14 horas.** Reserva cinco horas para teoría y deducciones, cuatro para laboratorio, dos para ejercicios y una o dos para evaluación y revisión. Recupera de la Clase 13 los axiomas de probabilidad, independencia y condicionamiento; de la Clase 09, integrales y derivadas, y de la Clase 03, simulación vectorizada con NumPy. Trabaja primero con papel y lápiz, después compara con los resultados de Python. No consultes `soluciones.ipynb` antes de intentar `ejercicios.ipynb`.

Al finalizar deberás poder construir una ley de probabilidad a partir de un experimento, distinguir masa de densidad, deducir sus momentos, transformar variables, justificar la elección de una distribución y detectar cuándo sus hipótesis no representan la física. La bibliografía principal es Deisenroth et al. §§6.1–6.2, 6.4–6.5 (parte univariada); Casella y Berger §§1.4–1.6, 2.1–2.3 y 3.2–3.3; Ahn capítulos 3 y 4. Las aplicaciones y demostraciones reconstruidas son desarrollos didácticos propios. Los experimentos son sintéticos, no datos reales de investigación.

## 1. Del experimento a la variable aleatoria

En la Clase 13 asignábamos probabilidades a eventos. Ahora queremos describir magnitudes numéricas: cuántos pulsos detectó un contador, cuánto tiempo transcurrió entre pulsos o qué voltaje registró un sensor. Un mismo experimento puede producir diversas magnitudes: por ejemplo, una ventana de adquisición contiene una serie temporal completa; de ella extraemos la amplitud máxima, la energía relativa o el número de cruces de un umbral. Cada magnitud define una variable aleatoria diferente y no necesariamente independiente de las otras.

Sea $(\Omega,\mathcal F,P)$ un espacio de probabilidad. Una variable aleatoria real es una función medible $X:\Omega\to\mathbb R$. La condición de medibilidad exige que $X^{-1}(B)\in\mathcal F$ para todo conjunto boreliano $B\subseteq\mathbb R$. Basta comprobar los intervalos $(-\infty,x]$, que generan los borelianos. Esto permite escribir sin ambigüedad $P(X\in B)=P(X^{-1}(B))$. La ley de $X$ es la medida inducida por esa función, $P_X(B)=P(X\in B)$.

Una variable no es un número que cambia misteriosamente: para cada resultado elemental $\omega$, el valor $X(\omega)$ queda determinado. La aleatoriedad proviene de la incertidumbre sobre $\omega$. Su ley puede ser conocida por construcción matemática, propuesta como modelo o estimada mediante observaciones; estos tres niveles no deben confundirse. El resultado experimental $x$ es una realización, no la variable $X$ ni su parámetro.

**Ejemplo 1.** Tres ensayos independientes de detección con probabilidad $p=0.2$. Si $\Omega=\{0,1\}^3$, definimos $X(\omega)=\omega_1+\omega_2+\omega_3$. El evento $X=1$ incluye tres resultados elementales disjuntos, cada uno con probabilidad $0.2(0.8)^2=0.128$. Por aditividad, $P(X=1)=0.384$. El evento no es un único resultado de $\Omega$. Si cambiamos la magnitud a $Y=\mathbf 1_{\{X>0\}}$, entonces $P(Y=1)=1-0.8^3=0.488$. Ambas variables proceden del mismo experimento y sus leyes son distintas.

## 2. Función de masa, densidad y soporte

Para $X$ discreta con valores en un conjunto finito o numerable $S$, definimos $p_X(k)=P(X=k)$. Debe cumplirse $p_X(k)\ge0$ y $\sum_{k\in S}p_X(k)=1$. Recíprocamente, toda función con esas propiedades determina una ley discreta: basta sumar sus valores para asignar probabilidad a cualquier subconjunto. El soporte de una ley discreta son aquí los puntos de masa positiva.

Para una ley absolutamente continua existe una densidad $f_X$ no negativa tal que

$$P(a<X\le b)=\int_a^b f_X(t)\,dt,\qquad \int_{-\infty}^{\infty} f_X(t)\,dt=1.$$

La densidad no es una probabilidad puntual: $P(X=x)=0$. Esto no significa que el resultado no pueda ser $x$; significa que un singleton tiene medida cero. Una densidad puede superar 1 porque se integra respecto a una magnitud con unidades. Para un voltaje, $f_X$ tiene unidades V$^{-1}$ y $f_X(x)dx$ es adimensional. Una masa puntual sí es adimensional y no supera 1. El soporte continuo, en los ejemplos, es la clausura de la región donde la densidad es positiva (ignorando modificaciones en conjuntos de medida cero).

**Ejemplo 2.** Un error uniforme entre $-0.1$ y $0.1$ V tiene densidad $1/0.2=5\,\mathrm{V}^{-1}$. La probabilidad de error entre $-0.02$ y $0.02$ V es $5(0.04)=0.20$, no 5. Al cambiar a milivoltios la densidad vale $0.005\,\mathrm{mV}^{-1}$; la probabilidad física permanece idéntica. Los histogramas de densidad deben normalizar por ancho de bin, especialmente si los intervalos son desiguales.

No todas las leyes son discretas o absolutamente continuas. Un sensor que satura o tiene umbral puede registrar exactamente cero con probabilidad positiva y producir un continuo de valores restantes. Estas leyes mixtas deben representarse por su medida o CDF, no por una única densidad ordinaria respecto a longitud. Existen además leyes singulares continuas, fuera del alcance de esta clase. Por ello no definimos variable continua simplemente como una función que toma infinitos valores.

## 3. Función de distribución acumulada (CDF)

Para cualquier variable real, $F_X(x)=P(X\le x)$. Es no decreciente, continua por la derecha, con límites 0 en $-\infty$ y 1 en $+\infty$. Demostración: si $a<b$, $\{X\le a\}\subseteq\{X\le b\}$; la monotonía de la probabilidad implica $F(a)\le F(b)$. Para $x_n\downarrow x$, los eventos $\{X\le x_n\}$ decrecen a $\{X\le x\}$ y la continuidad de la medida desde arriba da el límite buscado. Los límites extremos se obtienen de la misma propiedad para $x_n\to\pm\infty$. La continuidad desde abajo y desde arriba se deducen de la aditividad numerable (descomponiendo una sucesión creciente en incrementos disjuntos y usando complementos para la decreciente).

Por aditividad, para $a<b$:

$$P(a<X\le b)=F(b)-F(a).$$

El límite izquierdo $F(x^-)=P(X<x)$ implica $P(X=x)=F(x)-F(x^-)$. Una CDF escalonada caracteriza una ley discreta; cada salto es una masa. Si $F$ es absolutamente continua, $F(x)=\int_{-\infty}^x f(t)dt$ y $F'=f$ casi en todas partes. La sola continuidad de una CDF no garantiza la existencia de densidad. La función de supervivencia es $S(x)=P(X>x)=1-F(x)$. Para colas muy pequeñas es preferible calcularla directamente con `sf` en SciPy, no mediante una resta que puede perder precisión.

**Ejemplo 3.** Supón $X$ con masas $0.2,0.5,0.3$ en $0,1,2$. Entonces $F(x)=0$ si $x<0$, $0.2$ si $0\le x<1$, $0.7$ si $1\le x<2$, y $1$ si $x\ge2$. De aquí, $P(0<X\le2)=1-0.2=0.8$ y $P(0\le X\le2)=1$. Confundir $<$ con $\le$ cambia el resultado discreto. Para una densidad continua estos extremos individuales no afectan la probabilidad.

El cuantil generalizado de orden $u\in(0,1)$ es $Q(u)=\inf\{x:F(x)\ge u\}$. No presupone que $F$ sea estrictamente creciente. La mediana es un cuantil central (puede no ser única como mediana). Para dimensionar un umbral de falsas alarmas $\alpha$, se utiliza $Q(1-\alpha)$; con masas discretas, los saltos pueden impedir que la probabilidad sea exactamente $\alpha$.

## 4. Esperanza, varianza y momentos univariados

La esperanza es una integral respecto a la ley, no la predicción exacta de una próxima observación. Para una función $g$ integrable:

$$E[g(X)]=\sum_k g(k)p(k)\quad\text{o}\quad E[g(X)]=\int_{\mathbb R}g(x)f(x)dx.$$

Esta regla de integración de una función de la variable evita calcular explícitamente la distribución de $g(X)$ para obtener su promedio. Exigimos $E|g(X)|<\infty$ para una esperanza real finita; para funciones no negativas se admite $+\infty$. Si $\mu=E[X]$ y $E[X^2]<\infty$, la varianza es $\sigma^2=E[(X-\mu)^2]$. Expandiendo el cuadrado y aplicando linealidad:

$$\operatorname{Var}(X)=E[X^2]-2\mu E[X]+\mu^2=E[X^2]-\mu^2.$$

Es no negativa y vale cero si y solo si $X=\mu$ casi seguramente (una función no negativa con integral cero es cero casi seguramente). De igual manera $E[aX+b]=a\mu+b$ y $\operatorname{Var}(aX+b)=a^2\sigma^2$. La desviación estándar recupera las unidades de $X$. La varianza poblacional es una propiedad de la ley; la varianza muestral se calcula con datos y tiene incertidumbre. En NumPy `var(ddof=0)` calcula el momento central empírico y `ddof=1` usa el divisor $n-1$. Su interpretación inferencial se estudiará en clases posteriores.

**Ejemplo 4.** Para la ley discreta del ejemplo 3, $E[X]=0.5+0.6=1.1$, $E[X^2]=0.5+1.2=1.7$ y $\operatorname{Var}(X)=1.7-1.21=0.49$. Si cada conteo corresponde a una carga de 2 nC, $Y=2X$ tiene media 2.2 nC y varianza 1.96 nC$^2$. No existe la obligación de que el promedio sea un resultado posible: ningún conteo individual es 1.1.

La función generadora de momentos, cuando existe en un entorno de cero, es $M_X(t)=E[e^{tX}]$. Derivar bajo el signo de esperanza, justificado por integrabilidad exponencial en ese entorno, produce $M_X'(0)=E[X]$ y $M_X''(0)=E[X^2]$. Para una variable discreta no negativa entera también usamos $G_X(z)=E[z^X]$ con $0\le z\le1$; sus derivadas laterales en 1 dan momentos factoriales si son finitos. Estas herramientas simplifican binomial y Poisson. No todas las leyes tienen momentos finitos, y tenerlos todos no asegura que la MGF exista para $t>0$.

## 5. Bernoulli: un ensayo binario

Una variable $X\sim\operatorname{Bernoulli}(p)$ toma los valores 1 y 0 con probabilidades $p$ y $1-p$, $0\le p\le1$. Es la indicadora de un evento: $X=\mathbf 1_A$, con $p=P(A)$. Como $X^2=X$, $E[X]=p$ y $\operatorname{Var}(X)=p-p^2=p(1-p)$. El máximo de la varianza se da en $p=1/2$ porque $p(1-p)=1/4-(p-1/2)^2$. Los extremos $p=0,1$ corresponden a variables constantes.

En un detector binario, el evento puede ser superar un umbral, pero $p$ depende del estado físico, el ruido y el umbral. En la Clase 13 distinguimos $P(+\mid D)$ y $P(D\mid+)$; aquí la variable indicadora $X$ puede tener leyes diferentes según la condición $D$. En clasificación ML, un modelo Bernoulli especifica $P(Y=1\mid x)=p(x)$; una salida sigmoide garantiza valores entre 0 y 1, aunque no garantiza calibración.

**Ejemplo 5.** Para un detector con probabilidad de falsa alarma $0.04$ por ventana, el indicador de alarma bajo ausencia de señal tiene media 0.04 y desviación estándar $\sqrt{0.04(0.96)}\approx0.196$. Si varias ventanas comparten vibración ambiental, cada indicadora puede seguir una Bernoulli marginal, pero la suma no es necesariamente binomial. No confundir una hipótesis sobre marginales con una hipótesis de independencia conjunta.

## 6. Binomial: suma de ensayos independientes

Sean $X_i$ indicadores independientes con la misma probabilidad $p$. El total $K=\sum_{i=1}^n X_i$ tiene ley binomial. Para un patrón particular con $k$ éxitos, la probabilidad es $p^k(1-p)^{n-k}$ por independencia. Hay $\binom nk$ patrones disjuntos con ese conteo, por lo que

$$P(K=k)=\binom nk p^k(1-p)^{n-k},\quad k=0,\ldots,n.$$

La normalización resulta del teorema binomial: $\sum_k\binom nk p^k(1-p)^{n-k}=(p+1-p)^n=1$. La media es $np$ por linealidad. Para la varianza podemos expandir $(\sum_i(X_i-p))^2$: todos los productos cruzados tienen esperanza cero por independencia y quedan $np(1-p)$. Alternativamente, $G(z)=(1-p+pz)^n$; entonces $G'(1)=np$, $G''(1)=n(n-1)p^2$ y $E[K^2]=G''(1)+G'(1)$, lo que reproduce la misma varianza.

**Ejemplo 6.** Se examinan 10 pulsos reales, detectados independientemente con eficiencia 0.8. La probabilidad de detectar exactamente ocho es $\binom{10}8(0.8)^8(0.2)^2=0.301989888$. La probabilidad de detectar al menos nueve es $10(0.8)^9(0.2)+(0.8)^{10}\approx0.37581$. La media es 8 y la varianza 1.6. Una eficiencia constante es una aproximación: si las energías varían y el detector responde de manera diferente, la probabilidad de cada ensayo puede ser distinta. Con probabilidades distintas e independencia aparece la Poisson-binomial, no una binomial común.

Para calcular masas pequeñas usa `scipy.stats.binom.logpmf` y exponencia solo si se necesita la probabilidad. Calcular factoriales enormes o productos de números diminutos puede generar desbordamiento o subdesbordamiento. Una cola $P(K\ge k)$ se calcula como `binom.sf(k-1,n,p)` porque `sf` usa la convención estricta $P(K>x)$. Este desplazamiento de una unidad es frecuente fuente de errores.

## 7. Hipergeométrica: muestreo sin reemplazo

Supongamos una población finita de $N$ componentes, $K$ con una característica, y se seleccionan $n$ al azar sin reemplazo, siendo equiprobables todos los subconjuntos de tamaño $n$. El número $X$ de componentes con la característica tiene ley

$$P(X=k)=\frac{\binom Kk\binom{N-K}{n-k}}{\binom Nn},\quad \max(0,n-(N-K))\le k\le\min(n,K).$$

El numerador cuenta selecciones favorables; el denominador cuenta todas las muestras. La suma del numerador iguala $\binom Nn$ porque cada muestra pertenece a una y solo una clase según $k$ (identidad de Vandermonde). El conteo ordenado da el mismo resultado porque cada subconjunto tiene $n!$ órdenes.

Para deducir la varianza, consideremos indicadores de éxito en cada posición de extracción. Con $p=K/N$, $E[I_i]=p$. Si $i\ne j$ y $N>1$, $E[I_iI_j]=K(K-1)/(N(N-1))$. Por tanto $E[(I_i-p)(I_j-p)]=-p(1-p)/(N-1)$. Sumando términos diagonales y cruzados:

$$E[X]=np,\qquad \operatorname{Var}(X)=np(1-p)\frac{N-n}{N-1}.$$

La corrección de población finita reduce la dispersión. Si $n=N$, el número de éxitos es determinista, mientras una binomial con $0<p<1$ aún tendría varianza positiva. Cuando $n$ es muy pequeño respecto de $N$, la dependencia de las extracciones es débil y puede considerarse una aproximación binomial, cuyo error debe comprobarse.

**Ejemplo 7.** Una caja de 20 sensores tiene 5 defectuosos. Elegimos 8 sin reemplazo. $P(X=2)=\binom52\binom{15}6/\binom{20}8\approx0.39732$. La media es 2 y la varianza $8(0.25)(0.75)(12/19)=18/19\approx0.94737$, mientras la binomial tendría 1.5. El laboratorio A comprueba la diferencia por simulación y compara las probabilidades exactas, sin asumir independencia donde no existe.

## 8. Geométrica y tiempo discreto de espera

Si repetimos ensayos Bernoulli independientes con probabilidad $p>0$, el número $T$ de ensayos hasta el primer éxito, incluyendo el exitoso, cumple

$$P(T=k)=(1-p)^{k-1}p,\quad k=1,2,\ldots.$$

La suma geométrica normaliza la ley. Con $q=1-p$, $P(T>k)=q^k$. Para enteros positivos, $E[T]=\sum_{k\ge0}P(T>k)=1/p$: la identidad se demuestra escribiendo $T=\sum_{k\ge0}\mathbf 1_{\{T>k\}}$ y usando convergencia monótona. La serie $\sum_{k\ge1}kq^{k-1}=1/(1-q)^2$ y su derivada permiten calcular $E[T(T-1)]=2q/p^2$, de donde $\operatorname{Var}(T)=q/p^2$.

La propiedad de falta de memoria se obtiene al dividir colas: $P(T>m+n\mid T>m)=q^{m+n}/q^m=q^n$ si la condición tiene probabilidad positiva. Haber esperado $m$ ensayos fallidos no modifica la ley de los ensayos adicionales, siempre que el mecanismo conserve la misma probabilidad e independencia. Algunos libros definen la geométrica como el número de fallos antes del primer éxito; entonces $G=T-1$, con soporte desde cero y media $q/p$. NumPy `geometric` y SciPy `geom` emplean el soporte desde uno.

**Ejemplo 8.** Un ensayo tiene probabilidad de éxito 0.1. El número medio de ensayos es 10; $P(T>20)=0.9^{20}\approx0.12158$. Si el detector se calienta y su respuesta cambia tras varios ensayos, la memoria nula deja de ser plausible; el problema requeriría probabilidades dependientes del tiempo.

## 9. Poisson: conteos de eventos raros

La ley de Poisson tiene parámetro $\lambda\ge0$ adimensional, que representa el número esperado de eventos en un intervalo especificado:

$$P(N=k)=e^{-\lambda}\frac{\lambda^k}{k!},\quad k=0,1,\ldots.$$

Para $\lambda=0$ la variable es cero casi seguramente. La expansión de $e^\lambda$ demuestra normalización. Para $\lambda>0$,

$$E[N]=e^{-\lambda}\sum_{k=1}^\infty k\frac{\lambda^k}{k!}=\lambda e^{-\lambda}\sum_{j=0}^\infty\frac{\lambda^j}{j!}=\lambda.$$

Análogamente $E[N(N-1)]=\lambda^2$, así $E[N^2]=\lambda+\lambda^2$ y $\operatorname{Var}(N)=\lambda$. La MGF es $\exp(\lambda(e^t-1))$.

**Deducción como límite binomial.** Si $p_n=\lambda/n$, para $k$ fijo,

$$\binom nk(\lambda/n)^k(1-\lambda/n)^{n-k}=\frac{\lambda^k}{k!}\left[\prod_{j=0}^{k-1}(1-j/n)\right]\,(1-\lambda/n)^n(1-\lambda/n)^{-k}.$$

Los tres últimos factores convergen a $1,e^{-\lambda},1$. El límite puntual coincide con la PMF Poisson, que está normalizada; por tanto obtenemos la convergencia de las leyes discretas (también en distancia de variación total: elige una cola límite pequeña y usa convergencia en un conjunto finito). El régimen es muchos ensayos, probabilidades pequeñas y media total fija, no simplemente un $n$ grande con $p$ fijo.

**Ejemplo 9.** Un contador registra una tasa media de $r=4\,\mathrm{s}^{-1}$ durante $\Delta t=0.5\,\mathrm s$. Bajo un proceso homogéneo de Poisson, $\lambda=r\Delta t=2$. La probabilidad de cero eventos es $e^{-2}=0.13534$ y la de al menos tres es $1-e^{-2}(1+2+2^2/2)=0.32332$. La unidad de $r$ es eventos por segundo, la de $\lambda$ es conteo esperado. Si se dobla la ventana manteniendo el régimen estacionario, se duplica la media y la varianza del conteo, no su desviación estándar.

Un proceso de Poisson homogéneo requiere incrementos independientes y estacionarios, con probabilidad $r h+o(h)$ de un evento y $o(h)$ de dos o más en una ventana de longitud $h$ pequeña. Entonces la probabilidad de no tener eventos en $t$ satisface $P_0(t+h)=P_0(t)(1-rh+o(h))$ y $P_0'=-rP_0$ con $P_0(0)=1$. Las otras probabilidades satisfacen $P_k'=r(P_{k-1}-P_k)$; sustituyendo $e^{-rt}(rt)^k/k!$ se verifica la solución, con las condiciones iniciales. En radiación de una gran población con fracción de desintegración despreciable, esta aproximación puede ser razonable. Para una población finita que se agota, la tasa no es constante; los conteos de desintegraciones de núcleos independientes en un intervalo son binomiales en condiciones idealizadas. Tiempo muerto, pulsos superpuestos y fluctuaciones de intensidad también rompen las hipótesis.

## 10. Uniforme continua

Si una variable tiene densidad constante en $[a,b]$ con $b>a$, la normalización impone $c(b-a)=1$, por tanto $f(x)=1/(b-a)$ dentro y cero fuera. La CDF crece linealmente desde cero a uno: $F(x)=(x-a)/(b-a)$ en el intervalo. El cuantil es $a+(b-a)u$. Integrando, $E[X]=(b^2-a^2)/(2(b-a))=(a+b)/2$ y $E[X^2]=(a^2+ab+b^2)/3$. La resta del cuadrado de la media conduce a $\operatorname{Var}(X)=(b-a)^2/12$.

El modelo uniforme puede ser útil para un error de cuantización idealizado: si el paso del convertidor es $\Delta$, y el error de redondeo es aproximadamente uniforme entre $-\Delta/2$ y $\Delta/2$, la desviación estándar es $\Delta/\sqrt{12}$. No se deduce de la mera existencia de un conversor; hace falta que la fase de la señal respecto de la rejilla de cuantización se distribuya suficientemente bien. Una señal constante puede producir un error sistemático, no aleatorio.

**Ejemplo 10.** Para $\Delta=0.01$ V, la desviación idealizada de cuantización es $2.887$ mV. Si el ruido electrónico gaussiano independiente tiene desviación 5 mV, la varianza de la suma es $0.01^2/12+0.005^2$ V$^2$, dando 5.774 mV. La suma no es exactamente uniforme ni exactamente gaussiana; usar una sola familia es una aproximación que debe justificarse.

## 11. Exponencial: tiempo continuo de espera

Para una tasa $r>0$ definimos $T\sim\operatorname{Exp}(r)$ mediante $f(t)=re^{-rt}$ si $t\ge0$ y cero si no. La integral desde cero a infinito es 1. El parámetro de escala es $\theta=1/r$, medido en tiempo. Casella y Berger utilizan una parametrización de escala para la exponencial; aquí elegimos tasa por su significado físico. En NumPy `exponential(scale=1/r)` y SciPy `expon(scale=1/r)` esperan escala, no tasa. La CDF es $1-e^{-rt}$ y la supervivencia $e^{-rt}$.

Por integración por partes, $E[T]=\int_0^\infty tr e^{-rt}dt=1/r$. Repitiendo, $E[T^2]=2/r^2$; por tanto $\operatorname{Var}(T)=1/r^2$. El término de frontera $t^k e^{-rt}$ tiende a cero en infinito para cualquier entero no negativo $k$. Para $t\ge0$, $S(t)=P(T>t)$; la tasa de riesgo es $h(t)=f(t)/S(t)=r$. Si postulamos riesgo constante y supervivencia diferenciable con $S(0)=1$, entonces $S'=-rS$ y la única solución es $e^{-rt}$. La falta de memoria sigue de $S(s+t)/S(s)=S(t)$. Recíprocamente, si una supervivencia positiva, continua, no degenerada cumple esa propiedad, $\log S$ satisface una ecuación aditiva continua; así $\log S(t)=-rt$ para $r>0$.

**Ejemplo 11.** Un núcleo inestable tiene vida media estadística $\tau=2$ s en un modelo exponencial. Entonces $r=0.5\,\mathrm{s}^{-1}$. Su semivida $t_{1/2}$ satisface $e^{-rt_{1/2}}=1/2$, por lo que $t_{1/2}=\ln2/r\approx1.38629$ s. La probabilidad de sobrevivir 4 s es $e^{-2}=0.13534$. Para una población de $N_0$ núcleos independientes, el número esperado de supervivientes es $N_0e^{-rt}$; el número aleatorio de supervivientes es binomial. La ecuación macroscópica de decaimiento describe la esperanza, no cada trayectoria microscópica.

La distribución exponencial también modela el tiempo hasta el siguiente evento de un proceso de Poisson: $P(T>t)=P(N(t)=0)=e^{-rt}$. Los tiempos entre llegadas son independientes bajo las hipótesis del proceso. En un sistema con detector de tiempo muerto no paralizable, una idealización es observar separaciones $\delta+T$ donde $T$ es exponencial; ningún intervalo observado es menor que $\delta$. La exponencial sin desplazamiento no puede reproducir esa característica. Esta será una prueba de diagnóstico en el laboratorio B.

## 12. Distribución normal o gaussiana

La ley $X\sim\mathcal N(\mu,\sigma^2)$, con $\sigma>0$, tiene densidad

$$f(x)=\frac{1}{\sigma\sqrt{2\pi}}\exp\left[-\frac{(x-\mu)^2}{2\sigma^2}\right].$$

Para normalizarla, sea $I=\int_{\mathbb R}e^{-z^2/2}dz$. Por Tonelli, $I^2=\int_{\mathbb R^2}e^{-(x^2+y^2)/2}dxdy$. En coordenadas polares $dxdy=rdrd\phi$, de modo que $I^2=2\pi\int_0^\infty re^{-r^2/2}dr=2\pi$. Como $I>0$, $I=\sqrt{2\pi}$. La sustitución $z=(x-\mu)/\sigma$ normaliza la densidad general.

Para $Z\sim\mathcal N(0,1)$ la media es cero por simetría y la varianza es uno porque $\phi'(z)=-z\phi(z)$; integrar $z^2\phi(z)=-z\phi'(z)$ por partes da $1$. Aplicando transformación afín obtenemos media $\mu$ y varianza $\sigma^2$. La MGF resulta de completar el cuadrado en $tz-z^2/2=-(z-t)^2/2+t^2/2$, luego $M_X(t)=\exp(\mu t+\sigma^2t^2/2)$.

La CDF estándar $\Phi(z)=\int_{-\infty}^z\phi(t)dt$ no tiene primitiva elemental. La probabilidad en un intervalo se calcula como $\Phi((b-\mu)/\sigma)-\Phi((a-\mu)/\sigma)$. Para $\sigma$ se utiliza la desviación, no la varianza, como `scale` en Python. Los porcentajes aproximados 68.27 %, 95.45 % y 99.73 % dentro de una, dos y tres desviaciones corresponden a una normal, no a cualquier distribución.

**Ejemplo 12.** Un voltímetro entrega $X\sim\mathcal N(5,0.02^2)$ V. La probabilidad de salir del intervalo $[4.96,5.04]$ V es $2(1-\Phi(2))\approx0.04550$. Para una falsa alarma unilateral de 0.01 bajo el estado normal, el umbral superior es $5+0.02\Phi^{-1}(0.99)\approx5.04653$ V. Si el voltaje real cambia, esa probabilidad ya no es la tasa base del estado anómalo. Si el ruido tiene colas pesadas, un umbral gaussiano puede producir muchas más falsas alarmas que las previstas. El laboratorio D lo muestra con una mezcla de dos normales de escalas distintas.

## 13. Gamma, Beta y distribuciones complementarias

La gamma extiende la exponencial y permite modelar sumas de esperas positivas. Con forma $\alpha>0$ y tasa $r>0$,

$$f(t)=\frac{r^\alpha}{\Gamma(\alpha)}t^{\alpha-1}e^{-rt},\quad t>0.$$

Aquí $\Gamma(\alpha)=\int_0^\infty u^{\alpha-1}e^{-u}du$. Sustituir $u=rt$ verifica la normalización. Integrar por partes da $\Gamma(\alpha+1)=\alpha\Gamma(\alpha)$, y por el mismo cambio de variable $E[T^k]=\Gamma(\alpha+k)/(r^k\Gamma(\alpha))$ cuando $\alpha+k>0$. De allí $E[T]=\alpha/r$, $\operatorname{Var}(T)=\alpha/r^2$. La exponencial es el caso $\alpha=1$. Si $m$ es un entero positivo y los tiempos exponenciales son independientes con tasa $r$, su suma tiene gamma de forma $m$: la convolución inductiva de $f_m(t)$ con $re^{-rt}$ conduce a $r^{m+1}e^{-rt}\int_0^t u^{m-1}du/\Gamma(m)$, que es la densidad con forma $m+1$. SciPy `gamma(a=alpha,scale=1/r)` utiliza escala.

La distribución Beta, con $a,b>0$, tiene densidad $x^{a-1}(1-x)^{b-1}/B(a,b)$ para $0<x<1$, con $B(a,b)=\int_0^1 x^{a-1}(1-x)^{b-1}dx$. La identidad $B(a,b)=\Gamma(a)\Gamma(b)/\Gamma(a+b)$ se deduce integrando dos gamma de tasa 1 y cambiando variables $s=u+v,x=u/(u+v)$ cuyo Jacobiano absoluto es $s$. Como $E[X^k]=B(a+k,b)/B(a,b)$, la media es $a/(a+b)$ y la varianza $ab/[(a+b)^2(a+b+1)]$. La Beta sirve para modelar magnitudes fraccionarias. En la Clase 19 la utilizaremos como distribución previa sobre una probabilidad de éxito; ahora solo estudiamos su forma y soporte.

**Ejemplo 13.** El tiempo hasta cuatro llegadas independientes exponenciales de tasa 2 s$^{-1}$ tiene media 2 s y varianza 1 s$^2$. Su ley gamma de forma 4 no es exponencial: la tasa de riesgo depende del tiempo. Una fracción modelada mediante Beta(2,5) tiene media $2/7$ y varianza $10/(49\cdot8)\approx0.02551$. En ambos ejemplos los parámetros determinan una ley, pero no fueron estimados a partir de datos reales.

Otras familias: la lognormal es la ley de $e^Z$ cuando $Z$ es normal, útil para cantidades positivas con efectos multiplicativos; la Cauchy presenta colas pesadas y carece de esperanza y varianza finitas; la chi-cuadrado es una gamma con forma $\nu/2$ y tasa $1/2$. La estudiaremos con más detalle al tratar inferencia. La simetría no implica existencia de esperanza: para la Cauchy estándar, $\int_0^R x/(\pi(1+x^2))dx=\log(1+R^2)/(2\pi)$ diverge; cancelar las dos colas como valor principal no define esperanza.

## 14. Transformaciones de variables aleatorias

Para una transformación creciente y diferenciable invertible $Y=g(X)$, $F_Y(y)=F_X(g^{-1}(y))$. Derivando en el interior del rango,

$$f_Y(y)=f_X(g^{-1}(y))\left|\frac{d}{dy}g^{-1}(y)\right|.$$

Para una transformación decreciente se obtiene la misma fórmula por derivar la supervivencia. Si $g$ es diferenciable por tramos y cada rama es monótona e invertible, se suman las contribuciones de las preimágenes regulares; se requiere que las ramas cubran toda la masa salvo conjuntos de medida cero y que no generen átomos adicionales. El factor Jacobiano garantiza que la probabilidad de un intervalo se conserve aunque sus unidades o longitud cambien. En el caso afín $Y=aX+b$, $a\ne0$, se obtiene $f_Y(y)=f_X((y-b)/a)/|a|$.

**Ejemplo 14.** Una componente de velocidad $V\sim\mathcal N(0,s^2)$ y una masa fija $m>0$ determinan $E=mV^2/2$. Para $e>0$ las dos ramas son $v=\pm\sqrt{2e/m}$, con $|dv/de|=1/\sqrt{2me}$. Entonces

$$f_E(e)=\frac{e^{-e/(ms^2)}}{s\sqrt{\pi m e}},\quad e>0.$$

Es una gamma de forma $1/2$ y tasa $1/(ms^2)$. Por tanto $E[E]=ms^2/2$ y $\operatorname{Var}(E)=m^2s^4/2$. La singularidad de densidad cerca de cero es integrable; no hay masa puntual en cero. En un contexto de equilibrio térmico clásico con una componente $s^2=k_BT/m$, la energía media es $k_BT/2$, consistente con equipartición. No se deduce de este ejemplo que cualquier velocidad experimental siga una normal; es una hipótesis física específica. El laboratorio E contrasta la densidad transformada y los momentos con datos simulados.

## 15. Muestreo por transformación inversa

Si $U\sim U(0,1)$ y $Q$ es el cuantil generalizado de una CDF $F$, entonces $Q(U)$ tiene CDF $F$. En efecto, por monotonía y continuidad derecha, $Q(u)\le x$ si y solo si $u\le F(x)$ para $0<u<1$. Por tanto $P(Q(U)\le x)=P(U\le F(x))=F(x)$. Esto permite simular leyes discretas mediante búsqueda acumulada, y continuas mediante inversión analítica o numérica.

**Ejemplo 15.** Si $F(t)=1-e^{-rt}$, despejar $u=F(t)$ conduce a $T=-\log(1-U)/r$. En código usamos `-np.log1p(-u)/r`, que mejora precisión cerca de cero. El generador uniforme de NumPy entrega valores en $[0,1)$; nunca debemos usar $\log(0)$ en una fórmula de muestreo. Comparar dos generadores no significa que producirán las mismas realizaciones, sino que sus leyes coinciden y las estadísticas convergen bajo las hipótesis de muestreo. Una semilla fija permite reproducir un experimento, pero no demuestra la exactitud del modelo físico.

Para un conteo discreto con probabilidades $p_0,p_1,p_2$, calculamos acumuladas $c_0,c_1,1$, y asignamos la primera categoría cuyo acumulado supera $U$ (el caso exacto de frontera es de probabilidad cero bajo la uniforme ideal). Para Monte Carlo, las frecuencias experimentales tienen error aleatorio y deben compararse con las probabilidades teóricas dentro de tolerancias justificadas. El laboratorio F utiliza comparaciones de cuantiles y momentos; la Clase 16 desarrollará formalmente las leyes de convergencia.

## 16. Distribuciones mixtas: umbrales y saturación

Sea $X\sim\mathcal N(0,s^2)$ y un instrumento que reporta $Y=\max(0,X)$. Tenemos $P(Y=0)=P(X\le0)=1/2$. Para $y>0$, $P(Y\le y)=P(X\le y)=\Phi(y/s)$, y para $y<0$ la CDF vale cero. La densidad positiva es $\phi(y/s)/s$, cuya integral sobre $(0,\infty)$ es $1/2$. La masa que falta no es un error de normalización: está concentrada en cero. Un sensor que recorta valores negativos no se comporta como una normal truncada condicional a $X>0$; la truncada descarta observaciones, mientras el recorte conserva observaciones pero altera valores.

**Ejemplo 16.** Para $s=2$ V, $E[Y]=s/\sqrt{2\pi}\approx0.79788$ V y $E[Y^2]=s^2/2=2$ V$^2$, por integración de la mitad positiva de la normal. La varianza es $2-2/\pi\approx1.36338$ V$^2$. Si se descartan los ceros y se analiza la mitad positiva, la media condicional es $1.59577$ V: se obtiene una distribución distinta. Este ejemplo conecta con la rectificación de señales acústicas y con las activaciones ReLU de redes neuronales. Si los ceros provienen además de un umbral instrumental, se debe modelar el mecanismo de observación explícitamente.

## 17. Selección de familias y comprobación física

| Situación idealizada | Ley candidata | Hipótesis que debes contrastar |
|---|---|---|
| Una detección sí/no | Bernoulli | Probabilidad bajo el estado físico indicado |
| Conteo de éxitos de n ensayos | Binomial | n fijo, independencia, misma p |
| Selección de piezas sin reemplazo | Hipergeométrica | Población conocida, muestra uniforme |
| Ensayos hasta un éxito | Geométrica | p constante e independencia |
| Conteos durante una ventana | Poisson | Tasa constante, incrementos independientes, sin tiempo muerto relevante |
| Espera hasta evento | Exponencial | Riesgo constante, ausencia de memoria |
| Espera de varios eventos | Gamma | Llegadas independientes con tasa común en el caso entero |
| Ruido aditivo simétrico | Normal | Colas, escala estable, ausencia de recorte |
| Error de cuantización | Uniforme | Fase aproximadamente uniforme |
| Magnitud fraccionaria | Beta | Soporte entre cero y uno, sin átomos en extremos |

No basta comprobar media y varianza: dos leyes pueden tener los mismos primeros momentos y colas completamente distintas. Por ejemplo, una normal estándar y una uniforme en $[-\sqrt3,\sqrt3]$ tienen media cero y varianza uno, pero la uniforme no produce realizaciones fuera de ese intervalo. La distribución de referencia debe compararse con el mecanismo físico, el soporte, un histograma normalizado, una CDF empírica y cuantiles. En datos discretos, las frecuencias por categoría son comparables a una PMF; en datos continuos, una densidad estimada depende del ancho de los intervalos. Una curva suave no certifica el modelo.

Para conteos de Poisson, el índice de dispersión $D=\operatorname{Var}(N)/E[N]$ vale uno bajo la ley ideal. Si la tasa fluctúa entre ventanas, puede aparecer sobredispersión; si existe tiempo muerto, los conteos pueden estar subdispersos. Un índice cercano a uno es necesario para una Poisson con media positiva, pero no suficiente. Se requiere estudiar independencia temporal, estabilidad de la tasa y comportamiento de las colas. La autocorrelación y la inferencia sobre dispersión serán temas posteriores.

## 18. Conexión con verosimilitud y aprendizaje automático

Si los conteos independientes son $k_i$ con igual parámetro Poisson $\lambda>0$, la probabilidad conjunta de las observaciones es el producto de sus masas. Como función del parámetro se denomina verosimilitud. Su logaritmo es $\ell(\lambda)=\sum_i(k_i\log\lambda-\lambda-\log(k_i!))$. Para $\sum k_i>0$, derivar y resolver $\ell'=\sum k_i/\lambda-n=0$ da $\hat\lambda=\bar k$; la segunda derivada negativa certifica máximo. Si todos los conteos son cero, el máximo en $\lambda\ge0$ está en cero. Esta es una introducción a la estimación de máxima verosimilitud que se formalizará en la Clase 17. La verosimilitud no es una densidad de probabilidad sobre el parámetro; para inferencia bayesiana hace falta una distribución previa.

Para un modelo con ruido normal independiente de varianza común conocida, $Y_i=f_\theta(x_i)+\epsilon_i$, la negativa del logaritmo de la densidad conjunta equivale, salvo constante, a $\sum_i(y_i-f_\theta(x_i))^2/(2\sigma^2)$. Así se recupera la pérdida cuadrática de clases anteriores bajo hipótesis probabilísticas. Si el ruido tiene colas pesadas, es heterocedástico o correlacionado, esa interpretación cambia. Para clasificación binaria, la negativa log-verosimilitud Bernoulli de un ejemplo es $-y\log p-(1-y)\log(1-p)$, que penaliza predicciones seguras incorrectas. En práctica se calcula mediante logits estables, como veremos al estudiar redes neuronales. La elección de pérdida no es arbitraria: expresa una hipótesis sobre los datos y el objetivo.

## 19. Laboratorios y proyecto integrador

El cuaderno `laboratorio.ipynb` contiene seis prácticas: A, binomial e hipergeométrica con conteos exactos; B, aproximación Poisson y tiempos entre eventos; C, decaimiento de una población finita y mezcla de tasas; D, cuantización y alarmas gaussianas; E, transformaciones de energía y distribuciones mixtas; F, simulación inversa y gamma/Beta. Cada práctica formula una predicción, construye simulaciones reproducibles y verifica propiedades con pruebas numéricas. Las tolerancias son pedagógicas, no pruebas de hipótesis ni intervalos de confianza formales. Todos los gráficos y salidas se guardan en el cuaderno ejecutado.

**Proyecto integrador.** Simula 2 000 ventanas de adquisición de 0.25 s con una tasa de eventos físicos de 12 s$^{-1}$. Construye un escenario estacionario y otro donde la tasa alterna aleatoriamente entre 4 y 20 s$^{-1}$ con igual probabilidad por ventana. Separa por ventanas de entrenamiento y prueba antes de estimar el parámetro de Poisson usando la media de entrenamiento. Compara la media, varianza, probabilidad de cero eventos y cola $P(N\ge8)$ entre modelos y frecuencias de prueba. No utilices el conjunto de prueba para ajustar la tasa. Explica cómo dos escenarios con idéntica media teórica pueden diferir en dispersión; identifica por qué las predicciones Poisson fallan en el segundo caso y qué datos reales necesitarías para comprobar si existe variación de tasa. Describe también cómo diseñarías un análisis de tiempos entre eventos si las ventanas tienen ruido compartido. Entrega un gráfico de frecuencias con PMF, un gráfico de CDF y una tabla de resultados con unidades, semilla, supuestos y limitaciones. Los datos son sintéticos y no deben presentarse como mediciones de un detector real.

## 20. Formulario y errores frecuentes

| Ley (parametrización) | Media | Varianza |
|---|---:|---:|
| Bernoulli(p) | $p$ | $p(1-p)$ |
| Binomial(n,p) | $np$ | $np(1-p)$ |
| Hipergeométrica(N,K,n) | $nK/N$ | $np(1-p)(N-n)/(N-1)$ para $N>1$ |
| Geométrica(p), ensayos | $1/p$ | $(1-p)/p^2$ |
| Poisson($\lambda$) | $\lambda$ | $\lambda$ |
| Uniforme(a,b) | $(a+b)/2$ | $(b-a)^2/12$ |
| Exponencial(r), tasa | $1/r$ | $1/r^2$ |
| Normal($\mu,\sigma^2$) | $\mu$ | $\sigma^2$ |
| Gamma($\alpha,r$), tasa | $\alpha/r$ | $\alpha/r^2$ |
| Beta(a,b) | $a/(a+b)$ | $ab/[(a+b)^2(a+b+1)]$ |

Evita intercambiar tasa y escala; confundir densidad con masa; usar `cdf(k)` para una cola superior discreta sin corregir el extremo; asumir que la independencia marginal es suficiente para las sumas; olvidar que la media y varianza cambian de unidades bajo transformaciones; aplicar una normal a conteos pequeños sin verificar; estimar una distribución usando los datos de prueba; y confundir un error estadístico de simulación con un error de redondeo numérico. No calcules varianzas empíricas mediante una diferencia de cuadrados enormes si la dispersión es pequeña comparada con la media: centra primero los datos para reducir cancelación. La función `np.var` es preferible a una expresión ingenua de momentos en ese régimen.

## 21. Glosario y cierre

*Random variable*: variable aleatoria; *probability mass function (PMF)*: función de masa; *probability density function (PDF)*: densidad; *cumulative distribution function (CDF)*: función de distribución acumulada; *survival function*: función de supervivencia; *quantile*: cuantil; *support*: soporte; *expectation*: esperanza; *variance*: varianza; *rate*: tasa; *scale*: escala; *hazard*: tasa de riesgo; *overdispersion*: sobredispersión; *likelihood*: verosimilitud; *censoring/clipping*: censura/recorte (no equivalentes a truncación); *inverse transform sampling*: muestreo por transformación inversa.

Antes de avanzar, comprueba que puedes deducir las distribuciones binomial, hipergeométrica, Poisson y exponencial desde sus hipótesis, normalizar la gaussiana, derivar los momentos de cada familia y aplicar una transformación con dos ramas. Debes poder explicar también por qué la igualdad de media y varianza no prueba una ley Poisson y por qué el ruido gaussiano no queda garantizado por un histograma aparentemente simétrico. Realiza los diez ejercicios propuestos, contrasta las soluciones razonadas y completa la evaluación sobre veinte puntos. El próximo tema será distribuciones multivariadas, esperanza conjunta y covarianza; profundizaremos entonces en la dependencia y en el papel geométrico de las matrices de covarianza.
