# Clase 17 — Estimación estadística, máxima verosimilitud y MAP

**IRBIS ML · Módulo I · Unidad 5**. Duración orientativa: 12–14 horas. Prerrequisitos: clases 05–12 (álgebra, derivadas y optimización), 13–16 (probabilidad y convergencia). Lectura principal: Casella y Berger, *Statistical Inference*, §§6.3, 7.2–7.3 y 10.1. Complementos: Deisenroth et al., §8.3, y Bishop, §2.3.4. Véase [referencias](referencias.md) para distinguir fuentes y ampliaciones.

## 0. Ruta de estudio

Al finalizar podrás construir una familia de modelos probabilísticos para un experimento, deducir estimadores, analizar su sesgo, varianza y error cuadrático medio, verificar si un máximo es global, calcular información de Fisher, reconocer los límites de Cramér–Rao y distinguir MLE de MAP. No confundas conocer la distribución de una medición con conocer sus parámetros. Dedica cuatro horas a los apartados 1–10, tres a 11–19, cuatro a los laboratorios y dos a ejercicios y evaluación. Trabaja primero a mano; después compara con el código. La meta no es memorizar una tabla de estimadores, sino ser capaz de derivarlos para un nuevo problema.

## 1. Del experimento al modelo estadístico

Un instrumento mide una magnitud física desconocida. Escribimos $Y_i=h(t_i;\theta)+\varepsilon_i$, donde $t_i$ es un tiempo conocido, $\theta$ contiene parámetros físicos y $\varepsilon_i$ representa la incertidumbre. El modelo probabilístico especifica una familia $\{P_\theta:\theta\in\Theta\}$ de distribuciones posibles. El conjunto $\Theta$ recoge las restricciones: por ejemplo una tasa de decaimiento debe ser positiva y una probabilidad debe pertenecer a $[0,1]$. El modelo de observación es tan importante como la ecuación física. Un sensor con saturación no genera una muestra normal sin censura; una tasa de conteo que varía entre ventanas no tiene necesariamente una distribución Poisson homogénea.

En el enfoque frecuentista, $\theta$ es fijo y desconocido; las observaciones son aleatorias antes de medirlas. En el bayesiano, se asigna una distribución a $\theta$ para expresar incertidumbre. En ambos casos un único conjunto de datos no permite conocer el error real de un estimador sin información adicional. Una simulación sí permite compararlo con el parámetro generador conocido. No confundas esa comprobación con una validación empírica real.

**Ejemplo 1.** Se mide una resistencia mediante cuatro voltajes a corriente constante $I=0.2\,\mathrm A$: $V=(1.98,2.04,2.00,1.94)\,\mathrm V$. El modelo $V_i=IR+\varepsilon_i$ da $\bar V=1.99\,\mathrm V$. Si el ruido tiene media cero, estimar $R$ por $\bar V/I$ da $9.95\,\Omega$. Si el voltímetro suma un desplazamiento sistemático de $0.1\,\mathrm V$, repetir indefinidamente no elimina el sesgo de $0.5\,\Omega$. La calibración y la estadística no son intercambiables.

## 2. Estadísticos, estimadores y estimaciones

Un estadístico $T(X_1,\dots,X_n)$ es una función medible de los datos que no depende de parámetros desconocidos. Un estimador es un estadístico elegido para aproximar un parámetro o función de parámetros $g(\theta)$. Su realización $t=T(x)$ es la estimación observada. Dos muestras distintas originan estimaciones distintas incluso cuando $\theta$ no cambia. La distribución muestral (Clase 16) permite comparar procedimientos de estimación.

Para una variable de media $\mu$ y varianza $\sigma^2$, son estadísticos $\bar X$, $S^2=\sum_i(X_i-\bar X)^2/(n-1)$ y $X_{(n)}=\max_i X_i$. No lo es $\sum_i(X_i-\mu)^2$ si $\mu$ es desconocida. En un problema vectorial, el estimador puede ser un vector o matriz. El objetivo puede ser distinto del parámetro original: estimar la vida media $\tau=1/r$ de una exponencial, no necesariamente su tasa $r$.

## 3. Sesgo, varianza y error cuadrático medio

Definimos $b_\theta(T)=E_\theta[T]-g(\theta)$ y $\operatorname{MSE}_\theta(T)=E_\theta[(T-g(\theta))^2]$. Siempre que existan segundos momentos, escribimos $T-g=(T-E T)+(E T-g)$. Elevando al cuadrado y tomando esperanza, el término cruzado desaparece porque $E(T-E T)=0$. Por tanto

$$\operatorname{MSE}_\theta(T)=\operatorname{Var}_\theta(T)+b_\theta(T)^2.$$

Para un vector, bajo pérdida euclidiana, $E\|T-\theta\|^2=\operatorname{tr}(\operatorname{Cov}T)+\|E T-\theta\|^2$. Esto separa dos mecanismos: dispersión entre experimentos y error sistemático. Insesgadez no implica baja dispersión; un estimador sesgado puede ofrecer menor riesgo cuadrático en una región de parámetros. Tampoco confundas el MSE de un parámetro con el MSE de predicción de nuevas observaciones: el segundo incluye ruido irreducible y depende del diseño experimental.

**Ejemplo 2.** Si $X_i\sim N(2,4)$, $n=4$, el estimador $T=\bar X$ tiene varianza 1 y MSE 1. Para $T_a=0.8\bar X$, $E T_a=1.6$, sesgo $-0.4$, varianza $0.64$ y MSE $0.80$. Con $\mu=10$, el mismo procedimiento da sesgo $-2$, MSE $4.64$: reducir hacia cero no es gratis. La Figura 1 reproduce el fenómeno mediante experimentos independientes.

![Comparación de sesgo, varianza y MSE para estimadores contraídos](figuras/01-sesgo.png)

## 4. Consistencia y eficiencia

Una sucesión $T_n$ es consistente si $P_\theta(|T_n-g(\theta)|>\epsilon)\to0$ para todo $\epsilon>0$. Si su MSE tiende a cero, Markov aplicado al cuadrado implica consistencia: $P(|T_n-g|>\epsilon)\leq \operatorname{MSE}(T_n)/\epsilon^2$. La recíproca no vale en general: una variable que vale $n$ con probabilidad $1/n$ y cero en otro caso converge en probabilidad a cero pero su MSE es $n$.

Para muestras IID con media finita y varianza finita, $E\bar X=\mu$, $\operatorname{Var}\bar X=\sigma^2/n$, de modo que $\bar X$ es consistente. En cambio $T_n=X_1$ es insesgado para cada $n$, pero no mejora con más observaciones. La eficiencia compara varianzas entre estimadores insesgados de un mismo objetivo y modelo, o compara distribuciones asintóticas bajo condiciones apropiadas. No hay una noción universal de mejor estimador sin especificar la pérdida y la clase de procedimientos. Los estimadores de parámetros de frontera pueden tener tasas de convergencia distintas de $1/\sqrt n$.

## 5. Método de los momentos

Si el modelo tiene $d$ parámetros, el método clásico iguala $d$ momentos poblacionales $m_k(\theta)=E_\theta[X^k]$ con momentos empíricos $\hat m_k=n^{-1}\sum_i X_i^k$. Buscamos resolver el sistema $m(\theta)=\hat m$. Cuando la aplicación de momentos es invertible y continua localmente y los momentos empíricos convergen, la solución correspondiente es consistente (por el teorema de aplicación continua). Si no hay identificación por momentos, múltiples soluciones pueden producir los mismos momentos. Si el momento no existe, el procedimiento carece de esa justificación. Las ecuaciones pueden dar valores fuera de $\Theta$ en muestras pequeñas. En modelos sobreidentificados se minimiza una discrepancia ponderada de momentos, una ampliación que no desarrollaremos aquí.

**Ejemplo 3.** Para $X\sim U(0,\theta)$, $E X=\theta/2$. Por tanto $\hat\theta_{MM}=2\bar X$. Con mediciones $x=(1,2,4,5)$, $\bar x=3$, estimación 6. El estimador tiene media $\theta$ y varianza $4(\theta^2/12)/n=\theta^2/(3n)$. El máximo observado, como veremos, usa de manera más eficiente la información del soporte.

**Ejemplo 4.** Para Gamma de forma $a$ y escala $s$, $E X=as$ y $\operatorname{Var}X=as^2$. Con $\bar x=6$ y varianza empírica con divisor $n$ igual a 12, $s=12/6=2$ y $a=6^2/12=3$. Si la dispersión observada es cero, este sistema no proporciona una solución Gamma finita con ambos parámetros positivos. Los momentos se deben calcular con unidades coherentes: $s$ tiene las unidades de $X$, $a$ no tiene unidades.

## 6. Verosimilitud: datos fijos, parámetros variables

Para datos independientes de densidades o masas $p_\theta(x_i)$, definimos $L(\theta;x)=\prod_i p_\theta(x_i)$ y $\ell=\log L=\sum_i\log p_\theta(x_i)$. La distribución se normaliza sobre los datos para cada parámetro; la verosimilitud no tiene por qué integrar uno sobre los parámetros. Para datos dependientes se requiere la densidad conjunta, no el producto de marginales. Con covariables fijas se usa $p(y_i\mid t_i;\theta)$, que puede cambiar con $t_i$. Las densidades pueden superar 1 y poseen unidades inversas a las de la variable. La comparación de parámetros en la misma familia y para los mismos datos sigue siendo válida.

La función de pérdida negativa $-\ell$ convierte maximización en minimización, y permite sumar en vez de multiplicar números muy pequeños. El logaritmo es estrictamente creciente donde $L>0$, de modo que los maximizadores coinciden. Una verosimilitud cero corresponde a log-verosimilitud $-\infty$; no es legítimo eliminar esa condición. Multiplicar $L$ por una función positiva de los datos que no dependa de $\theta$ no altera el MLE. Para comparar modelos con escalas de ruido diferentes, no se deben descartar términos que sí dependan de los parámetros.

## 7. Máxima verosimilitud y verificación del óptimo

$\hat\theta_{ML}\in\arg\max_{\theta\in\Theta}\ell(\theta)$. Si el óptimo es interior y diferenciable, el score $U=\nabla\ell$ se anula. Esta condición solo es necesaria; comprueba concavidad, fronteras, posibles óptimos múltiples y existencia. Un Hessiano negativo definido en un punto estacionario garantiza máximo local estricto; la concavidad sobre un dominio convexo hace global el máximo estacionario. En una familia con soporte dependiente de $\theta$, la derivada interior puede no detectar el máximo en frontera. Un algoritmo que devuelve éxito no garantiza identificación ni máximo global.

**Ejemplo 5 (Bernoulli).** Para $n$ ensayos con $k$ éxitos, $\ell(p)=k\log p+(n-k)\log(1-p)$. Si $0<k<n$, $\ell'=k/p-(n-k)/(1-p)$, así que $k(1-p)=(n-k)p$, $\hat p=k/n$. La segunda derivada es $-k/p^2-(n-k)/(1-p)^2<0$. Si $k=0$ o $k=n$, el máximo se obtiene en 0 o 1, respectivamente, interpretando los términos límite. Para 3 éxitos de 10, $\hat p=0.3$, varianza $p(1-p)/10$ bajo el modelo. La Figura 2 muestra cómo cambia la anchura de la log-verosimilitud con el número de ensayos manteniendo la proporción.

![Log-verosimilitudes Bernoulli relativas para diferentes tamaños muestrales](figuras/02-verosimilitud.png)

## 8. Modelos de conteo y tiempo de espera

**Ejemplo 6 (Poisson con exposición).** Si $N_i\sim\mathrm{Pois}(rt_i)$, independientes, con $t_i>0$ y tasa común $r$, entonces $\ell=\sum_i[N_i\log r+N_i\log t_i-rt_i-\log(N_i!)]$. Derivando, $U=\sum_i N_i/r-\sum_i t_i$. Por tanto $\hat r=\sum N_i/\sum t_i$. La curvatura es negativa cuando hay algún evento. Para conteos $(2,5,3)$ en ventanas $(1,2,1)\,\mathrm s$, la tasa es $10/4=2.5\,\mathrm{s}^{-1}$. Promediar las tasas de las ventanas sin ponderar daría $(2+2.5+3)/3=2.5$ en este ejemplo por coincidencia; con conteos $(1,8,1)$ resulta $2$ frente a $2.5$. El total de conteos es Poisson de media $r\sum t_i$, por lo que $\operatorname{Var}(\hat r)=r/\sum t_i$. La exposición total, no el número de ventanas por sí solo, determina la precisión ideal.

**Ejemplo 7 (exponencial).** Para tiempos de espera completos $X_i\sim\operatorname{Exp}(r)$, $\ell=n\log r-r\sum x_i$. Se obtiene $\hat r=n/\sum x_i$, y por equivariancia del MLE, $\hat\tau=\bar X$ para la media $\tau=1/r$. Con tiempos $(0.2,0.4,0.6,0.8)\,\mathrm s$, $\hat r=2\,\mathrm{s}^{-1}$ y $\hat\tau=0.5\,\mathrm s$. Dado que $S=\sum X_i\sim\mathrm{Gamma}(n,r)$ (tasa), para $n>1$, $E(1/S)=r/(n-1)$ por integración de la densidad Gamma. Entonces $E\hat r=nr/(n-1)$; $(n-1)/S$ es insesgado. Para $n>2$, $E(1/S^2)=r^2/[(n-1)(n-2)]$. Las propiedades de insesgadez no se conservan bajo transformaciones no lineales, aunque la maximización sí se transforma bajo biyecciones. No uses estos estimadores sin ajuste si el detector pierde pulsos o existe censura.

## 9. Normal: media y varianza por MLE

Sea $X_i\sim N(\mu,v)$ IID, $v=\sigma^2>0$. La log-verosimilitud es

$$\ell(\mu,v)=-\frac n2\log(2\pi v)-\frac{1}{2v}\sum_i(x_i-\mu)^2.$$

Para $v$ fijo, $\partial_\mu\ell=\sum(x_i-\mu)/v=0$ conduce a $\hat\mu=\bar x$; la segunda derivada $-n/v<0$ garantiza máximo. Sustituimos en la verosimilitud perfilada, con $Q=\sum(x_i-\bar x)^2$. $\partial_v\ell=-n/(2v)+Q/(2v^2)$, de donde $\hat v_{ML}=Q/n$. Para $Q>0$, la derivada cambia de positiva a negativa en ese punto y la solución es global. Si $Q=0$, la verosimilitud no está acotada cuando $v\downarrow0$; no hay MLE positivo finito. La varianza muestral insesgada $S^2=Q/(n-1)$ no es el MLE.

**Demostración del sesgo.** La identidad $Q=\sum(X_i-\mu)^2-n(\bar X-\mu)^2$ se obtiene expandiendo y usando $\sum(X_i-\bar X)=0$. La esperanza es $n v-n(v/n)=(n-1)v$. De aquí $E\hat v_{ML}=(1-1/n)v$. Para observaciones normales, $Q/v\sim\chi^2_{n-1}$ (resultado de distribución muestral de la normal, obtenido proyectando un vector normal estándar sobre el complemento de $\mathbf1$). Su varianza es $2(n-1)$. Luego $\operatorname{MSE}(\hat v_{ML})=v^2(2n-1)/n^2$, frente a $2v^2/(n-1)$ para $S^2$. El estimador $Q/(n+1)$ minimiza el MSE dentro de los estimadores $cQ$: derivando $v^2[2c^2(n-1)+(c(n-1)-1)^2]$ se obtiene $c=1/(n+1)$.

**Ejemplo 8.** Para $x=(1,2,3,4)$, $\bar x=2.5$, $Q=5$. El MLE de varianza vale $1.25$, el insesgado $1.6667$, y el de menor MSE en la familia $cQ$ vale 1. No podemos declarar cuál está más cerca de la varianza verdadera de este conjunto sin conocerla. La figura muestra riesgos calculados mediante repetición simulada del experimento.

![MSE de tres estimadores de varianza normal](figuras/03-varianza.png)

## 10. Identificación, suficiencia y un modelo no regular

Identificación significa que parámetros distintos originan distribuciones distintas. Para un sensor con $E Y=ab$ y ruido fijo, pares $(a,b)$ de igual producto son indistinguibles: sin observaciones adicionales solo el producto es identificable. La suficiencia es otro concepto: un estadístico es suficiente si la distribución condicional de los datos dado el estadístico no depende del parámetro. En familias dominadas, el teorema de factorización de Neyman–Fisher caracteriza la suficiencia mediante $p_\theta(x)=g_\theta(T(x))h(x)$. Para Poisson de igual exposición, el total es suficiente porque toda dependencia de $r$ aparece en el total; para normal de media y varianza desconocidas, $(\sum X_i,\sum X_i^2)$ es suficiente. Este teorema se utiliza sin prueba general de teoría de medida.

**Ejemplo 9 (uniforme).** Para $X_i\sim U(0,\theta)$, $L(\theta)=\theta^{-n}$ si $\theta\geq M=\max x_i$ y cero en otro caso (convención de densidad en los extremos). En $\theta\geq M$ es decreciente; $\hat\theta_{ML}=M$. Su CDF es $P(M\leq m)=(m/\theta)^n$ para $0\leq m\leq\theta$. Derivando se obtiene $f_M=n m^{n-1}/\theta^n$. Por integración, $E M=n\theta/(n+1)$, $E M^2=n\theta^2/(n+2)$; el estimador corregido $(n+1)M/n$ es insesgado con varianza $\theta^2/[n(n+2)]$. Comparado con el método de momentos, la razón de varianzas es $3/(n+2)$. Además $P[n(1-M/\theta)>z]=(1-z/n)^n\to e^{-z}$ para $z\geq0$. El límite es exponencial, no normal: es un contraejemplo concreto a aplicar indiscriminadamente el TCL al MLE.

![Distribución del estimador de frontera y comparación de errores](figuras/04-uniforme.png)

## 11. Score e información de Fisher

Para un parámetro escalar interior y densidad diferenciable con soporte fijo, suponemos que se puede intercambiar derivación e integración y que los momentos necesarios son finitos. El score de una observación es $U_1(\theta)=\partial_\theta\log p_\theta(X)$. Su esperanza es cero: $E U_1=\int \partial_\theta p_\theta(x)\,dx=\partial_\theta1=0$. La información de Fisher es $I_1=E U_1^2$. Si podemos diferenciar una segunda vez,

$$\partial_\theta^2\log p=\frac{\partial_\theta^2p}{p}-\left(\frac{\partial_\theta p}{p}\right)^2.$$

Integrando contra $p$, el primer término desaparece y $I_1=-E[\partial_\theta^2\log p]$. En observaciones independientes, el score total es suma y sus términos cruzados tienen esperanza cero, de modo que $I_n=\sum_i I_i$ (IID: $nI_1$). La información observada $J(\theta;x)=-\partial_\theta^2\ell(\theta;x)$ puede ser diferente de la esperada $I_n(\theta)$. En modelos multivariados, $I=E[UU^T]$, semidefinida positiva porque $v^T I v=E[(v^TU)^2]\geq0$.

**Ejemplo 10.** Para Poisson de exposición $t$, $U=N/r-t$, $I=t/r$. La información tiene unidades $\mathrm s^2$ si $r$ está en $\mathrm s^{-1}$. La información total es $T/r$, con $T=\sum t_i$. Para Bernoulli con $0<p<1$, $U=(X-p)/[p(1-p)]$ y $I_1=1/[p(1-p)]$. La información no es entropía ni número de datos: mide sensibilidad local de la distribución respecto al parámetro. Cambiar unidades o reparametrizar modifica su valor de acuerdo con la regla de la cadena; para $\theta=g(\eta)$, $I_\eta=g'(\eta)^2 I_\theta$.

## 12. Cota de Cramér–Rao: demostración

Sea $T$ un estimador de esperanza diferenciable $m(\theta)=E_\theta T$. Bajo las hipótesis regulares anteriores y la diferenciación bajo la integral también para $T$, $m'=E[TU]$. Como $E U=0$, $m'=\operatorname{Cov}(T,U)$. Cauchy–Schwarz (Clase 15) da $(m')^2\leq\operatorname{Var}(T)I_n$. Si $I_n>0$,

$$\operatorname{Var}(T)\geq\frac{[m'(\theta)]^2}{I_n(\theta)}.$$

Para un estimador insesgado de $g(\theta)$, $m'=g'$. Si $g(\theta)=\theta$, obtenemos $\operatorname{Var}(T)\geq 1/I_n$. Hay igualdad cuando $T-m=c(\theta)U$ casi seguramente. Un estimador sesgado puede tener varianza menor que $1/I_n$ sin contradecir el teorema. El MSE suma el sesgo cuadrático; el límite no es universal para cualquier estimador. En el caso vectorial insesgado, con $I$ invertible, $\operatorname{Cov}(T)\succeq I^{-1}$: $E[(T-\theta)U^T]=I_d$ por diferenciación; la covarianza de $T-\theta-I^{-1}U$ es $\operatorname{Cov}(T)-I^{-1}$ y es semidefinida positiva. Esta prueba presupone que $\theta$ se estima como vector completo; con parámetros de molestia no basta invertir una única entrada de Fisher.

**Ejemplo 11.** Para conteo Poisson anterior, $\operatorname{Var}(\hat r)=r/T=1/I$, por lo que alcanza la cota. Si $r=3\,\mathrm s^{-1}$ y $T=20\,\mathrm s$, la varianza mínima es $0.15\,\mathrm s^{-2}$ y la desviación estándar $0.3873\,\mathrm s^{-1}$. Para la uniforme del apartado 10, el soporte cambia; derivar ignorando la frontera da $E U=-n/\theta\ne0$ y la demostración falla. No es una violación del teorema. La Figura 5 compara simulación y cota en modelos regulares.

![Varianza empírica de la tasa Poisson frente a Cramér–Rao](figuras/05-fisher.png)

## 13. Comportamiento asintótico del MLE

Bajo identificación, regularidad, consistencia del MLE interior, información finita y positiva y control uniforme local de las derivadas, la expansión del score alrededor de $\theta_0$ produce

$$0=U_n(\hat\theta)=U_n(\theta_0)+\ell_n''(\tilde\theta)(\hat\theta-\theta_0).$$

Reordenando, $\sqrt n(\hat\theta-\theta_0)=[-\ell_n''(\tilde\theta)/n]^{-1}U_n(\theta_0)/\sqrt n$. Por TCL, el último factor converge en distribución a $N(0,I_1)$; por la ley de los grandes números y control local, el primer factor converge en probabilidad a $1/I_1$. Slutsky da $\sqrt n(\hat\theta-\theta_0)\Rightarrow N(0,I_1^{-1})$. Esta derivación explica el resultado, no demuestra las hipótesis generales de consistencia ni las condiciones de uniformidad para toda familia. En dimensión mayor se sustituye la segunda derivada por el Hessiano integrado a lo largo del segmento. El resultado es asintótico: no exige normalidad exacta en muestras pequeñas y no asegura que los momentos converjan sin condiciones adicionales. Si el modelo está mal especificado, la covarianza puede adoptar una forma sándwich; no la desarrollaremos aquí.

## 14. Verosimilitud gaussiana y mínimos cuadrados

Sean $y=A\theta+\varepsilon$, $\varepsilon\sim N(0,C)$, con $C$ conocida y definida positiva. La pérdida negativa es

$$-\ell(\theta)=\tfrac12(y-A\theta)^TC^{-1}(y-A\theta)+\tfrac12\log\det C+\tfrac n2\log(2\pi).$$

Para $C=\sigma^2 I$, minimizarla equivale a minimizar suma de cuadrados; con varianzas desiguales o ruido correlacionado se usa la métrica $C^{-1}$. Derivando (Clase 10), $\nabla(-\ell)=-A^TC^{-1}(y-A\theta)$ y Hessiano $A^TC^{-1}A=I(\theta)$. Si $A$ tiene rango columna completo, las ecuaciones normales dan $\hat\theta=(A^TC^{-1}A)^{-1}A^TC^{-1}y$. En implementación blanquea mediante Cholesky $C=LL^T$ y resuelve mínimos cuadrados de $L^{-1}A$ y $L^{-1}y$, sin construir inversas explícitas. El estimador es insesgado y su covarianza es $(A^TC^{-1}A)^{-1}$, por transformación lineal de la gaussiana. Si hay columnas redundantes, Fisher es singular y una restricción o prior puede seleccionar una solución sin crear información experimental adicional.

**Ejemplo 12.** Caída libre desde reposo: $y_i=g t_i^2/2+\varepsilon_i$ y $z_i=t_i^2/2$. Con errores de varianza conocida $\sigma_i^2$, $\hat g=\sum z_i y_i/\sigma_i^2\,/\sum z_i^2/\sigma_i^2$. Para $t=(1,2)\,\mathrm s$, $y=(5,19)\,\mathrm m$ y $\sigma=(0.1,0.5)\,\mathrm m$, el numerador es $250+152=402$, denominador $25+16=41$, resultado $9.80488\,\mathrm{m/s^2}$. Desviación estándar teórica $1/\sqrt{41}=0.15617\,\mathrm{m/s^2}$. Sin ponderación se obtiene $40.5/4.25=9.52941$. Un experimento puede tener observaciones de distinta calidad; aquí el modelo describe el ruido explícitamente.

![Ajuste físico y distribución de estimadores con ruido heterogéneo](figuras/06-calibracion.png)

## 15. Funciones de pérdida y modelo del ruido

La pérdida cuadrática no es una ley universal de la naturaleza. Si $\varepsilon$ tiene densidad Laplace $p(e)=\exp(-|e|/b)/(2b)$, la pérdida negativa con $b$ fijo equivale a suma de valores absolutos. Para una localización $\mu$ sin covariables, la mediana minimiza esa suma: entre puntos ordenados, la pendiente es el número de observaciones a la izquierda menos el número a la derecha, por lo que cambia de signo en la mediana. Con un número par de puntos, cualquier valor entre las dos centrales minimiza la pérdida. Un modelo Poisson para conteos $n_i$ de medias positivas $\lambda_i(\theta)$ da pérdida $\sum[\lambda_i-n_i\log\lambda_i+\log(n_i!)]$. En clasificación Bernoulli, la pérdida negativa media es $-n^{-1}\sum[y_i\log p_i+(1-y_i)\log(1-p_i)]$, que conoceremos como entropía cruzada binaria. La elección de familia de ruido determina la penalización y qué observaciones influyen más en el ajuste.

**Ejemplo 13.** Medidas $(9.8,9.9,10.0,10.1,30)$ de una magnitud con una lectura atípica: media $13.96$, mediana $10.0$. La mediana puede ser robusta frente a contaminación, pero si el modelo normal limpio es correcto, la media es más eficiente para estimar su centro. Un método robusto no autoriza eliminar eventos físicos reales. En señales acústicas, una amplitud excepcional puede ser señal o interferencia; la decisión exige contrastes instrumentales, no solo una regla estadística.

## 16. Estimación MAP: derivación y regularización

Ahora consideramos $\theta$ aleatorio en el modelo bayesiano, con prior $\pi(\theta)$ y posterior $p(\theta\mid x)=L(\theta;x)\pi(\theta)/p(x)$. Como $p(x)=\int L\pi\,d\theta$ no depende de $\theta$ y debe ser finito y positivo, $\hat\theta_{MAP}$ maximiza la densidad posterior o minimiza $-\ell(\theta)-\log\pi(\theta)$. Es un estimador puntual, no la distribución posterior completa. El prior expresa información o una hipótesis anterior a los datos; un prior inadecuado puede dominar muestras pequeñas. En una parametrización continua, el modo no es invariante bajo transformaciones no lineales porque la densidad incluye el Jacobiano. MLE sí es equivariante bajo biyecciones (y con formulación adecuada, bajo perfiles de funciones no biyectivas). Un prior uniforme en una coordenada no es necesariamente uniforme en otra.

**Ejemplo 14 (Beta–Bernoulli).** Sea $p\sim\operatorname{Beta}(a,b)$, $a,b>0$. Con $k$ éxitos, el posterior es proporcional a $p^{a+k-1}(1-p)^{b+n-k-1}$. Por identificación de densidades, es Beta$(a+k,b+n-k)$. Si ambos parámetros posteriores superan 1, la derivada logarítmica da modo $(a+k-1)/(a+b+n-2)$. La media posterior es $(a+k)/(a+b+n)$, distinta del MAP en general. Si uno de los parámetros posteriores es menor o igual a 1, analiza las fronteras, y si ambos son menores que 1 la densidad diverge en ambos extremos; no uses la fórmula interior. Para $a=2,b=8,k=3,n=5$, posterior Beta$(5,10)$, MLE $0.6$, MAP $4/13\approx0.30769$, media $1/3$. La diferencia expresa una combinación de evidencia anterior y datos nuevos, no una corrección universal del MLE.

![Prior, verosimilitud relativa y posterior de una probabilidad](figuras/07-map.png)

## 17. Prior normal, Ridge y diferencia entre modo y media

**Ejemplo 15.** Para $X_i\mid\mu\sim N(\mu,\sigma^2)$ y prior $\mu\sim N(m_0,\tau^2)$, el exponente posterior es $-\tfrac12[n(\mu-\bar x)^2/\sigma^2+(\mu-m_0)^2/\tau^2]$ más constantes. Completando cuadrados: precisión posterior $v_*^{-1}=n/\sigma^2+1/\tau^2$, media $m_*=v_*(n\bar x/\sigma^2+m_0/\tau^2)$. El posterior es normal, de modo que MAP y media coinciden. Si $n=4,\sigma^2=4,m_0=0,\tau^2=1,\bar x=2$, $v_*=1/2$ y $m_*=1$. El MLE es 2; el prior reduce la estimación hacia cero. El MSE frecuentista de este MAP depende de la verdadera $\mu$: la distribución posterior no es la distribución muestral del estimador.

En el modelo lineal gaussiano con ruido de varianza $\sigma^2$ y prior $\theta\sim N(0,\tau^2 I)$, multiplicar la pérdida posterior por $2\sigma^2$ lleva a $\|y-A\theta\|^2+\lambda\|\theta\|^2$, $\lambda=\sigma^2/\tau^2$. Es Ridge (Clase 08 y 12), y si se usa la pérdida media, el coeficiente se divide por $n$. Una prior Laplace independiente produce regularización L1 con otra escala. En una regresión física, penalizar sin escalar parámetros de diferentes unidades no tiene interpretación simple. Se pueden usar priors centrados en valores físicamente conocidos y covarianzas acordes con sus unidades; no impongas una penalización arbitraria a un intercepto. La Figura 8 ilustra cómo cambia el riesgo al variar la intensidad del prior y su centro.

![Riesgo cuadrático de MAP gaussiano con prior centrado y desplazado](figuras/08-riesgo.png)

## 18. Estimadores bayesianos y decisión

Dada la posterior, la acción $a$ que minimiza pérdida cuadrática posterior $E[(\theta-a)^2\mid x]$ es $a=E[\theta\mid x]$, como vimos en la Clase 15. Prueba: expandir alrededor de la media posterior y el término cruzado desaparece. Para pérdida absoluta, una mediana posterior minimiza el riesgo; se verifica por la derivada izquierda y derecha de $E|\theta-a|$ o sus subgradientes. En un problema discreto con pérdida 0–1, el modo minimiza riesgo porque $R(a)=1-P(\theta=a\mid x)$. Para un parámetro continuo, la pérdida 0–1 puntual tiene riesgo 1 para toda acción si la densidad es continua, por lo que no justifica directamente MAP; se puede aproximar por pérdidas de vecindad pequeña bajo condiciones de regularidad. Reportar una media, un modo o una mediana sin especificar el objetivo oculta la decisión que se tomó. La Clase 19 tratará la inferencia posterior y predictiva de manera más completa.

## 19. Diseño experimental, incertidumbre e identificabilidad

**Ejemplo 16.** Un sensor mide $y=a+b t+\varepsilon$ con $\varepsilon\sim N(0,\sigma^2)$. Fisher es $\sigma^{-2}\begin{pmatrix}n&\sum t_i\\\sum t_i&\sum t_i^2\end{pmatrix}$. El determinante es $n\sum(t_i-\bar t)^2/\sigma^4$. Si todos los tiempos son iguales, vale cero; no se puede separar intercepto y pendiente. La entrada de covarianza para $b$ es $\sigma^2/\sum(t_i-\bar t)^2$. Con $t=(0,1,2)$ y $\sigma=0.1$, varianza $0.005$; con $t=(0,0.1,0.2)$, varianza $0.5$, cien veces mayor aun con el mismo número de registros. Este argumento explica por qué conviene diseñar mediciones que exciten distintas direcciones de parámetros. No siempre conviene ampliar tiempos si el modelo deja de ser válido: la incertidumbre estadística y el error de modelo deben estudiarse juntos.

Para una investigación con señales de plantas, ventanas de una misma planta no son unidades independientes automáticamente. La Clase 16 mostró la reducción de tamaño efectivo por ruido común. Si se usa una verosimilitud IID ignorando esa dependencia, se puede sobreestimar la información y subestimar la incertidumbre. Separa entrenamiento y prueba por planta o unidad experimental cuando el objetivo es generalizar a nuevas plantas. El ejemplo es metodológico y no afirma que una distribución concreta describa emisiones reales sin mediciones.

## 20. Laboratorios y proyecto integrador

Abre el [laboratorio](laboratorio.ipynb) y reproduce los seis bloques: A, riesgo de estimadores y verosimilitud binomial; B, varianza normal y frontera uniforme; C, tasas de conteo y Fisher; D, calibración gravitatoria con mínimos cuadrados ponderados; E, estimación Beta–Bernoulli y MAP normal; F, identificación experimental, verosimilitud y robustez. Las ocho figuras incluidas aquí se exportan de sus resultados. Todos los datos son sintéticos y usan semillas reproducibles. Analiza los tamaños de muestra, el número de repeticiones y el error Monte Carlo; una aproximación gráfica no sustituye una demostración. Como proyecto, diseña un experimento de calibración de una tasa o constante física con dos niveles de ruido. Define la familia de observación y unidades, construye MLE y MAP con un prior justificado, simula al menos 300 experimentos independientes, calcula sesgo, varianza, MSE, y compara con una cota de Fisher si corresponde. Reserva una muestra de prueba independiente para evaluar predicción; no elijas el prior consultando el parámetro verdadero de los datos de prueba. Entrega un informe con supuestos, ecuaciones, figuras y limitaciones. Luego resuelve los [ejercicios](ejercicios.ipynb), contrasta con las [soluciones](soluciones.ipynb) y realiza la [evaluación](evaluacion.md).

## 21. Formulario y errores frecuentes

| Concepto | Expresión | Condición |
|---|---|---|
| Riesgo cuadrático | varianza + sesgo al cuadrado | segundo momento finito |
| Método de momentos | $m(\theta)=\hat m$ | momentos e identificación |
| MLE | $\arg\max\ell$ | comprobar dominio y fronteras |
| MAP | $\arg\max(\ell+\log\pi)$ | posterior bien definida |
| Fisher | $E[UU^T]$ | regularidad y score cuadrado integrable |
| Cramér–Rao | $1/I_n$ | escalar, insesgado, regular |
| Poisson con exposición | $\sum N_i/\sum t_i$ | independencia y tasa común |
| Normal, varianza MLE | $Q/n$ | media desconocida, $Q>0$ |
| Gaussiana ponderada | $\arg\min\|L^{-1}(y-A\theta)\|^2$ | covarianza conocida |
| Ridge como MAP | $\lambda=\sigma^2/\tau^2$ | objetivo como suma, prior normal |

Errores frecuentes: tratar $L$ como densidad de parámetros; confundir varianza del estimador con varianza de los datos; declarar consistencia a partir de insesgadez; omitir restricciones de soporte; aplicar Cramér–Rao a uniformes o parámetros en frontera sin verificar hipótesis; confundir Fisher esperada con Hessiano observado; comparar MLE y MAP usando solo la pérdida de entrenamiento; asumir que un prior recupera información ausente; interpretar un MSE bajo como prueba de identificación; usar una matriz inversa explícita en lugar de resolver sistemas; trasladar una escala de regularización entre pérdidas sumadas y promediadas sin ajustar su coeficiente.

## 22. Glosario y cierre

*Estimator*: estimador; *estimate*: estimación; *bias*: sesgo; *sampling distribution*: distribución muestral; *consistency*: consistencia; *likelihood*: verosimilitud; *score*: derivada de la log-verosimilitud; *Fisher information*: información de Fisher; *prior*: distribución previa; *posterior*: distribución posterior; *nuisance parameter*: parámetro de molestia; *identifiability*: identificabilidad; *risk*: esperanza de una pérdida; *shrinkage*: contracción hacia un objetivo; *regularization*: regularización. La Clase 18 estudiará intervalos de confianza y contrastes de hipótesis: cómo pasar de un valor estimado a una afirmación cuantificada sobre su incertidumbre y cómo controlar errores de decisión repetidos.
