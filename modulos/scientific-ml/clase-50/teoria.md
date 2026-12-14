# Clase 50 — Sistemas dinámicos y Neural ODEs

**IRBIS ML · Módulo V · Unidad 26 · Nivel universitario**

## 0. Ruta de aprendizaje

Tiempo sugerido: 13 horas (4 de teoría y demostraciones, 2 de ejercicios, 4 de laboratorio, 2 de proyecto y 1 de evaluación). Requisitos: cálculo multivariable, autovalores, diferenciación automática, redes residuales (Clase 41), inferencia de parámetros y PINNs (Clase 49). Recuperaremos la mecánica clásica para estudiar redes que aprenden la evolución temporal en lugar de aproximar exclusivamente una función de posición y tiempo.

Al finalizar podrás definir un estado, construir su campo vectorial, distinguir mapa discreto de flujo, derivar las sensibilidades y el adjunto, entrenar una Neural ODE integrando su campo y diseñar una red Hamiltoniana. Podrás además separar los errores de identificación, integración y medición. Las lecturas principales de Calin están detalladas en [Referencias](referencias.md). Las deducciones, algoritmos y experimentos numéricos de esta clase son desarrollos didácticos propios a partir de los fundamentos matemáticos y físicos. No exigimos ninguna biblioteca nueva: la integración diferenciable se implementa con PyTorch y RK4.

## 1. Estados y campos vectoriales

Un estado es un conjunto de variables suficiente para determinar la evolución futura bajo un modelo determinista y sus entradas prescritas. En mecánica, la posición aislada generalmente no cumple esta propiedad: necesitamos también velocidad o momento. Denotemos el estado por $z\in\mathbb R^d$. Una dinámica autónoma tiene forma

$$\dot z=f(z;\theta),\quad z(0)=z_0.$$

Si existen fuerzas externas o variaciones temporales conocidas, escribimos $f(t,z,u(t);\theta)$. El vector de entrada $u$ no debe confundirse con un componente del estado: puede ser una señal de control independiente. Una dinámica autónoma puede incluir el tiempo como coordenada adicional con derivada uno. Sin embargo, al agregar coordenadas también crece la dimensión del problema de identificación. Si existe memoria no observada, la representación Markoviana puede requerir variables latentes o mediciones adicionales.

**Ejemplo 1.** Para $m\ddot q+c\dot q+kq=0$, sea $z=(q,v)$. Entonces $\dot q=v$, $\dot v=-(k/m)q-(c/m)v$. Con $m=2$, $k=8$, $c=1$ y $(q,v)=(1,-2)$, el campo es $(-2,-3)$. En el mismo punto $q=1$ con $v=2$ es $(2,-5)$. No existe una función unívoca de $q$ solamente que produzca ambos valores de velocidad. La ambigüedad procede de una mala elección de variables, no de una red demasiado pequeña.

![Trayectorias y espacio de fase del oscilador](figuras/01-fase.png)

## 2. Soluciones, flujo y unicidad

La ecuación integral equivalente al problema inicial es

$$z(t)=z_0+\int_0^t f(z(s))\,ds.$$

Si el campo es localmente Lipschitz en el estado y continuo en el tiempo, el problema inicial admite una solución local única. La existencia global exige hipótesis adicionales: por ejemplo, una cota de crecimiento que impida escapar al infinito en tiempo finito. Una MLP con activaciones tanh y pesos finitos es globalmente Lipschitz en el estado, pero otros campos neuronales pueden no poseer esa propiedad. Un solver puede fallar aun cuando la solución matemática exista, por rigidez o precisión finita.

El flujo $\Phi_t(z_0)$ asocia una condición inicial con el estado en tiempo $t$. En una dinámica autónoma con solución única y tiempos bien definidos satisface $\Phi_{s+t}=\Phi_s\circ\Phi_t$. Cuando la solución existe en ambos sentidos, $\Phi_{-t}$ invierte el flujo. Esta propiedad no es equivalente a la reversibilidad física bajo inversión de velocidades; un sistema disipativo puede ser matemáticamente invertible en tiempo finito y aun así ser muy mal condicionado al reconstruir el pasado. En sistemas no autónomos necesitamos dos tiempos en el operador de evolución.

**Ejemplo 2.** El campo escalar $f(z)=az$ tiene flujo $\Phi_t(z)=e^{at}z$. Por tanto $\Phi_2(\Phi_3(z))=e^{5a}z$. Un modelo discreto arbitrario entrenado únicamente con pares separados por un segundo no determina de manera única un campo continuo; múltiples dinámicas pueden producir un mapa observado parecido. La composición temporal es una comprobación de consistencia útil al variar los intervalos de muestreo.

## 3. Puntos fijos y estabilidad local

Un equilibrio $z_e$ satisface $f(z_e)=0$. Para una perturbación $\delta=z-z_e$, la expansión de Taylor produce $\dot\delta=A\delta+O(\|\delta\|^2)$ con $A=Df(z_e)$. Si todos los autovalores de $A$ tienen parte real negativa, el equilibrio es localmente asintóticamente estable (para un campo suficientemente regular). Un autovalor con parte real positiva implica inestabilidad. Si hay autovalores puramente imaginarios o cero y ninguno con parte real positiva, el análisis lineal por sí solo puede ser inconcluso.

**Ejemplo 3.** Para el oscilador amortiguado del laboratorio D, $A=\begin{pmatrix}0&1\\-1.4&-0.25\end{pmatrix}$. El polinomio característico es $\lambda^2+0.25\lambda+1.4$. Las raíces son $-0.125\pm i\sqrt{1.4-0.125^2}$: existe oscilación con envolvente decreciente. El campo neuronal ajustado debe reproducir no solo posiciones sino también esta estructura de estabilidad en el dominio estudiado. Se puede evaluar el Jacobiano aprendido cerca del origen y contrastarlo con la referencia. Un error de signo en la disipación puede convertir un atractor en un sistema que añade energía.

## 4. De redes residuales a Neural ODEs

En la Clase 41 estudiamos la transformación $z_{l+1}=z_l+F_l(z_l)$. Si parametrizamos $F_l=h f_\theta(t_l,z_l)$, interpretamos la sucesión como Euler explícito para una ecuación diferencial. En el límite apropiado, definimos una red de profundidad continua por

$$\dot z(t)=f_\theta(t,z(t)),\qquad y=g_\psi(z(T)).$$

El solver calcula $z(T)$ y puede evaluar el campo tantas veces como exija el error numérico. No hay una correspondencia automática entre una ResNet arbitraria y una ODE autónoma de pesos compartidos: bloques con parámetros distintos pueden representar un campo dependiente del tiempo. Tampoco es necesario que la coordenada continua sea tiempo físico: en visión o clasificación puede parametrizar profundidad abstracta. Aquí usaremos la interpretación temporal para mecánica.

**Ejemplo 4.** Si la capa residual escalar multiplica el estado por $1+ha$, después de $N=T/h$ pasos resulta $(1+ha)^Nz_0$. Tomando logaritmos y usando $\log(1+ha)=ha+O(h^2)$ se obtiene el límite $e^{aT}z_0$. Para $a=-2$, $T=1$, $h=0.1$, el multiplicador discreto es $0.8^{10}\approx0.10737$, frente a $e^{-2}\approx0.13534$. Reducir el paso mejora la aproximación, pero también incrementa las evaluaciones. El número de parámetros no crece necesariamente con el número de pasos.

## 5. Integradores: consistencia, convergencia y costo

Euler explícito aproxima la integral por un rectángulo izquierdo: $z_{n+1}=z_n+hf(t_n,z_n)$. Taylor de la solución da $z(t+h)=z(t)+h\dot z(t)+h^2\ddot z(t)/2+O(h^3)$, así que el error local es $O(h^2)$ y, bajo estabilidad y regularidad, el global en un horizonte fijo es $O(h)$. RK4 clásico emplea cuatro pendientes:

$$k_1=f(z_n),\quad k_2=f(z_n+hk_1/2),\quad k_3=f(z_n+hk_2/2),\quad k_4=f(z_n+hk_3),$$
$$z_{n+1}=z_n+\frac h6(k_1+2k_2+2k_3+k_4).$$

Aquí mostramos el caso autónomo; si hay tiempo explícito se evalúan también $t_n,t_n+h/2,t_n+h/2,t_n+h$. RK4 tiene orden global cuatro para campos suficientemente suaves. El costo por paso es cuatro llamadas al campo, no cuatro veces el número de parámetros. Un integrador adaptativo compara aproximaciones de distinto orden y ajusta el paso según tolerancias absolutas y relativas; los intervalos de observación pueden ser irregulares. En problemas rígidos, métodos implícitos pueden ser más eficientes que explícitos pese a la resolución de sistemas internos.

**Ejemplo 5.** Para $z'=-2z$, $h=0.1$, $z_0=1$, Euler da $0.8$. RK4 usa el polinomio $R(w)=1+w+w^2/2+w^3/6+w^4/24$ con $w=-0.2$: $0.8187333$. El valor exacto es $0.81873075$. No compares un error local de un paso con un error global de cien pasos sin aclarar el horizonte.

![Orden observado de los métodos](figuras/03-convergencia.png)

## 6. Estabilidad numérica y estructuras geométricas

Para $z'=\lambda z$, Euler es estable si $|1+h\lambda|\le1$. En un modo oscilatorio puro $\lambda=i\omega$, el módulo es $\sqrt{1+h^2\omega^2}>1$, de modo que cualquier paso no nulo aumenta la amplitud. Para un oscilador unitario, $q_{n+1}=q_n+hp_n$, $p_{n+1}=p_n-hq_n$. Al elevar al cuadrado y sumar se cancelan los términos cruzados:

$$H_{n+1}=(1+h^2)H_n,\quad H=(q^2+p^2)/2.$$

Euler simpléctico, variante kick-drift, actualiza primero $p_{n+1}=p_n-hq_n$ y luego $q_{n+1}=q_n+hp_{n+1}$. Su matriz $\begin{pmatrix}1-h^2&h\\-h&1\end{pmatrix}$ tiene determinante uno y traza $2-h^2$. Para $0<h<2$ sus autovalores son complejos conjugados de módulo uno. Conserva una forma cuadrática modificada, no necesariamente la energía física exacta; por ello suele tener error de energía acotado en este caso. Un integrador simpléctico preserva la forma simpléctica y no es sinónimo de conservación exacta de todos los observables.

**Ejemplo 6.** Con $h=0.1$ y 400 pasos, Euler predice $H=0.5(1.01)^{400}\approx26.7621$ en lugar de 0.5. El laboratorio B encuentra deriva máxima 26.2621 para Euler, $2.77\times10^{-6}$ para RK4 y 0.02631 para Euler simpléctico. RK4 es más preciso en este horizonte concreto. No se deduce que RK4 supere a todos los métodos geométricos a tiempos arbitrariamente largos.

![Integradores con idéntico campo físico](figuras/02-integradores.png)

## 7. Sensibilidades directas

Sea $f(t,z,\theta)$ diferenciable y $z_0$ independiente de los parámetros. Definimos $S(t)=\partial z(t)/\partial\theta\in\mathbb R^{d\times p}$. Derivando la ecuación diferencial respecto a cada parámetro y usando la regla de la cadena:

$$\dot S=f_z S+f_\theta,\quad S(0)=0.$$

Si $z_0$ depende de los parámetros, $S(0)=\partial_\theta z_0$. Para una pérdida terminal $J=\ell(z(T),\theta)$, la derivada total es $\nabla_\theta J=S(T)^T\nabla_z\ell+\nabla_\theta\ell$. Este enfoque propaga la matriz completa de sensibilidades y es atractivo cuando hay pocos parámetros o necesitamos derivadas de muchas salidas. Con millones de parámetros, almacenar $d\times p$ puede resultar inviable.

**Ejemplo 7.** Para $z'=\theta z$, $z_0=1$, $S'=\theta S+z$. Multiplicando por $e^{-\theta t}$ e integrando se obtiene $S(t)=te^{\theta t}$. Si $\theta=-1$, $T=2$, $\ell=(z(T)-0.6)^2/2$, el gradiente es $(e^{-2}-0.6)2e^{-2}\approx-0.1258$. El signo negativo indica que un aumento pequeño de $\theta$ reduce la pérdida localmente. Este ejemplo sirve como prueba unitaria de cualquier implementación diferenciable.

## 8. Deducción del adjunto continuo

Consideremos la pérdida terminal anterior y el adjunto columna $a(t)$ definido por

$$\dot a=-f_z^T a,\quad a(T)=\nabla_z\ell.$$

Para obtener la derivada sin propagar toda la matriz $S$, aplicamos la regla del producto:

$$\frac d{dt}(a^TS)=\dot a^TS+a^T\dot S=-a^Tf_zS+a^T(f_zS+f_\theta)=a^Tf_\theta.$$

Integrando entre 0 y T y transponiendo:

$$\nabla_\theta J=\nabla_\theta\ell+S(0)^Ta(0)+\int_0^T f_\theta^Ta\,dt.$$

Si la pérdida incluye $\int_0^T L(t,z,\theta)dt$, se agrega $-\nabla_z L$ a la ecuación del adjunto y $\nabla_\theta L$ al integrando. Para observaciones en instantes discretos, el adjunto adquiere saltos al atravesar cada observación en sentido inverso: $a(t_i^-)=a(t_i^+)+\nabla_z\ell_i$. Los parámetros pueden recibir contribuciones directas de cada pérdida.

**Ejemplo 8.** Para el sistema escalar anterior, $a(t)=a(T)e^{\theta(T-t)}$. Como $f_\theta=z(t)=e^{\theta t}$, el integrando es constante $a(T)e^{\theta T}$. La integral vale $Ta(T)e^{\theta T}$, exactamente el gradiente directo. En el laboratorio C, el error absoluto máximo del adjunto es $1.83\times10^{-11}$; se utilizó el estado analítico durante la integración inversa, evitando que el error de reconstrucción contamine esta comprobación.

![Sensibilidad directa, adjunto y diferencias finitas](figuras/04-adjunto.png)

## 9. Diferenciar el solver o integrar el adjunto

Diferenciar las operaciones de RK4 con autograd calcula el gradiente de la pérdida discretizada. El adjunto continuo deriva el problema matemático original y lo discretiza posteriormente. Ambos se aproximan al mismo gradiente bajo convergencia y regularidad, pero a paso finito pueden diferir. Cuando un solver adaptativo cambia sus pasos al modificar parámetros, también cambia el grafo numérico. Es importante distinguir tolerancia de integración de tolerancia de optimización.

En entrenamiento con retropropagación directa, el costo de memoria crece con los pasos almacenados. El adjunto continuo permite evitar almacenar todos los estados, pero necesita acceso a la trayectoria original, mediante recomputación, interpolación o checkpoints. Reconstruir hacia atrás puede amplificar errores en dinámicas disipativas; el costo del solver inverso puede superar el del directo. Las afirmaciones de memoria constante deben entenderse respecto a la trayectoria almacenada bajo supuestos específicos, no como ausencia total de memoria dependiente de parámetros o datos. El notebook usa diferenciación del solver fijo para D y el adjunto continuo escalar para C; no implementa un adjunto neuronal general.

## 10. Aprender el campo o aprender el flujo

Hay tres estrategias diferentes. Una red $z_\theta(t,z_0)$ puede aproximar directamente trayectorias; una red $g_\theta(z_n)$ aproxima el flujo de un paso fijo; una Neural ODE aproxima el campo $f_\theta$ y lo integra. La primera facilita evaluar la salida en cualquier tiempo, pero requiere imponer consistencia si deseamos un flujo. La segunda puede funcionar bien a un paso y acumular error al iterarla. La tercera permite variar tiempos de evaluación y estudiar equilibrios o conservación, aunque introduce costo de integración y dificultad de identificación. Un mapa discreto entrenado a paso fijo no se vuelve continuo simplemente al dividir sus incrementos por el intervalo.

**Ejemplo 9.** Para $z'=az$, observamos pares separados por $h$ que satisfacen $z_{n+1}=e^{ah}z_n$. El ajuste de diferencias finitas estima $a_{FD}=(e^{ah}-1)/h$. Para $a=-1$, $h=0.5$, resulta $-0.78694$, no $-1$. Si se conoce la estructura lineal y el multiplicador es positivo, podemos invertirlo con $a=\log(g)/h$. Por eso la comparación del laboratorio D contra un campo lineal de diferencias hacia adelante no es una comparación contra el mejor método paramétrico posible. Un ajuste lineal directo del flujo, seguido de logaritmo matricial cuando exista y sea identificable, también merece considerarse.

## 11. Entrenamiento por trayectorias

Disponemos de trayectorias cortas $z_{ij}$ con tiempos $t_{ij}$ y condiciones iniciales. Sea $\widehat z_{ij}=\Phi^\theta_{t_{ij},t_{i0}}(z_{i0})$. Una función de pérdida válida es

$$J(\theta)=\frac{1}{N}\sum_{ij}\|W(\widehat z_{ij}-z_{ij})\|^2.$$

La matriz $W$ permite adimensionalizar o ponderar variables observadas con escalas distintas. Si se conoce la covarianza de ruido, una pérdida cuadrática ponderada puede derivarse de una verosimilitud gaussiana. El caso de observaciones parciales usa una función de medición $h(z)$; optimizar conjuntamente estados latentes iniciales puede requerir priors y regularización. No debe interpretarse el estado reconstruido como directamente medido.

El método de disparo múltiple divide una trayectoria larga en segmentos y ajusta estados iniciales locales, imponiendo continuidad entre segmentos. Esto puede mejorar el condicionamiento, especialmente cuando las sensibilidades crecen rápidamente. Si se omite la condición de continuidad, distintos segmentos pueden parecer precisos sin representar una única dinámica. En este curso D usa segmentos independientes y conocidos, con cuatro pasos RK4 de tamaño 0.1, ajustando las observaciones futuras sin etiquetas de derivadas. La evaluación incluye un rollout de 15 unidades temporales desde otra condición inicial.

![Entrenamiento de Neural ODE y rollout en fase](figuras/05-neural-ode.png)

## 12. Identificación de un oscilador amortiguado

El campo verdadero de D es $f(q,p)=(p,-1.4q-0.25p)$. Se simulan 100 condiciones iniciales independientes, 80 para entrenar y 20 reservadas. Las observaciones exactas se generan con solve_ivp de tolerancia estricta. La red tiene dos capas ocultas tanh de 32 unidades y salida de dos componentes. Adam ejecuta 800 actualizaciones sobre todos los segmentos de entrenamiento. No recibe los parámetros físicos verdaderos ni las derivadas; cada predicción requiere cuatro integraciones RK4.

El RMSE de los segmentos reservados (incluida la condición inicial, de error cero) es 0.002314. Para el rollout de 15 unidades, el RMSE es 0.02329, frente a 0.13324 para el campo lineal de diferencias finitas. Esta diferencia refleja el sesgo de discretización de la referencia, no superioridad universal de redes frente a modelos lineales. Una referencia paramétrica ajustada a trayectorias integradas sería más fuerte. El experimento no usa ruido ni validación para selección de hiperparámetros: todas las decisiones se fijan de antemano y hay una sola semilla de entrenamiento.

![Posición y momento de la trayectoria reservada](figuras/06-rollout.png)

## 13. Error de campo frente a error de trayectoria

Supongamos que $\|f_\theta(z)-f(z)\|\le\varepsilon$ en una región que contiene las dos trayectorias y que $f$ es Lipschitz con constante $L$. Entonces, restando ecuaciones e integrando, el error satisface

$$\|e(t)\|\le\|e(0)\|+\int_0^t (L\|e(s)\|+\varepsilon)ds.$$

Por la desigualdad de Grönwall,

$$\|e(t)\|\le e^{Lt}\|e(0)\|+\frac{\varepsilon}{L}(e^{Lt}-1)$$

para $L>0$, y se recupera la cota lineal si $L=0$. Esta desigualdad puede ser pesimista, particularmente en sistemas contractivos, pero muestra que un error de campo pequeño no implica precisión uniforme a horizonte arbitrario. A lo anterior hay que sumar el error de discretización y medición.

**Ejemplo 10.** Con $L=0.5$, $\varepsilon=0.01$, $e(0)=0$ y $t=4$, la cota es $0.02(e^2-1)\approx0.12778$. No es el error real, sino un máximo garantizado bajo las hipótesis. Si la región de validez del campo se abandona, la cota deja de estar justificada. Para sistemas caóticos, el horizonte de predicción puntual puede ser limitado incluso con un modelo exacto y observaciones iniciales imperfectas; entonces conviene estudiar estadísticos de largo plazo, no exigir coincidencia indefinida de fases.

## 14. Mecánica Hamiltoniana

Para un sistema conservativo de un grado de libertad, las coordenadas canónicas son $z=(q,p)$, donde $p$ es el momento conjugado, no necesariamente la velocidad. El Hamiltoniano $H(q,p)$ define las ecuaciones

$$\dot q=\partial_pH,\qquad \dot p=-\partial_qH.$$

Introducimos la matriz simpléctica $J_s=\begin{pmatrix}0&I\\-I&0\end{pmatrix}$, que es antisimétrica. Entonces $\dot z=J_s\nabla H$. Para un Hamiltoniano autónomo, la derivada temporal es

$$\frac{dH}{dt}=\nabla H^TJ_s\nabla H=0,$$

porque para cualquier vector $v$, el escalar $v^TJ_sv$ coincide con su transpuesta y con su negativo. Si H depende explícitamente de t, queda $dH/dt=\partial_t H$. Si añadimos fuerzas no conservativas, aparecen términos de potencia externa.

**Ejemplo 11.** Para $H=p^2/(2m)+kq^2/2$, las ecuaciones dan $\dot q=p/m$, $\dot p=-kq$. Con $m=2,k=8$, la frecuencia es 2. Con $q=1,p=2$, $H=5$ y la derivada de energía es $8(1)+1(-8)=0$. La posición y el momento tienen unidades distintas; en una implementación dimensional se deben escalar o transformar preservando el significado de las ecuaciones canónicas.

## 15. Redes Hamiltonianas y diferenciación de segundo orden

Una HNN parametriza el escalar $H_\theta(q,p)$ mediante una red neuronal. La predicción de derivadas es $f_\theta=J_s\nabla_z H_\theta$. Si las derivadas observadas son etiquetas, la pérdida es

$$J(\theta)=\frac1N\sum_i\|J_s\nabla_zH_\theta(z_i)-\dot z_i\|^2.$$

Para entrenar necesitamos derivadas mixtas respecto al estado y parámetros. PyTorch calcula primero el gradiente de H con `create_graph=True` y luego retropropaga la pérdida respecto a los pesos. Una activación suave ayuda a obtener un campo diferenciable. Una constante aditiva de H no afecta al campo; por ello no puede identificarse a partir de las derivadas, y al comparar energías podemos fijar una referencia común. En dimensión canónica, si H es dos veces diferenciable, la divergencia del campo Hamiltoniano es cero por simetría de las derivadas cruzadas. Esto conecta con conservación del volumen de fase, pero no significa que toda dinámica de divergencia nula sea Hamiltoniana en dimensión arbitraria.

**Ejemplo 12.** Supongamos $H_\theta=a q^2/2+b p^2/2+c$. El campo es $(bp,-aq)$. Con estados variados y etiquetas $(p,-2q)$, el ajuste recupera $a=2,b=1$, mientras $c$ permanece indeterminado. Si todas las observaciones tienen $p=0$, no podemos identificar b. La estructura física reduce el espacio de hipótesis pero no sustituye datos informativos.

## 16. Péndulo, conservación y disipación

En E aprendemos el péndulo reducido $H=p^2/2+1-\cos q$. Se usan 512 estados con derivadas exactas, 128 estados reservados, una MLP de dos salidas y una HNN de salida escalar, ambas con dos capas ocultas de 32 unidades. No son idénticas en número de parámetros. Se entrenan 1000 actualizaciones por red. Para la trayectoria de 30 unidades temporales con paso 0.05, la MLP obtiene RMSE 0.09687 y la HNN 0.008874. Las derivas máximas de energía física son 0.05416 y 0.004306. La energía aprendida por la HNN deriva $8.78\times10^{-8}$ en el integrador. La propiedad de conservación analítica se refiere a H aprendido, no al verdadero; el resultado numérico depende del solver y del ajuste.

![Comparación de campo libre y red Hamiltoniana](figuras/07-hnn.png)

**Ejemplo 13.** Con disipación $\dot p=-\partial_qH-cp/m$, se obtiene $dH/dt=-c(p/m)^2\le0$. Una HNN autónoma pura no modela esa pérdida de energía mediante su Hamiltoniano. Una extensión puede usar $\dot z=(J_s-R)\nabla H+Bu$, con $R$ semidefinida positiva y $u$ control externo. La tasa es $-\nabla H^TR\nabla H+\nabla H^TBu$. Parametrizar $R=LL^T$ impone positividad; aun así las propiedades globales y la identificabilidad deben analizarse.

### Extensión: redes lagrangianas

Otra forma de imponer estructura, presentada en la sección 15.5 de Calin, parte de coordenadas generalizadas $q$ y velocidades $v=\dot q$. La función lagrangiana $\mathscr L(q,v)$ no es la pérdida de entrenamiento. Para un sistema autónomo sin fuerzas no conservativas, la trayectoria satisface Euler–Lagrange:

$$\frac{d}{dt}\nabla_v\mathscr L-\nabla_q\mathscr L=0.$$

La derivada total del primer término incluye la variación en ambas coordenadas. Si definimos las matrices $M=\partial_v(\nabla_v\mathscr L)$ y $C=\partial_q(\nabla_v\mathscr L)$, entonces $M\dot v+Cv=\nabla_q\mathscr L$. Si M es invertible, obtenemos la aceleración mediante un sistema lineal:

$$M\dot v=\nabla_q\mathscr L-Cv.$$

Una LNN parametriza $\mathscr L_\theta$ con una red escalar y calcula la aceleración a partir de sus derivadas de segundo orden. En un problema de aprendizaje supervisado, las aceleraciones observadas pueden definir la pérdida. También se puede integrar el campo resultante y comparar trayectorias, lo cual requiere derivar a través del sistema lineal y del solver. En ambos casos debemos vigilar el condicionamiento de M: una Hessiana singular impide resolver la aceleración de forma única. Usar una estructura cinética cuadrática con matriz de masas definida positiva puede resolver parte de esta dificultad. No es suficiente imponer invertibilidad numérica mediante un pequeño desplazamiento diagonal sin examinar cómo cambia la dinámica resultante.

Para $\mathscr L=mv^2/2-U(q)$, obtenemos $M=m$, $C=0$ y $m\dot v=-U'(q)$, recuperando Newton. Si $\mathscr L$ no depende explícitamente del tiempo, la energía lagrangiana $E=v^T\nabla_v\mathscr L-\mathscr L$ se conserva sobre la solución exacta: al derivar E se cancelan los términos que contienen aceleración y queda $v^T(d\nabla_v\mathscr L/dt-\nabla_q\mathscr L)=0$. La conservación se refiere a la energía definida por la función aprendida. Bajo regularidad, la transformación de Legendre $p=\nabla_v\mathscr L$ conecta las formulaciones Hamiltoniana y lagrangiana. Las coordenadas disponibles y la física del sistema orientan la elección. Aquí la LNN se estudia mediante la deducción, sin entrenar una red lagrangiana completa. Esta extensión es particularmente pertinente cuando el experimento proporciona posiciones y velocidades pero no momentos canónicos.

## 17. Identificabilidad y observación experimental

Una única trayectoria ocupa una región de dimensión baja del espacio de fase. Ajustar sobre ella no determina necesariamente el campo fuera de ella. En F definimos el campo rotacional $f(z)=J_sz$ y la alternativa $g(z)=J_sz+0.6(\|z\|^2-1)z$. Para todo punto de la circunferencia unitaria ambas expresiones coinciden. Las trayectorias que parten en esa circunferencia permanecen sobre ella, pero fuera de ella la alternativa modifica el radio. El RMSE del campo sobre la órbita es $2.71\times10^{-17}$, y para radio 1.4 es 0.57021. Por tanto, incluso observaciones perfectas de una órbita no resuelven el problema inverso global.

![Dos campos indistinguibles sobre una órbita](figuras/08-identificabilidad.png)

**Ejemplo 14.** Derivando $r^2=z^Tz$ para g, resulta $d(r^2)/dt=1.2(r^2-1)r^2$. Para r positivo, $\dot r=0.6(r^2-1)r$. Si $r<1$ el radio disminuye y si $r>1$ aumenta. La misma trayectoria circular puede pertenecer a dinámicas con comportamientos radicalmente diferentes fuera de ella.

**Ejemplo 15.** Si se estima una velocidad a partir de dos posiciones con ruido independiente de varianza $\sigma^2$, el ruido de la diferencia dividida por $h$ tiene varianza $2\sigma^2/h^2$. Con $\sigma=0.01$ y $h=0.02$, la desviación estándar de la derivada es 0.7071. Reducir h disminuye el sesgo de truncamiento pero amplifica el ruido. Ajustar mediante integración evita esa diferenciación explícita, aunque no elimina el problema de observación ruidosa.

**Ejemplo 16.** Para validar un modelo en 30 ensayos de un péndulo, cada uno con cien muestras, reserva ensayos completos (por ejemplo 20/5/5). Dividir 3000 ventanas de forma aleatoria mezcla estados dependientes de la misma trayectoria. Ajusta escalas únicamente en entrenamiento, selecciona paso o arquitectura en validación y evalúa una sola vez en prueba. Considera diferentes energías iniciales, horizontes, perturbaciones y errores de fase. Reporta tanto RMSE en coordenadas como energía, error de campo si existe referencia y número de evaluaciones del solver. La incertidumbre experimental debe estimarse entre ensayos, no suponiendo que cada instante es independiente.

## 18. Laboratorios y proyecto integrador

Abre [Laboratorio](laboratorio.ipynb), ejecuta las celdas en orden y reproduce las ocho figuras. A: flujo y espacio de fase; B: estabilidad y orden de integración; C: sensibilidades y adjunto escalar; D: Neural ODE entrenada mediante trayectorias; E: red Hamiltoniana; F: no identificabilidad. Los bloques D y E requieren PyTorch; A–C y F son independientes. Compara tus resultados con los valores registrados; pequeñas variaciones numéricas son normales entre entornos. Los datos son generados en código, no mediciones reales. No se requiere descargar conjuntos de datos ni ejecutar servicios externos.

Proyecto: aprende la dinámica de un péndulo amortiguado con observaciones simuladas de distintas condiciones iniciales. Usa un campo lineal o una ecuación paramétrica como referencia; compara una MLP vectorial y una estructura Hamiltoniana con disipación. Entrena con al menos tres semillas y reserva condiciones iniciales completas. Introduce ruido controlado, prueba dos pasos de integración y reporta la curva de energía. Estudia un intervalo de extrapolación, verifica la pérdida de energía y señala qué parámetros pueden identificarse. No es obligatorio que la red obtenga el menor error. Entrega un notebook reproducible, figuras y un análisis de limitaciones. La evaluación del proyecto está separada de la prueba individual.

## 19. Formulario y errores frecuentes

- Estado completo: $\dot z=f(t,z;\theta)$; flujo autónomo: $\Phi_{t+s}=\Phi_t\circ\Phi_s$.
- Euler: $z_{n+1}=z_n+hf(z_n)$; estabilidad escalar: $|1+h\lambda|\le1$.
- Sensibilidad: $\dot S=f_zS+f_\theta$; adjunto terminal: $\dot a=-f_z^Ta$.
- Gradiente terminal: $\nabla_\theta J=\nabla_\theta\ell+S(0)^Ta(0)+\int f_\theta^Ta\,dt$.
- HNN: $\dot z=J_s\nabla H_\theta$, $dH_\theta/dt=0$ para campo autónomo exacto.
- No confundir energía aprendida con energía verdadera, ni estabilidad física con estabilidad del integrador. Un residual bajo, un buen error de un paso o un ajuste en una sola órbita no demuestran generalización. Evita calcular gradientes de H con `no_grad`; sí puedes desactivar la construcción de derivadas de orden superior durante la inferencia del campo. No uses la trayectoria reservada para seleccionar hiperparámetros.

## 20. Cierre y autoevaluación

Antes de continuar, explica sin consultar el código por qué una Neural ODE puede operar a distintos intervalos de tiempo y una red de transición fija no necesariamente puede hacerlo. Deduce las ecuaciones del adjunto, comprueba el caso escalar y explica el signo de la integración inversa. Distingue las propiedades de un campo conservativo de las del solver. Justifica por qué datos de diferentes condiciones iniciales son imprescindibles para identificar el campo en una región. Resuelve los diez [Ejercicios](ejercicios.ipynb), consulta después las [Soluciones](soluciones.ipynb) y realiza la [Evaluación](evaluacion.md). La disponibilidad de material no implica aprobación. La siguiente clase desarrolla ecuaciones de física matemática, extendiendo el análisis diferencial a campos espaciales y temporales.
