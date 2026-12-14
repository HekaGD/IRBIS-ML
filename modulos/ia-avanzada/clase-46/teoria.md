# Clase 46 — Aprendizaje por refuerzo (Reinforcement Learning)

**Módulo IV · Unidad 22 · Nivel universitario · 12–14 horas sugeridas.**

## 0. Ruta de aprendizaje

Hasta ahora hemos aprendido a predecir etiquetas, aproximar funciones, reconstruir señales y generar muestras de distribuciones. En esta clase cambiamos la pregunta: ¿qué acción debemos elegir cuando nuestras decisiones modifican los datos que observaremos después? El aprendizaje por refuerzo (RL) proporciona un lenguaje matemático para formular ese problema. Las ideas centrales proceden de Prince, capítulo 19, y Murphy, capítulo 35; emplearemos una notación compatible con ambos y ampliaremos las demostraciones y aplicaciones físicas. Lee primero los apartados 1–8; resuelve a mano los ejemplos antes de ejecutar los laboratorios A–C. Después estudia los gradientes de política y DQN, y termina con el modelo térmico, los ejercicios y la evaluación. Conviene recuperar cadenas de Markov, esperanza condicional, optimización, diferenciación de softmax y backpropagation. No se necesita una GPU ni un simulador externo.

## 1. Del aprendizaje supervisado a la decisión secuencial

En regresión, el conjunto de entrenamiento especifica una pareja $(x,y)$ y el objetivo es reproducir la salida. En RL, el agente selecciona una acción $a_t$, observa una recompensa $r_{t+1}$ y un estado siguiente $s_{t+1}$. No recibe necesariamente una acción correcta. Una recompensa inmediata favorable puede desencadenar pérdidas futuras, mientras que una inversión inicial puede mejorar el rendimiento total. El agente debe resolver un problema de asignación temporal de crédito: decidir qué elecciones contribuyeron a un resultado posterior. A la vez, sus propias decisiones determinan qué regiones del entorno visita; los datos no tienen, en general, distribución fija ni independencia temporal. Esta dependencia impide aplicar sin adaptación los protocolos de validación aleatoria de las clases anteriores.

**Ejemplo 1.** Un calentador encendido consume energía ahora, pero reduce el error térmico posterior. Comparar únicamente la penalización energética de dos acciones favorece apagarlo siempre. Comparar el costo acumulado puede favorecer una acción de calentamiento moderado. No hay contradicción: las dos reglas optimizan objetivos distintos. En una aplicación experimental se debe definir previamente la escala temporal y el costo relativo de energía y desviación. Una recompensa no es una ley física: es una decisión de diseño que representa qué comportamiento se desea.

## 2. Procesos de decisión de Markov

Un MDP discreto se especifica mediante el conjunto de estados $\mathcal S$, acciones $\mathcal A$, distribución inicial $\rho_0$, kernel conjunto $p(s',r\mid s,a)$ y descuento $\gamma$. El kernel determina la distribución del estado siguiente y recompensa. La propiedad de Markov exige que, condicionado en el estado y acción actuales, el pasado no aporte información adicional sobre esa transición. Es una hipótesis de representación, no una afirmación de que los sistemas físicos carezcan de historia. Si se conserva una variable suficiente, la influencia pasada puede estar resumida en ella. La distribución de transición es $P(s'\mid s,a)=\sum_r p(s',r\mid s,a)$ en el caso discreto. Denotaremos $R(s,a)=E[r_{t+1}\mid s_t=s,a_t=a]$. Las transiciones y recompensas deben asociarse al mismo paso para no desplazar el objetivo temporal.

**Ejemplo 2.** Dos osciladores tienen posición cero, pero velocidades opuestas. La posición sola no determina la posición futura. Con el estado $(x,v)$ y un modelo de fuerza conocido, sí podemos formular una dinámica markoviana. Si un sensor únicamente mide posición, podemos estimar velocidad con observaciones previas, un filtro o un estado recurrente. Un problema parcialmente observable (POMDP) distingue el estado físico de la observación accesible. El estado de creencia, una distribución condicional sobre los estados ocultos, puede servir como estado suficiente bajo un modelo conocido. Introducir una RNN no garantiza automáticamente suficiencia ni calibración.

## 3. Políticas, trayectorias y retornos

Una política estocástica $\pi(a\mid s)$ asigna probabilidades que suman uno. Una política determinista asigna una única acción a cada estado. La probabilidad de una trayectoria se factoriza como

$$p_\pi(\tau)=\rho_0(s_0)\prod_{t=0}^{T-1}\pi(a_t\mid s_t)p(s_{t+1},r_{t+1}\mid s_t,a_t).$$

El retorno descontado desde el instante $t$ es $G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k+1}$. Para horizonte infinito, si las recompensas están acotadas y $0\leq\gamma<1$, la serie converge absolutamente. Se obtiene la relación recursiva $G_t=r_{t+1}+\gamma G_{t+1}$. Los estados terminales se modelan con valor futuro cero, o como estados absorbentes que emiten recompensa cero en adelante. En un problema de horizonte finito, el tiempo restante puede necesitar formar parte del estado. El descuento no tiene unidades; si un intervalo dura $\Delta t$, elegir $\gamma=e^{-\lambda\Delta t}$ permite mantener una tasa temporal de descuento $\lambda$ al cambiar la discretización. No equivale necesariamente a la disipación de energía del sistema.

**Ejemplo 3.** Con recompensas sucesivas $-2,4,10$ y descuento .9, el retorno es $-2+3.6+8.1=9.7$. Con descuento cero solo importa $-2$. Una recompensa constante de 2 en un entorno continuo infinito vale $2/(1-.9)=20$. Si se duplica el paso temporal físico, se puede usar $\gamma'=\gamma^2$ para conservar la misma tasa de descuento por segundo, pero también se debe reconsiderar cómo se integra la recompensa durante cada intervalo.

## 4. Funciones de valor y ventaja

Las funciones de valor resumen el retorno esperado bajo una política. Definimos

$$V^\pi(s)=E_\pi[G_t\mid s_t=s],\qquad Q^\pi(s,a)=E_\pi[G_t\mid s_t=s,a_t=a].$$

En Q se fuerza únicamente la primera acción y luego se sigue la política. Por esperanza total, $V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$. La ventaja $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ mide el beneficio relativo a la política habitual, no necesariamente el valor absoluto de actuar. La ventaja promediada con la propia política es cero. El objetivo global típico es $J(\pi)=E_{s_0\sim\rho_0}V^\pi(s_0)$. Distingue el rendimiento promedio sobre una distribución inicial del valor de un estado particularmente fácil: cambiar la distribución inicial cambia el objetivo.

**Ejemplo 4.** Para dos acciones con valores 3 y 7 y probabilidades .75 y .25, el valor del estado es 4. Las ventajas son -1 y 3. Una acción con Q positivo puede tener ventaja negativa si las alternativas son mejores. Un gráfico de valor debe especificar qué política, descuento y condiciones iniciales se utilizaron.

## 5. Deducción de la ecuación de Bellman de evaluación

Sustituimos la recurrencia del retorno en la definición de V y condicionamos sucesivamente en la acción y el estado siguiente. Por Markov, una vez conocido el estado siguiente, el retorno futuro tiene esperanza $V^\pi(s')$. Así obtenemos

$$V^\pi(s)=\sum_a\pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)[r+\gamma V^\pi(s')].$$

Equivalentemente $Q^\pi(s,a)=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')$. Construimos la matriz estocástica $P_\pi$ y vector $r_\pi$ mediante promedio sobre acciones. En forma matricial $v=r_\pi+\gamma P_\pi v$. Como el radio espectral de $P_\pi$ es uno y $\gamma<1$, la inversa existe:

$$v=(I-\gamma P_\pi)^{-1}r_\pi=\sum_{k=0}^\infty\gamma^kP_\pi^k r_\pi.$$

La expansión muestra que cada potencia de P propaga la información de recompensas a través de transiciones futuras. Computacionalmente conviene resolver el sistema lineal sin formar explícitamente la inversa. Para MDP grandes, un método iterativo o una matriz dispersa puede ser más eficiente.

**Ejemplo 5.** Dos estados alternan determinísticamente; sus recompensas de origen son 1 y 2, con descuento .5. Las ecuaciones son $v_0=1+.5v_1$ y $v_1=2+.5v_0$. Sustituyendo obtenemos $v_0=8/3$, $v_1=10/3$. Si el descuento se acerca a uno, el sistema se vuelve mal condicionado; no es correcto sustituir directamente uno en la inversa de una cadena continua con recompensas positivas.

## 6. Bellman de optimalidad y contracción

Para un MDP finito, descontado y estacionario existe una política determinista estacionaria óptima. El operador de optimalidad es

$$ (Tv)(s)=\max_a\{R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v(s')\}.$$

La demostración de contracción utiliza $|\max_i x_i-\max_i y_i|\leq\max_i|x_i-y_i|$. Por tanto, para cada estado, la diferencia de los máximos está acotada por $\gamma\sum_{s'}P(s'\mid s,a)|v(s')-w(s')|$ para alguna acción maximizadora de la diferencia absoluta. Como la fila de P suma uno,

$$\|Tv-Tw\|_\infty\leq\gamma\|v-w\|_\infty.$$

El teorema del punto fijo de Banach implica existencia, unicidad y convergencia de $v_{k+1}=Tv_k$. También da la cota a posteriori $\|v-v^*\|_\infty\leq\|Tv-v\|_\infty/(1-\gamma)$, obtenida sumando y restando Tv en la diferencia a v*. La política codiciosa respecto a v* es óptima porque satisface su propia ecuación de evaluación. La cota se refiere a la iteración exacta tabular, no a una red entrenada con gradiente estocástico.

**Ejemplo 6.** Si $\gamma=.95$ y la diferencia sucesiva es $10^{-6}$, la cota para el vector anterior es $2\times10^{-5}$. El laboratorio A encuentra el valor de origen -7.8427 en 46 iteraciones, con diferencia final $6.02\times10^{-11}$. La recompensa negativa representa tiempo consumido, no probabilidad de llegar.

![Cuadrícula y política óptima](figuras/01-bellman.png)

![Convergencia de la iteración de valor](figuras/02-contraccion.png)

## 7. Programación dinámica y planificación

La iteración de valor aplica el máximo dentro de cada actualización. La iteración de política alterna evaluación exacta de una política y mejora codiciosa. El teorema de mejora se obtiene observando que $T_{\pi'}V^\pi\geq V^\pi$ si $\pi'$ maximiza Q de la política actual. Aplicar repetidamente el operador monótono $T_{\pi'}$ conserva la desigualdad hasta alcanzar $V^{\pi'}$. En el caso finito, con manejo consistente de empates, la iteración de política puede terminar en una política óptima. Ambos métodos necesitan el modelo de transición; por ello son planificación, no aprendizaje libre de modelo. En el laboratorio A cada orden de movimiento se ejecuta correctamente con probabilidad .8; las desviaciones laterales tienen .1 cada una y un intento fuera de la cuadrícula mantiene el estado. La meta tiene valor cero. Calculamos la política por Bellman y verificamos su valor con un sistema lineal independiente. Una trayectoria dibujada no demuestra optimalidad: el valor esperado incluye todas las trayectorias posibles. Este procedimiento será nuestro estándar de referencia para evaluar el DQN térmico.

## 8. Monte Carlo y diferencias temporales

Si no conocemos el modelo, podemos estimar V con retornos observados. Monte Carlo de primera visita promedia el retorno de la primera aparición del estado dentro de cada episodio. Para una muestra nueva, la actualización de la media es $V(s)\leftarrow V(s)+[G_t-V(s)]/N(s)$, con N el número de muestras usadas. Es un estimador consistente bajo condiciones adecuadas de muestreo y cobertura. No requiere una estimación del estado siguiente, pero espera hasta obtener el retorno completo. TD(0) usa un objetivo que combina recompensa observada y estimación del valor siguiente:

$$\delta_t=r_{t+1}+\gamma V(s_{t+1})-V(s_t),\qquad V(s_t)\leftarrow V(s_t)+\alpha\delta_t.$$

Esto se denomina *bootstrapping*. Introduce dependencia de estimaciones imperfectas, pero puede disminuir la variabilidad del objetivo y actualizar en cada paso. El objetivo se trata como constante en la actualización de semigradiente. Con una tasa fija, puede persistir fluctuación incluso después de mucho entrenamiento. Para terminales no se incluye valor futuro.

**Ejemplo 7.** Con V actual .5, recompensa 0, V siguiente .8, descuento .9 y tasa .1, el error TD es .22 y el nuevo valor .522. Si el siguiente estado es terminal con recompensa 1, el objetivo es 1 y el nuevo valor .55. No hay que sumar un valor terminal arbitrario.

En el paseo aleatorio del laboratorio B, las probabilidades exactas de alcanzar la derecha son $i/6$, deducidas de la ecuación de diferencias $u_i=(u_{i-1}+u_{i+1})/2$ con condiciones de borde 0 y 1. El código almacena la recompensa en la transición terminal, por lo que las entradas de valor terminal se fijan en cero. MC obtuvo RMSE .00957 y TD .01501 al final; no es una comparación de eficiencia universal, pues sus tasas y estimadores son diferentes.

![Estimación de valores por Monte Carlo y TD](figuras/03-td.png)

## 9. Exploración frente a explotación

La política codiciosa toma una acción de máximo valor estimado, pero puede ignorar acciones todavía no exploradas. Una política epsilon-codiciosa asigna probabilidad $1-\epsilon$ a una elección codiciosa y probabilidad $\epsilon$ a una elección uniforme. Con A acciones y máximo único, la probabilidad total de la mejor es $1-\epsilon+\epsilon/A$. Otra opción es una política softmax sobre Q, que favorece suavemente valores grandes. El parámetro de temperatura regula la dispersión y depende de la escala de recompensas. La exploración es necesaria para obtener evidencia sobre acciones; también puede ser costosa o inadmisible en el laboratorio real. En vez de explorar límites peligrosos en un equipo, utilizar simuladores, restricciones de acción y políticas conservadoras. No confundir exploración con incertidumbre predictiva calibrada: un epsilon fijo no cuantifica el desconocimiento del modelo.

**Ejemplo 8.** Con cuatro acciones y epsilon .2, una acción codiciosa única recibe .85 y cada otra .05. Si la acción óptima no fue observada nunca y epsilon se anula demasiado pronto, el agente puede quedarse con una estimación equivocada. Para un experimento físico, restringir las acciones antes del muestreo es diferente de imponer únicamente una multa después de una acción insegura.

## 10. SARSA y Q-learning

SARSA estima el valor de la política que genera sus acciones. Su actualización tabular es

$$Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma Q(s',a')-Q(s,a)].$$

Q-learning utiliza el máximo como objetivo, independientemente de la acción que posteriormente tome la política de comportamiento:

$$Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma\max_b Q(s',b)-Q(s,a)].$$

El primero es *on-policy* y el segundo *off-policy* en sus formulaciones usuales. El operador de Bellman para Q también es una contracción en el caso descontado finito. Con visitas infinitas a todas las parejas, recompensas acotadas y tasas de Robbins–Monro (suma infinita y suma de cuadrados finita por pareja), Q-learning tabular converge bajo las hipótesis estándar. Una tasa constante y una cantidad finita de episodios no satisfacen ese resultado asintótico. En los episodios de laboratorio usamos gamma=1 y límite de pasos con reinicio de recolección; no invocamos el teorema descontado para certificar convergencia.

**Ejemplo 9.** Q actual 2, recompensa 1, gamma .9, alfa .2; la acción realmente elegida en el siguiente estado vale 3, mientras la máxima vale 5. SARSA actualiza a $2+.2(1+2.7-2)=2.34$. Q-learning actualiza a $2+.2(1+4.5-2)=2.7$. Ambos usan los mismos datos inmediatos, pero tienen objetivos diferentes.

El acantilado del laboratorio C contiene una fila de estados penalizados con -100 y regreso al inicio. Con exploración .1, SARSA obtuvo -28.85 y Q-learning -64.05 de retorno medio en los últimos cien episodios. Sus rutas codiciosas alcanzaron la meta en 19 y 13 pasos respectivamente. No debe confundirse el retorno durante exploración con el de la política codiciosa desplegada. Los límites de 400 pasos truncan la recolección, no representan un terminal físico.

![SARSA frente a Q-learning](figuras/04-sarsa.png)

## 11. Deep Q-Networks (DQN)

Cuando hay muchos estados, almacenarlos todos en una tabla puede ser imposible. DQN aproxima Q mediante una red $Q_\theta(s,a)$ que, para un conjunto de acciones discretas, suele devolver un vector de valores. Para una transición de replay $(s,a,r,s',d)$, con d indicador de terminación verdadera, se define el objetivo

$$y=r+\gamma(1-d)\max_b Q_{\bar\theta}(s',b).$$

Se minimiza una pérdida cuadrática o Huber sobre $Q_\theta(s,a)-y$. Huber es cuadrática para residuos pequeños y lineal para grandes; limita la pendiente respecto a residuos extremos. La red objetivo $\bar\theta$ se actualiza periódicamente desde la red online. El buffer de replay almacena transiciones, permitiendo reutilizar experiencias antiguas y reducir la correlación de minibatches consecutivos. Ninguno de los mecanismos elimina toda correlación o garantiza convergencia. El semigradiente solo atraviesa la rama Q online, no y. El objetivo distingue terminación de truncamiento por presupuesto: si la tarea continúa después de un corte externo, se conserva el bootstrap. En Double DQN se usa la red online para seleccionar la acción y la objetivo para evaluarla; esto puede reducir sesgo de maximización. La desigualdad $E[\max_a \hat Q_a]\geq\max_a E[\hat Q_a]$ se sigue de convexidad, incluso con estimadores individuales insesgados. No implica que toda estimación DQN sea una sobreestimación.

**Ejemplo 10.** Para una transición no terminal con r=-1, descuento .97 y máximo objetivo -10, y=-10.7. Si Q online=-8, el residual es 2.7. En Huber de umbral uno, la pérdida es $2.7-.5=2.2$ y su derivada respecto a Q es +1. Si la transición es terminal, y=-1 aunque el estado siguiente posea valores numéricos almacenados.

## 12. Deducción del gradiente de política

En vez de estimar valores para escoger un máximo, podemos parametrizar directamente $\pi_\theta(a\mid s)$. Definimos $J(\theta)=E_{\tau\sim p_\theta}[G_0]$. Si la dinámica y recompensas no dependen de theta, las derivadas de la log-probabilidad de trayectoria provienen únicamente de las decisiones:

$$\nabla_\theta J=\int G_0 p_\theta(\tau)\nabla_\theta\log p_\theta(\tau)d\tau=E[G_0\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)].$$

Para retirar las recompensas anteriores a cada acción, condicionamos en el historial hasta el estado actual. El score tiene media cero: $\sum_a\pi_\theta(a\mid s)\nabla\log\pi_\theta(a\mid s)=\nabla\sum_a\pi_\theta(a\mid s)=0$. Toda recompensa pasada, conocida antes de muestrear la acción, se cancela en esperanza. Con el retorno local Gt y el objetivo descontado inicial resulta

$$\nabla J=E\left[\sum_t\gamma^tG_t\nabla\log\pi_\theta(a_t\mid s_t)\right].$$

El factor exterior gamma a la t corresponde a esta definición específica del objetivo; existen convenciones con distribución de estados descontada que lo absorben. REINFORCE estima esta esperanza con trayectorias y aplica ascenso de gradiente. En un framework de minimización se emplea el negativo del objetivo surrogate y se detiene el gradiente a través de los retornos. No se deriva a través del entorno real. El estimador requiere una política diferenciable con soporte adecuado y las condiciones usuales para intercambiar derivada e integral.

**Ejemplo 11.** Para un bandido de dos acciones con probabilidad $p=\sigma(\theta)$ de acción 1, el score es a-p. Con recompensas medias .2 y .8, $J=.2+.6p$ y $J'=.6p(1-p)$. Para theta=.4 el gradiente es .144156. Es positivo, por tanto el ascenso favorece la segunda acción. No significa que deba escogerla con probabilidad uno desde el principio, cuando las medias todavía son desconocidas.

## 13. Baseline y Actor-Critic

Restar una función b(s) que no dependa de la acción no cambia la esperanza del estimador: $E[b(s)\nabla\log\pi(a\mid s)\mid s]=0$. Puede reducir su varianza, aunque no cualquier baseline lo hace. Para un componente escalar de score g, el baseline constante óptimo minimiza $E[(G-b)^2g^2]$ y se obtiene al derivar: $b^*=E[Gg^2]/E[g^2]$. En general no coincide exactamente con el valor medio. En Actor-Critic, el actor parametriza la política y el crítico estima V o Q. Para crítico de valor, el error TD es un estimador de ventaja cuando V es correcto: $E[\delta_t\mid s,a]=Q^\pi(s,a)-V^\pi(s)$. El actor actualiza con $\alpha_\pi\delta_t\nabla\log\pi(a\mid s)$, incluyendo el peso temporal si corresponde al objetivo descontado inicial. El crítico minimiza una pérdida TD con objetivo detenido. En un algoritmo real se coordinan tasas, normalización de ventajas, entropía y estabilidad. Si el crítico es aproximado, puede sesgar la dirección del actor. Métodos como PPO limitan cambios de política mediante un objetivo recortado; SAC incorpora entropía en el objetivo y se adapta a acciones continuas. Aquí estudiamos sus principios, no implementaciones completas.

**Ejemplo 12.** Si el crítico predice V(s)=4, recibe r=1 y V(s')=5 con gamma .9, delta=1.5. Una acción seleccionada con ventaja positiva incrementa localmente su log-probabilidad. Con un crítico erróneo el signo puede no corresponder a la ventaja verdadera. En el laboratorio D, 200 000 muestras dieron gradiente .14403 sin baseline y .14385 con baseline frente a .14416 exacto. La varianza pasó de .08497 a .04190. Es una reducción aproximada del 50.7 % para ese bandido.

![Estimación del gradiente de política](figuras/05-politica.png)

## 14. Control físico: de la ecuación térmica al MDP

Un cuerpo con capacidad térmica C y conductancia k respecto al ambiente puede modelarse por $C\dot T=-k(T-T_a)+P_{\rm unit}u$. El término k tiene unidades de potencia por temperatura y la capacidad de energía por temperatura; dividir por C produce una tasa por segundo. Si aproximamos con Euler y elegimos un paso que cumple $k\Delta t/C=.15$ y $P_{\rm unit}\Delta t/C=.8$ en unidades de temperatura por nivel de acción, obtenemos

$$T_{t+1}=T_t+.15(18-T_t)+.8u_t+w_t.$$

En el simulador $u\in\{0,1,2\}$, el ruido toma valores -.25, 0 y .25 °C con probabilidades .15, .7 y .15. Redondeamos el nuevo estado a la malla de 16–28 °C con separación .25 y saturamos los bordes. Son decisiones de simulación; no describen universalmente un equipo térmico real. La función recompensa es $r=-(T-22)^2-.35u^2$, una penalización numérica ponderada, no energía medida en joules. Sus coeficientes implícitos hacen comparables ambos términos. En una investigación, la penalización energética debe calibrarse con potencia, duración y costos relevantes. La recompensa se calcula antes de avanzar el estado, y gamma=.97. Las 49 temperaturas discretas permiten evaluar exactamente las políticas. Un termostato de referencia utiliza nivel 2 si T<21.75 y 0 en otro caso; otra referencia mantiene nivel 1.

**Ejemplo 13.** Con T=20 y u=2 sin ruido, la siguiente temperatura sin redondear es 21.3 °C. El redondeo da 21.25. La recompensa inmediata es -4-1.4=-5.4. Con u=0 la recompensa es -4, pero el estado posterior es 19.7 antes de redondear. Por eso una regla de maximización inmediata favorece apagar y puede ser subóptima. La política óptima del modelo alcanza V(20)=-18.1487 frente a -31.7767 del termostato y -54.6764 de la acción fija. Mayor valor (menos negativo) significa menor costo esperado.

![Políticas térmicas y valor exacto](figuras/06-termico.png)

## 15. DQN aplicado al control térmico

En F entrenamos una MLP de arquitectura 1–64–64–3, con 4483 parámetros. El estado se centra en 22 °C y escala por seis; la red produce tres valores Q. El agente obtiene una transición a la vez del simulador; no recibe valores óptimos ni la matriz P como entrada de entrenamiento. Cada 25 interacciones se reinicia la temperatura de manera aleatoria, a fin de cubrir estados que la política estable normalmente no visitaría. El reinicio es externo a la transición física, por lo que el objetivo TD conserva el valor futuro de la transición anterior. Se almacenan experiencias, se muestrean lotes de 64, se utiliza Adam con tasa .002, clipping a norma 10 y copia de pesos objetivo cada 100 interacciones. Se fijaron 4000 interacciones como presupuesto. La evaluación exacta con el modelo se registra de forma descriptiva, sin seleccionar un checkpoint en función de esos valores. Es evaluación dentro del mismo MDP, no prueba de robustez ante un entorno nuevo.

**Ejemplo 14.** La media uniforme sobre los 49 estados de V óptimo es -33.08125; DQN obtiene -33.27473, y la política fija -103.99496. La diferencia DQN respecto al óptimo es .19348 unidades de retorno, una brecha relativa de costo de .585 %. Coincide en 47 de 49 acciones de la política de referencia. El acuerdo de acciones es descriptivo, pues dos acciones pueden tener valores iguales y el valor esperado es el criterio real. El valor DQN a 20 °C es -18.33508. Estos resultados son propios de una semilla y del modelo de temperatura indicado; no acreditan seguridad de un calentador real.

![Error TD y valor de política durante el entrenamiento](figuras/07-dqn.png)

![Políticas y trayectorias térmicas ilustrativas](figuras/08-control.png)

## 16. Aprendizaje basado en modelos, offline y seguridad experimental

Cuando disponemos de ecuaciones físicas, podemos utilizarlas directamente para planificar o aprender solamente las discrepancias con las mediciones. El control predictivo (MPC) optimiza una secuencia finita de acciones y vuelve a planificar con la medición siguiente. A diferencia del DQN, puede incorporar explícitamente restricciones de estados y acciones, aunque depende de la fidelidad del modelo y del optimizador. RL basado en modelo aprende o usa un kernel y planifica dentro de él. RL offline aprende de registros fijos: elegir acciones poco representadas en esos registros puede causar extrapolación arbitraria. No se debe confundir un error de predicción de estado bajo con una política segura bajo acciones novedosas. El cambio de distribución inducido por la política es central. Si la dinámica tiene retardos, saturaciones o perturbaciones no observadas, es necesario ampliar el estado o construir un modelo de observación.

**Ejemplo 15.** Si únicamente se registraron experimentos con calefacción en niveles 0 y 1, el valor de nivel 2 no puede identificarse de manera confiable sin hipótesis adicionales. Una red puede asignarle valor alto por extrapolación. Un protocolo conservador restringe al conjunto respaldado por los datos y compara con un controlador de referencia. Para hardware real, límites independientes del agente, parada de emergencia, evaluación en simulación y supervisión son requisitos de ingeniería, no recompensas opcionales. Esta clase no proporciona un controlador listo para conectar a equipos.

## 17. Evaluación rigurosa de políticas

El retorno debe medirse con la política congelada y especificando si se conserva exploración, el horizonte, descuento, condiciones iniciales y distribución de perturbaciones. Las curvas de entrenamiento no son prueba independiente. En ambientes estocásticos, la comparación debe repetir semillas de entrenamiento y episodios completos de evaluación, y conservar la unidad independiente al estimar incertidumbre. Si se evalúan dos políticas con los mismos estados iniciales y perturbaciones exógenas, se puede analizar una diferencia pareada cuando el acoplamiento está bien definido. El error TD en muestras de replay no equivale a rendimiento de control. Para tareas de seguimiento de consigna conviene medir además error absoluto de temperatura, energía física, tiempo fuera de intervalo, máximo sobreimpulso y fallos. En el ejemplo térmico, la matriz de referencia permite calcular exactamente la suma descontada en ese modelo, reduciendo incertidumbre de evaluación pero no incertidumbre del entrenamiento ni error de modelo. Las trayectorias representadas usan realizaciones independientes y son ilustrativas, no comparaciones pareadas.

**Ejemplo 16.** Dos agentes obtienen retornos -20 y -22 desde temperaturas iniciales distintas. No se puede concluir que el primero sea mejor. Evalúalos ambos desde los mismos estados iniciales o una distribución definida y compara valores esperados. Si el algoritmo ajusta hiperparámetros usando esos resultados, se requiere una nueva colección de escenarios reservados para estimar desempeño sin sesgo de selección. En una tesis, documentar los criterios antes de entrenar permite separar análisis confirmatorio y exploratorio.

## 18. Laboratorios y proyecto integrador

Ejecuta el [laboratorio](laboratorio.ipynb) de principio a fin. A prueba contracción y evaluación exacta; B compara Monte Carlo con TD; C diferencia comportamiento y política objetivo; D verifica un gradiente analítico con Monte Carlo; E construye el MDP térmico; F aprende un DQN con PyTorch opcional. Los primeros cinco no requieren PyTorch. Si lo instalaste en Clase 38, ejecuta F con el mismo entorno. Modifica una variable por vez y registra resultados. En los [ejercicios](ejercicios.ipynb) debes escribir las deducciones y código antes de consultar [soluciones](soluciones.ipynb). Proyecto integrador: modifica el modelo térmico para dos ambientes y dos pesos de energía, añade al menos una restricción, compara programación dinámica, termostato y Q-learning o DQN con presupuestos transparentes. Reserva una combinación ambiental para evaluar robustez, reporta al menos cinco semillas si entrenas una red, y presenta retorno, consumo y error físico por separado. Si cambias el entorno, vuelve a definir y evaluar su política óptima; no reutilices sin crítica el valor de referencia anterior.

## 19. Formulario y errores frecuentes

Retorno: $G_t=r_{t+1}+\gamma G_{t+1}$. Valor: $V^\pi=E_\pi[G\mid s]$. Bellman: $v=r_\pi+\gamma P_\pi v$. Optimalidad: $v^*=Tv^*$. TD: $\delta=r+\gamma V'-V$. Q-learning: objetivo $r+\gamma\max_a Q'$. SARSA: objetivo $r+\gamma Q(s',a')$. Política: gradiente de score por retorno. Actor-Critic: reemplaza retorno por una estimación de ventaja. DQN: utiliza replay, objetivo detenido y red objetivo. En todas las fórmulas con bootstrap, el terminal verdadero anula el valor futuro. Evita utilizar Q como probabilidad; maximizar una recompensa inmediata no equivale a maximizar retorno; confundir epsilon-greedy con política puramente codiciosa; reiniciar el episodio sin distinguir truncamiento; confiar en convergencia tabular al usar una red; interpretar la penalización térmica como energía real; evaluar solo la curva de entrenamiento; probar un controlador aprendido en un dispositivo sin protecciones. Las políticas aprendidas dependen de la definición de recompensa, no son óptimas en sentido absoluto.

## 20. Cierre y autoevaluación

Explica sin mirar el código por qué Bellman propaga información de recompensas futuras. Distingue los objetivos de SARSA y Q-learning cuando ambos exploran. Deriva el gradiente de la trayectoria y demuestra la cancelación del baseline. Justifica qué mide el valor exacto del controlador térmico y qué información no proporciona. Completa la [evaluación](evaluacion.md) sobre 20 y consulta las [referencias](referencias.md). La próxima clase cubrirá Machine Learning probabilístico avanzado, conectando incertidumbre, modelos bayesianos y decisiones. La disponibilidad de esta clase no implica su aprobación: registra tus resultados en el seguimiento cuando hayas terminado.
