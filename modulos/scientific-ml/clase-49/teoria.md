# Clase 49 — Physics-Informed Neural Networks (PINNs)

**Módulo V · Unidad 25 · Scientific Machine Learning**

## 0. Ruta de aprendizaje

En esta clase la red neuronal deja de ser únicamente un predictor de etiquetas y se convierte en una aproximación diferenciable de una función física desconocida. El objetivo es resolver ecuaciones mediante optimización de parámetros, no memorizar valores de una solución que ya conocemos. Recuperaremos cálculo multivariable, diferenciación automática, optimización, regularización y diseño experimental. La lectura central es Calin, §2.5, que propone distintas formas de incorporar condiciones iniciales y de frontera a la aproximación neuronal. La práctica se escribe en PyTorch, no en Keras como el libro. Las ecuaciones de Poisson y calor, los análisis de error y los experimentos comparativos son desarrollos propios para esta clase.

Al finalizar podrás construir un residuo, adimensionalizar una ecuación, elegir una arquitectura diferenciable, imponer condiciones, entrenar con Adam y L-BFGS y comprobar el resultado mediante referencias independientes. Dedica 4 horas a teoría, 3 a deducciones, 4 a laboratorios y 2 a evaluación. Antes de avanzar recuerda la regla de la cadena, la norma euclidiana, la solución de ecuaciones lineales y las condiciones de existencia y unicidad. La lectura de la Clase 37 es especialmente útil: la derivada respecto de una entrada física y la derivada respecto de los pesos son operaciones distintas.

## 1. Del problema directo a la función neuronal

Sean un dominio $\Omega$, un operador diferencial $\mathcal N$ y unas condiciones auxiliares $\mathcal B$. Un problema directo consiste en encontrar $u$ tal que

$$\mathcal N[u]\,(z)=f(z),\quad z\in\Omega,\qquad \mathcal B[u]\,(z)=g(z),\quad z\in\partial\Omega.$$

Los coeficientes y fuentes son conocidos. Un problema inverso, en cambio, busca también coeficientes desconocidos a partir de observaciones. En un problema evolutivo debe especificarse además el estado inicial. Por ejemplo, para la ecuación de calor se conoce la distribución térmica inicial, las condiciones en los extremos y la difusividad; se busca la temperatura en cada posición e instante. En una PINN se representa $u$ mediante $u_\theta(z)$ y se ajustan los parámetros $\theta$. Las coordenadas de entrada son magnitudes físicas y la salida aproxima el campo, no la clasificación de un régimen. El método clásico de diferencias finitas aproxima derivadas de valores almacenados en una malla; la red proporciona una función evaluable continuamente, pero su ajuste sigue dependiendo de muestras del dominio. No es una solución exacta ni está libre de discretización de la pérdida.

**Ejemplo 1.** Si el sistema cumple $u'+2u=0$, $u(0)=1$, entonces $u=e^{-2t}$. Una red que produzca cero satisface la ecuación diferencial, pero no la condición inicial. Este ejemplo muestra por qué el residuo interior no define por sí solo la solución. La condición inicial no es un dato opcional: selecciona una trayectoria de una familia infinita.

## 2. Residuo fuerte y función de pérdida

Definimos $r_\theta=\mathcal N[u_\theta]-f$. Para puntos de colocación interiores $z_i$, puntos de frontera $b_j$ y, si existen, mediciones $y_k$, una función objetivo posible es

$$J=\lambda_r\frac1{N_r}\sum_i |r_\theta(z_i)|^2+\lambda_b\frac1{N_b}\sum_j|\mathcal B[u_\theta]\,(b_j)-g(b_j)|^2+\lambda_d\frac1{N_d}\sum_k|u_\theta(z_k)-y_k|^2.$$

Se añade un término inicial cuando corresponde. Si no hay mediciones se omite el último sumando, no se divide por cero. La pérdida física no utiliza las etiquetas de la solución analítica. El residuo se calcula a partir de la ecuación prescrita. Si el problema es lineal, la función puede ser lineal en algunas representaciones, pero cuando las bases se aprenden mediante una red profunda la optimización es no convexa. Que el algoritmo encuentre un punto estacionario no implica que haya llegado a la solución global. Es importante mantener separadas la pérdida de la ecuación y la pérdida de frontera porque la reducción de una puede ocultar el deterioro de la otra.

**Ejemplo 2.** Para $u_\theta(t)=1+at$, $r=a+2+2at$. En $t=0$, elegir $a=-2$ elimina el residuo. En $t=1$, ese mismo parámetro produce $r=-4$. La derivada local correcta al comienzo no garantiza una solución global.

## 3. Existencia, unicidad y estabilidad

Antes de entrenar hay que verificar que el problema matemático esté bien definido. La condición de Lipschitz local de $F(t,u)$ respecto a $u$, junto con continuidad, da existencia y unicidad local para $u'=F(t,u)$ con un valor inicial dado; la extensión a todo el dominio requiere hipótesis adicionales. En ecuaciones de frontera pueden aparecer autovalores o modos nulos. Una condición mal especificada puede ser incompatible o admitir infinitas soluciones. La red no corrige por sí sola un modelo físico inconsistente. Por ejemplo, en Poisson con condiciones de Neumann puras es necesario que las fuentes satisfagan una condición de compatibilidad; además, sumar una constante a la solución conserva sus derivadas. Se requiere una referencia de potencial o temperatura para fijar esa constante.

Una propiedad distinta de la unicidad es la estabilidad: perturbaciones pequeñas en los datos, frontera o residual deben producir perturbaciones controladas en la solución. Un problema inverso mal condicionado puede amplificar ruido incluso si tiene solución única. Esta diferencia es esencial para interpretar una PINN como algoritmo científico, no únicamente como arquitectura de redes. En las secciones siguientes deduciremos dos cotas sencillas que explican cuándo el residual puede dar información sobre el error. No extenderemos esas cotas sin demostrarlo a ecuaciones no lineales o dominios complejos.

## 4. Derivadas de una red respecto de coordenadas

Para una neurona suave $u=\tanh(wx+b)$, la derivada es

$$u'=w(1-u^2),\qquad u''=-2w^2u(1-u^2).$$

Se aplica la regla de la cadena con respecto a la coordenada, manteniendo fijos los pesos. Al entrenar la pérdida del residuo necesitaremos además derivadas de estas expresiones respecto a los pesos. Para una red $u=W_2\tanh(W_1x+b_1)+b_2$, cada unidad oculta aporta un término ponderado a las derivadas. La segunda derivada contiene factores cuadráticos del peso de entrada, por lo que el escalado de los argumentos importa tanto para la función como para el operador diferencial. Si una activación se satura, sus derivadas decrecen aunque su valor sea cercano a uno. ReLU es lineal a trozos y su segunda derivada clásica es cero casi en todas partes y no existe en los quiebres. Para una ecuación de segundo orden en forma fuerte, tanh suele ser una elección más natural. Una formulación débil puede admitir funciones menos regulares.

**Ejemplo 3.** Para $w=2$, $b=-0.3$, en $x=0.15$ se tiene $u=0$, $u'=2$ y $u''=0$. La segunda derivada cambia de signo al cruzar ese punto. El laboratorio A verifica ambas derivadas contra diferencias centrales; las diferencias numéricas son pequeñas, pero no idénticamente cero por truncamiento y redondeo.

![Activación suave y sus derivadas](figuras/01-derivadas.png)

## 5. Diferenciación automática y gradientes mixtos

En PyTorch se declara la coordenada con `requires_grad=True`. La llamada `torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)` calcula un producto vector-Jacobiano. Para una MLP que opera independientemente sobre cada fila de un lote, la suma de salidas permite recuperar las derivadas de cada salida con respecto a su propia fila. Esto dejaría de ser cierto si existieran dependencias entre las muestras, por ejemplo normalización por estadísticas de lote en modo entrenamiento. Para múltiples coordenadas $z=(x,t)$, la primera derivada devuelve ambas componentes. La segunda derivada respecto a $x$ se obtiene diferenciando solamente la componente espacial y extrayendo su componente espacial otra vez.

```python
u = model(z)
du = torch.autograd.grad(u, z, torch.ones_like(u), create_graph=True)[0]
ux = du[:, 0:1]
ut = du[:, 1:2]
uxx = torch.autograd.grad(ux, z, torch.ones_like(ux), create_graph=True)[0][:, 0:1]
r = ut - 0.3 * uxx
loss = r.square().mean()
loss.backward()
```

No se debe ejecutar la evaluación del residual dentro de `torch.no_grad()`, pues se necesita construir el grafo de derivación respecto a coordenadas. Se pueden desprender las salidas al convertirlas a NumPy, una vez terminado el cálculo de derivadas. La diferenciación automática evita elegir un paso de diferencias finitas, pero opera con aritmética finita y no elimina errores de implementación o aproximación de la red.

**Ejemplo 4.** Si $u=a x^2$, $r=-u''-f=-2a-f$, para una fuente constante $f=4$ el mínimo de $r^2$ ocurre en $a=-2$. La derivada del objetivo respecto a $a$ es $-4r$, no la segunda derivada de la función respecto de $x$. Son dos niveles de diferenciación que conviene identificar antes de programar.

## 6. Condiciones iniciales suaves y duras

Calin §2.5.1 propone penalizar la condición inicial o incorporarla a una función de prueba. Para el problema de primer orden $u(0)=u_0$ se puede escribir

$$u_\theta(t)=u_0+tN_\theta(t).$$

El valor inicial se cumple para cualquier peso, siempre que la red sea finita allí. Derivando se obtiene $u'_\theta=N_\theta+tN'_\theta$. La expresión del residual cambia y por tanto también el paisaje de optimización. La restricción dura no es una ponderación muy grande: restringe directamente el conjunto de funciones representables. En un intervalo con $t_0\ne0$ se utiliza $t-t_0$. Para una ecuación de segundo orden, un ansatz que satisface posición y velocidad inicial es $u=u_0+v_0t+t^2N_\theta(t)$. Su derivada segunda es $2N_\theta+4tN'_\theta+t^2N''_\theta$. El factor constante de la red es convencional y puede absorberse en sus pesos. Esta construcción se relaciona con la expansión de Taylor en el instante inicial.

**Ejemplo 5.** Para $q''+\omega^2q=0$, $q(0)=1$, $q'(0)=0$, se toma $q=1+t^2N(t)$. El residual en cero exige $2N(0)+\omega^2=0$. Por tanto el valor requerido de $N(0)$ es $-\omega^2/2$, coherente con la expansión de $\cos(\omega t)$. No se necesita suministrar esa expansión como etiqueta durante el ajuste.

## 7. Fronteras Dirichlet, Neumann y Robin

Para un intervalo normalizado, si $u(0)=a$ y $u(1)=b$, la función de prueba

$$u_\theta(x)=(1-x)a+xb+x(1-x)N_\theta(x)$$

impone exactamente los dos extremos. Su segunda derivada es $-2N+2(1-2x)N'+x(1-x)N''$. Para una frontera Neumann se prescribe una derivada normal, no un valor. En una dimensión la normal exterior tiene signo negativo en el extremo izquierdo y positivo en el derecho. Robin combina un valor y una derivada: $\alpha u+\beta\partial_n u=g$. Para condiciones generales puede ser más sencillo usar una penalización que diseñar una función de distancia suave que satisfaga toda la frontera. Los métodos duros requieren que las restricciones sean compatibles, y multiplicar por una función que se anula puede dificultar representar variaciones abruptas cerca de la frontera.

**Ejemplo 6.** Si $u(0)=2$, $u(1)=3$, y $N=4$, entonces $u=2+x+4x(1-x)$, de donde $-u''=8$. Ambos extremos son exactos. En esta ecuación de Poisson la solución se conoce incluso sin optimizar; es un caso de prueba excelente para verificar signos de la implementación.

## 8. Adimensionalización y escalas

La suma de magnitudes con unidades incompatibles no debe interpretarse como una norma física natural. Supongamos $T=T_a+\Delta T u$ y $t=t_c\tau$. En el enfriamiento $dT/dt=-k(T-T_a)$ resulta $du/d\tau=-(kt_c)u$. Elegir $t_c=1/k$ cuando $k$ es conocido reduce el coeficiente a uno. Para un problema inverso se debe utilizar una escala conocida y conservar el coeficiente adimensional desconocido. La ecuación de calor $T_t=\kappa T_{xx}$, usando $x=L\xi$ y $t=t_c\tau$, se transforma en $u_\tau=(\kappa t_c/L^2)u_{\xi\xi}$. El número de Fourier compara tiempo de observación con tiempo difusivo. Si las entradas se normalizan en el preprocesamiento, la regla de la cadena debe incluir los factores correspondientes. Autograd los incluye automáticamente si la transformación se realiza dentro del grafo y se diferencia respecto a la coordenada física.

**Ejemplo 7.** Con $L=0.1\,\mathrm m$, $\kappa=10^{-5}\,\mathrm{m^2/s}$, $t_c=1000\,\mathrm s$, el número de Fourier es uno. Si se usa un segundo como escala, el coeficiente es 0.001 y la evolución temporal parece mucho más lenta. No es un cambio de material, solamente de unidades.

## 9. Colocación, muestreo y cuadratura

La pérdida residual discreta aproxima una norma integral. Si $z_i$ son uniformes en un dominio de volumen $V$, el promedio estima $V^{-1}\int_\Omega r^2$. Una distribución de colocación no uniforme cambia la medida implícita salvo que se empleen pesos de importancia. La colocación adaptativa permite concentrar puntos en regiones de mayor residual, pero no debe olvidar el resto del dominio. Para fronteras e iniciales se necesitan conjuntos específicos; muestrear al azar el interior de un rectángulo tiene probabilidad cero de alcanzar exactamente los bordes. Separar puntos de ajuste y diagnóstico permite observar si la red solo ha satisfecho las ecuaciones en una muestra finita.

**Ejemplo 8.** En $[0,1]$ la función $v(x)=\sin(10\pi x)$ cumple las fronteras homogéneas. Para el problema $-u''=0$ la solución única es cero. Sin embargo, en los once nodos $j/10$ tanto $v$ como su residual se anulan. Entre nodos el residual alcanza $100\pi^2$. El laboratorio B obtiene RMS residual $7.15\times10^{-13}$ en los nodos y 697.54 sobre una cuadrícula densa. Es un contraejemplo exacto salvo errores de punto flotante, no una afirmación de que toda red entrenada produzca esa función.

![Aliasing del residual](figuras/02-aliasing.png)

## 10. Colocación clásica y función de prueba

Antes de entrenar una red compleja conviene establecer una referencia. Para $-u''=f$ y condiciones homogéneas, elegimos $u_n=\sum_{j=0}^{n-1}c_j x(1-x)x^j$. Cada base satisface Dirichlet. Al evaluar el operador en puntos $x_i$ se obtiene la matriz $A_{ij}=-\phi_j''(x_i)$ y se resuelve $\min_c\|Ac-f\|_2^2$. Se recomienda SVD o QR en lugar de formar las ecuaciones normales, porque estas elevan al cuadrado el número de condición. Esta es una versión de colocación por mínimos cuadrados con bases fijas; no es una PINN profunda. Ayuda a separar el valor de una representación entrenable del valor de imponer físicamente el operador y las fronteras.

**Ejemplo 9.** Para una sola base $\phi=x(1-x)$ y fuente 2, $A=2$ para todos los puntos. El coeficiente óptimo es uno. Si la fuente es $\pi^2\sin(\pi x)$, una base única no basta; agregar monomios mejora la capacidad pero deteriora la condición. En el laboratorio C, diez bases alcanzan RMSE $3.67\times10^{-10}$ con número de condición $2.43\times10^5$. El resultado no implica que monomios sean adecuados para grados arbitrariamente altos; Chebyshev y otras bases ortogonales suelen ser alternativas útiles.

![Error y condicionamiento de colocación lineal](figuras/03-colocacion.png)

## 11. Optimización, ponderaciones y diagnóstico

El gradiente total es la suma ponderada de los gradientes de cada componente. Si los términos de pérdida difieren por muchos órdenes de magnitud, una actualización puede casi ignorar una restricción. Adimensionalizar es el primer paso; luego se pueden ajustar pesos con una validación física, estrategias adaptativas o métodos de restricciones. No basta igualar valores de pérdida: sus gradientes pueden diferir en escala y dirección. Adam usa momentos estimados de gradientes y resulta conveniente al inicio del entrenamiento; L-BFGS aproxima información de curvatura mediante diferencias entre iteraciones. En una búsqueda lineal es necesario que la función objetivo sea consistente entre llamadas, por lo que el laboratorio conserva fijos los puntos durante L-BFGS. La función `closure` recalcula el residual, pone gradientes a cero y ejecuta backward. Si se remuestrean los puntos dentro de la closure, se pierde coherencia en la búsqueda de descenso. Ambos métodos pueden detenerse lejos de la solución correcta y necesitan diagnóstico independiente. Se reporta la curva Adam por separado: las evaluaciones internas de L-BFGS no equivalen a épocas.

**Ejemplo 10.** Si $J_r=0.01$, $J_b=0.1$, con $\lambda_b=10$ se obtiene $J=1.01$. Reducir la frontera a 0.001 puede disminuir el objetivo aun si el residual aumenta. Por ello hay que registrar las componentes y no interpretar solo la curva total como precisión física.

## 12. Enfriamiento de Newton y cota de error

Si $u'=-ku$ y $u(0)=1$, entonces $u=e^{-kt}$. Para una aproximación $v$ con residual $r=v'+kv$, el error $e=v-u$ cumple $e'+ke=r$. Multiplicando por el factor integrante $e^{kt}$ e integrando,

$$e(t)=e^{-kt}e(0)+\int_0^t e^{-k(t-s)}r(s)\,ds.$$

Para $k>0$ obtenemos $|e(t)|\le e^{-kt}|e(0)|+(1-e^{-kt})\|r\|_\infty/k$. Si $k=0$, la contribución residual se acota por $t\|r\|_\infty$. Esta cota usa el residual sobre el intervalo entero, no el máximo calculado en un conjunto pequeño de colocación. Para un sistema inestable la amplificación puede ser mayor. En el laboratorio D ambas redes parten de los mismos pesos y se optimizan con Adam y L-BFGS. Las condiciones duras eliminan el error inicial, pero no obligan a minimizar más eficazmente el residual en los demás instantes.

**Ejemplo 11.** Si $k=2$, $e(0)=0$ y $\|r\|_\infty\le0.01$, entonces $|e(1)|\le0.005(1-e^{-2})\approx0.00432$. Esta garantía es condicional a una cota válida sobre todo el intervalo, no a un promedio de residuo.

![Comparación de solución de enfriamiento](figuras/04-enfriamiento.png)

![Pérdidas de Adam y residuos de enfriamiento](figuras/05-perdidas.png)

La red suave obtiene RMSE $1.00\times10^{-5}$ y la dura $1.84\times10^{-5}$ en una malla de 501 puntos. La referencia `solve_ivp` obtiene $6.26\times10^{-12}$ con tolerancias estrictas. En esta ecuación sencilla el integrador es mucho más preciso. La condición dura sí cumple exactamente el valor inicial, mientras que la suave deja un error de $8.02\times10^{-7}$. No confundir la satisfacción de una restricción con la calidad de toda la solución.

## 13. Poisson y estimación de error

Para $-u''=\pi^2\sin(\pi x)$, $u(0)=u(1)=0$, la solución exacta es $\sin(\pi x)$. Se toma $v=x(1-x)N_\theta$ y se minimiza el promedio de $r=-v''-f$. El error satisface $-e''=r$ y $e=0$ en la frontera. Multiplicar por $e$ e integrar por partes da $\|e'\|_2^2=\int re$. Cauchy-Schwarz y Poincaré, con constante $1/\pi$ en el intervalo unitario, implican $\|e\|_2\le\|r\|_2/\pi^2$. Si la frontera no es exacta, se necesita contabilizar el error de frontera mediante una extensión. La regularidad y el dominio son hipótesis de esta cota. En el laboratorio E la red de Poisson obtiene RMSE $3.90\times10^{-7}$ y residual RMS $2.68\times10^{-4}$. La colocación lineal del laboratorio C es incluso más precisa para este problema suave. Esta comparación no usa presupuestos de cómputo idénticos, pero establece la importancia de referencias sencillas.

**Ejemplo 12.** Si $\|r\|_2=0.002$, la cota sobre $\|e\|_2$ es aproximadamente 0.000203. El residual debe medirse en una norma integral suficientemente bien aproximada.

![Poisson con condición dura](figuras/06-poisson.png)

## 14. Ecuación del calor

En un medio unidimensional homogéneo, sin fuentes y con difusividad constante, $u_t=\alpha u_{xx}$. Para $u(x,0)=\sin(\pi x)$ y fronteras nulas se propone separación $u=X(x)T(t)$. La ecuación espacial con extremos nulos tiene modos $\sin(n\pi x)$ y cada modo decae como $e^{-\alpha n^2\pi^2t}$. En particular, el primer modo produce la solución utilizada para verificar nuestra PINN. Si se incorpora la condición inicial con $v=\sin(\pi x)+t x(1-x)N_\theta(x,t)$, las fronteras se cumplen en aritmética exacta y el valor inicial también. La red no necesita recibir valores de la solución para aprender la evolución; únicamente recibe la condición inicial, la ecuación y las coordenadas de colocación. Se usa una MLP de dos entradas y una salida. Para evaluar se construye una malla independiente de 61 por 61 puntos. El residual contiene una primera derivada temporal y una segunda espacial; intercambiar índices produce una ecuación diferente.

**Ejemplo 13.** Con $\alpha=0.3$, en $t=1$ la amplitud del modo fundamental es $e^{-0.3\pi^2}\approx0.05177$. Para el segundo modo la tasa de decaimiento es cuatro veces mayor. La red debe representar tanto el decaimiento como la geometría espacial sin introducir oscilaciones incompatibles.

![Campo de calor exacto, PINN y error](figuras/07-calor.png)

En la ejecución de referencia se obtiene RMSE $1.87\times10^{-4}$ y residual RMS 0.00456. Las fronteras son cero hasta precisión numérica. Un error pequeño en este modo suave no demuestra rendimiento en capas térmicas abruptas o en geometrías de mayor dimensión.

## 15. Formulación débil y energía

La forma fuerte exige derivadas de orden alto en cada punto. En Poisson, integrar por partes con una función de prueba $w$ que se anula en la frontera conduce a $\int u'w'=\int fw$. En una formulación variacional se puede minimizar $\mathcal E(v)=\tfrac12\int(v')^2-\int fv$ sobre funciones con frontera correcta. La primera variación en dirección $w$ es precisamente la diferencia entre ambos lados de la ecuación débil. Si el problema es coercivo, la energía caracteriza el mínimo. Las PINNs de residual fuerte, los métodos de Ritz y los métodos débiles son distintos aunque utilicen redes para representar la función. Para un operador no autoadjunto o una ecuación evolutiva general, no se puede inventar un funcional de energía sin justificar su variación. La cuadratura y la elección de funciones de prueba se vuelven parte del método. En esta clase solo se implementa la forma fuerte y la referencia de colocación; la forma débil queda como extensión para la unidad de ecuaciones de física matemática.

**Ejemplo 14.** Para fuente 2 y $v=cx(1-x)$, la energía es $c^2/6-c/3$. Su derivada respecto a $c$ es $(c-1)/3$ y el mínimo es $c=1$. Se obtiene la misma solución exacta que en colocación por un principio variacional diferente.

## 16. Introducción a problemas inversos

Supongamos desconocido $k$ en $u'+ku=0$. Si solo se dispone de la ecuación y $u(0)=1$, cada $k>0$ admite una solución exponencial; el problema inverso no es identificable sin evidencia adicional. Se agregan mediciones $y_i$ y se optimizan conjuntamente los parámetros de la red y el coeficiente. Parametrizar $k=e^\rho$ garantiza positividad. El gradiente parcial del residual respecto a $\rho$ a red fija es $e^\rho u$. Es posible que múltiples combinaciones de función y parámetros ajusten datos ruidosos y residuos aproximadamente. La identificación requiere analizar sensibilidad, incertidumbre, rango temporal observado y posibles sesgos del modelo físico. El laboratorio F utiliza veinte observaciones sintéticas y compara contra mínimos cuadrados no lineales del modelo analítico, que es una referencia apropiada cuando la forma funcional se conoce. La PINN obtiene $k=1.70530$ frente al verdadero 1.7 y la referencia obtiene 1.70646. Esta diferencia pequeña no demuestra mejor estimación estadística en general; se trata de una realización de ruido.

**Ejemplo 15.** Con una sola lectura exacta $u(1)=0.2$, $k=-\ln 0.2=1.60944$. Si el valor inicial también fuera desconocido, una sola lectura no determinaría simultáneamente amplitud y tasa. Conviene diseñar mediciones en tiempos distintos y examinar el Jacobiano de sensibilidad. El análisis completo de problemas inversos se reserva para la Unidad 28.

![Identificación del coeficiente de enfriamiento](figuras/08-inversa.png)

## 17. Evaluación científica y límites

Una PINN aprende una aproximación para una ecuación, dominio y conjunto de condiciones particulares. Generalizar a otros coeficientes o condiciones requiere entrenar un modelo paramétrico, diseñar un operador neuronal o resolver un nuevo problema. Evaluar en una malla más fina dentro del mismo dominio mide precisión espacial o temporal, no generalización a otro experimento. Una evaluación honesta incluye RMSE y error máximo contra solución analítica cuando existe, residual en puntos independientes, errores de frontera, conservación cuando corresponde, costo de entrenamiento e inferencia, sensibilidad a semillas y densidad de colocación. Para medir costo deben usarse el mismo hardware y tolerancias comparables; en estos laboratorios no se mide tiempo de forma sistemática. La red no sustituye automáticamente métodos de elementos finitos, diferencias finitas o integradores adaptativos. Los métodos clásicos suelen ser más eficientes en problemas de baja dimensión y bien estructurados. Las redes pueden resultar atractivas cuando se combinan datos dispersos, restricciones y parámetros, pero cada aplicación debe demostrar esa ventaja.

**Ejemplo 16.** Una red con RMSE $10^{-4}$ puede ser insuficiente para estimar un pequeño flujo si su derivada tiene error $10^{-2}$. El observable de interés define qué precisión necesitamos. Cuando no hay solución exacta, compara con refinamiento de malla, balances integrales, datos independientes y una referencia numérica de tolerancia conocida.

## 18. Laboratorios y proyecto integrador

Ejecuta los laboratorios A–F en orden. A verifica derivadas; B muestra aliasing; C construye una referencia lineal; D compara condiciones suaves y duras e integración clásica; E resuelve Poisson y calor; F identifica un coeficiente. A–C no requieren PyTorch; D–F requieren su instalación opcional (versión CPU o CUDA existente). Los experimentos de referencia se ejecutaron en CPU, doble precisión y una semilla por red. Para el proyecto, resuelve el oscilador amortiguado $q''+0.4q'+4q=0$, $q(0)=1$, $q'(0)=0$, en $[0,5]$. Usa la solución analítica $q=e^{-0.2t}[\cos(\sqrt{3.96}t)+(0.2/\sqrt{3.96})\sin(\sqrt{3.96}t)]$ únicamente para evaluación. Compara ansatz duro y penalización, dos densidades de puntos y tres semillas. Reporta error de posición y velocidad, residual, condiciones iniciales y energía $E=(q'^2+4q^2)/2$. Verifica que $dE/dt=-0.4q'^2$. Contrasta con solve_ivp sobre la misma malla. Escribe una conclusión que distinga calidad de solución y costo, y conserva resultados negativos. Consulta la evaluación para la rúbrica independiente.

## 19. Formulario y errores frecuentes

Residuo fuerte: $r=\mathcal N[u_\theta]-f$. Condición inicial dura de primer orden: $u_0+tN$. Segundo orden: $u_0+v_0t+t^2N$. Dirichlet en intervalo: $(1-x)a+xb+x(1-x)N$. Calor: $r=u_t-\alpha u_{xx}$. Poisson: $r=-u''-f$. Pérdida: promedio de cuadrados ponderados. Error de enfriamiento: factor integrante; error de Poisson: energía y Poincaré. Positividad de parámetro: exponencial de un parámetro libre. Los errores más frecuentes son usar ReLU sin considerar la segunda derivada, omitir `create_graph=True`, diferenciar respecto a pesos en lugar de coordenadas, mezclar unidades, evaluar solo en puntos de ajuste, interpretar pérdida baja como garantía universal, cambiar los puntos dentro de L-BFGS y comparar contra una referencia sin verificar sus tolerancias. Otro error es considerar una restricción incorporada como un dato entrenado. La arquitectura impone condiciones incluso antes de empezar el entrenamiento, pero puede introducir sesgo de representación.

## 20. Cierre y autoevaluación

Antes de avanzar, deduce sin consultar la solución el ansatz de una ecuación de segundo orden con condiciones iniciales, y demuestra la cota de error para enfriamiento. Explica por qué el contraejemplo sinusoidal del laboratorio B no contradice la unicidad de Poisson. Identifica dónde actúa la diferenciación automática y dónde actúa el optimizador. Justifica por qué una PINN puede producir una aproximación inferior a una base fija aunque posea más parámetros. Completa los diez ejercicios y luego contrasta con el notebook de soluciones. La prueba escrita se califica sobre veinte puntos y el proyecto tiene rúbrica separada; la mera disponibilidad de la clase no implica aprobación. En la Clase 50 estudiaremos sistemas dinámicos y Neural ODEs, donde distinguiremos aproximar directamente una trayectoria de aprender un campo vectorial e integrarlo. La elección del método dependerá de la estructura física y de las observaciones disponibles.
