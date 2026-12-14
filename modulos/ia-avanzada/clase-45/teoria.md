# Clase 45 — Modelos de difusión

**Módulo IV · Unidad 21 · IRBIS ML.** Tiempo orientativo: 12–14 horas. Requisitos: probabilidad multivariada (15), inferencia variacional (20), GMM (33), backpropagation (37), autoencoders y VAE (44). Lectura principal: Prince, capítulo 18. Usaremos la notación DDPM habitual, distinta de la del libro: el acumulado que Prince denota por alfa se escribe aquí $\bar\alpha_t$. Las conexiones con score matching, procesos estocásticos y física son ampliaciones didácticas.

## 0. Ruta de aprendizaje

Un modelo de difusión construye una transformación estocástica entre la distribución de datos y una distribución sencilla. En lugar de aprender directamente a producir una observación desde un vector aleatorio, aprende transiciones que revierten pequeñas cantidades de corrupción. La dificultad de generar una señal completa se reparte así entre muchas etapas. Esto no significa que cada transición inversa sea conocida ni que una muestra generada sea idéntica a una observación original.

Comenzaremos con una cadena de Markov gaussiana prescrita, deduciremos la distribución a cualquier tiempo y la posterior de un paso. Después formularemos un modelo inverso, derivaremos su cota variacional y aprenderemos a predecir ruido. Estableceremos la conexión con el gradiente de log-densidad, llamado score, y con el proceso de Ornstein–Uhlenbeck. Terminaremos entrenando una red pequeña y verificando cobertura y dispersión de cuatro regímenes sintéticos. No se requiere GPU ni un modelo de imágenes preentrenado.

## 1. Generación y pérdida progresiva de información

En la clase anterior, un VAE comprimía una entrada a un código latente probabilístico. Una GAN aprendía una transformación de ruido a datos mediante competencia adversarial. En difusión, los estados intermedios suelen conservar la dimensión de la observación: para $x_0\in\mathbb R^d$, cada $x_t\in\mathbb R^d$. No existe necesariamente un cuello de botella dimensional. Lo que cambia es cuánto informa el estado sobre la observación original.

El proceso directo es conocido de antemano. El inverso se aprende a partir de muestras de entrenamiento. Esta asimetría permite disponer de pares ruidosos y limpios sin etiquetado externo. El índice $t$ representa cantidad de corrupción, no necesariamente tiempo físico. Una señal con 64 muestras temporales puede ser una sola observación de dimensión 64; a cada índice de difusión se añade ruido a las 64 coordenadas, no se avanza un instante del oscilador.

**Ejemplo 1.** Una imagen monocromática de 32 por 32 tiene 1024 coordenadas en cada estado. Con 100 pasos, una trayectoria completa contiene 101 imágenes, pero durante el entrenamiento normalmente basta construir una entrada ruidosa a un tiempo aleatorio. No hay que almacenar toda la trayectoria. El ahorro de memoria no implica que la generación pueda hacerse siempre en un único paso.

## 2. Proceso directo: cadena de Markov

Sea $T$ el número de pasos, $0<\beta_t<1$ y $\alpha_t=1-\beta_t$. Definimos una distribución de transición normal:

$$q(x_t\mid x_{t-1})=\mathcal N(x_t;\sqrt{\alpha_t}x_{t-1},\beta_t I).$$

Equivalente al muestreo $x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}\epsilon_t$, con $\epsilon_t\sim\mathcal N(0,I)$ independientes del pasado y entre sí. La independencia condicional implica $q(x_{1:T}\mid x_0)=\prod_{t=1}^T q(x_t\mid x_{t-1})$. Dada la posición actual, no hace falta conocer los estados anteriores para simular el siguiente. El calendario de ruido determina la intensidad de cada transición.

La escala de la señal disminuye y la covarianza del ruido aumenta; no se trata de sumar ruido de varianza constante sin atenuar. Si el estado ya es normal estándar, entonces la transformación preserva exactamente su distribución porque la covarianza nueva es $(\alpha_t+\beta_t)I=I$. Esta propiedad se denomina preservación de varianza de la normal estándar, no preservación de la varianza de cualquier distribución inicial.

**Ejemplo 2.** Con $x_0=3$, $\beta_1=0.36$, la primera distribución es normal con media $2.4$ y varianza $0.36$. Una realización con $\epsilon_1=-1$ vale $1.8$. La desviación estándar es $0.6$, no $0.36$. Una realización individual puede alejarse de cero aunque la media se acerque.

## 3. Deducción de la marginal cerrada

Definimos $\bar\alpha_0=1$ y $\bar\alpha_t=\prod_{s=1}^t\alpha_s$. Expandamos dos pasos:

$$x_2=\sqrt{\alpha_2\alpha_1}x_0+\sqrt{\alpha_2\beta_1}\epsilon_1+\sqrt{\beta_2}\epsilon_2.$$

La suma de los dos ruidos es gaussiana y tiene covarianza $(\alpha_2\beta_1+\beta_2)I=(1-\alpha_1\alpha_2)I$. La misma idea se prueba por inducción. Supongamos que la covarianza condicionada en $x_0$ al tiempo anterior es $(1-\bar\alpha_{t-1})I$. La nueva es $\alpha_t(1-\bar\alpha_{t-1})I+\beta_t I=(1-\bar\alpha_t)I$. La media se multiplica por $\sqrt{\alpha_t}$. Por consiguiente,

$$\boxed{q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)}.$$

Podemos muestrear directamente:

$$x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon.$$

El ruido agregado $\epsilon$ representa una combinación normalizada de innovaciones anteriores. No es necesariamente el ruido de la última transición. Si se generan distintos tiempos usando un mismo ruido agregado, las marginales son correctas pero la dependencia conjunta no coincide en general con la cadena de Markov. Para dibujar una trayectoria física de la cadena deben usarse innovaciones independientes por paso.

**Ejemplo 3.** Con $\beta_1=0.1$, $\beta_2=0.2$, el acumulado es $0.9\cdot0.8=0.72$. Para $x_0=2$, la media a dos pasos es $2\sqrt{0.72}\approx1.6971$ y la varianza $0.28$. No es correcto sumar ambas betas para obtener la varianza.

![Marginales simuladas y calendario de ruido](figuras/01-directa.png)

El laboratorio A verifica la media y varianza con 40 000 trayectorias independientes iniciadas en dos y visualiza cómo una mezcla de dos modos se aproxima a una normal. Al paso 100, la media simulada es 0.12945 frente a 0.13204 teórica y la varianza 0.99255 frente a 0.99564; el acumulado terminal es 0.00435862. Las barras de histograma tienen normalización de densidad, no representan probabilidades puntuales.

## 4. Calendario, SNR y distribución terminal

Si la distribución inicial tiene media $m_0$ y covarianza $C_0$, por esperanza total y covarianza total obtenemos $m_t=\sqrt{\bar\alpha_t}m_0$, $C_t=\bar\alpha_t C_0+(1-\bar\alpha_t)I$. Una distribución no gaussiana no se vuelve exactamente normal en un número finito de pasos con acumulado positivo, aunque puede aproximarse bien. La condición $\bar\alpha_T\approx0$ justifica usar una normal estándar como prior terminal. No basta comprobar solo media y varianza para garantizar que una distribución sea normal.

Definimos SNR nominal $\bar\alpha_t/(1-\bar\alpha_t)$, que coincide con la relación señal-ruido por componente si la señal tiene segundo momento unitario. Para señales de energía diferente hay que multiplicar por su segundo momento. A alta SNR predominan detalles de los datos; a baja SNR se pierde gran parte de la información individual. Las agendas lineales, cosenoidales y otras distribuyen los niveles de corrupción de formas diferentes. No hay una agenda óptima universal.

**Ejemplo 4.** Para $\bar\alpha_t=0.8$, SNR nominal 4, o $10\log_{10}4=6.02$ dB. Para acumulado 0.01, SNR 0.0101, aproximadamente -19.96 dB. El decibelio se calcula aquí para una razón de potencias, no de amplitudes.

El calendario del laboratorio usa 100 pasos, betas lineales de 0.005 a 0.10. La última beta no es especialmente pequeña; la elección reduce el costo para CPU y facilita observar errores de aproximación inversa. Trabajamos en unidades adimensionales y no interpretamos cada paso como un segundo.

## 5. Posterior condicionada: deducción por Bayes

Durante entrenamiento conocemos $x_0$ y podemos calcular la distribución del estado previo dado $x_t$ y $x_0$. Para $t\ge2$:

$$q(x_{t-1}\mid x_t,x_0)\propto q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0).$$

Escribamos $u=x_{t-1}$, $a=\alpha_t$, $b=\beta_t$, $A=\bar\alpha_t$, $P=\bar\alpha_{t-1}$. El negativo del logaritmo, salvo constantes independientes de $u$, es

$$\frac{\|x_t-\sqrt a u\|^2}{2b}+\frac{\|u-\sqrt P x_0\|^2}{2(1-P)}.$$

Expandimos los cuadrados. El coeficiente de $\|u\|^2/2$ es la precisión $a/b+1/(1-P)=(1-A)/(b(1-P))$. El término lineal negativo es $u^T(\sqrt a x_t/b+\sqrt P x_0/(1-P))$. Completando el cuadrado, la varianza es la inversa de la precisión y la media es esa varianza multiplicada por el coeficiente lineal. Recuperamos

$$\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t,$$

$$\boxed{\tilde\mu_t=\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t}.$$

**Ejemplo 5.** Para las betas 0.1 y 0.2 del ejemplo 3, $\tilde\beta_2=0.2(0.1)/0.28=1/14$. Si $x_0=2$ y $x_2=1$, la media es $(\sqrt{0.9}\cdot0.2\cdot2+\sqrt{0.8}\cdot0.1)/0.28\approx1.6746$. Las dos medias condicionadas aportan información a través de precisiones, no se trata de promediarlas sin ponderación.

![Producto de gaussianas y posterior de un paso](figuras/02-posterior.png)

En laboratorio B, para t=40, x0=2 y xt=0.4, la media obtenida por ambas parametrizaciones es 0.467408 y la varianza 0.041263.

Al tiempo uno, el previo condicionado en $x_0$ es una masa puntual, no una gaussiana no degenerada. La fórmula límite produce varianza cero y media $x_0$. En la cota variacional se maneja el primer paso como reconstrucción, no como KL entre normales de varianza cero.

## 6. La reversa exacta no es la posterior condicionada en el dato

Para generar muestras nuevas no conocemos $x_0$. Necesitamos $q(x_{t-1}\mid x_t)$, que se obtiene marginalizando $x_0$ con su posterior dado $x_t$. Esta distribución puede ser una mezcla multimodal, aun cuando $q(x_{t-1}\mid x_t,x_0)$ sea siempre gaussiana. El término $x_0$ que aparece en la media exacta no está disponible en generación; se reemplaza por una estimación aprendida.

La ley de covarianza total muestra por qué la incertidumbre inversa es más amplia que la varianza condicionada: $\operatorname{Cov}(x_{t-1}\mid x_t)=\tilde\beta_t I+c_t^2\operatorname{Cov}(x_0\mid x_t)$, con $c_t=\sqrt{\bar\alpha_{t-1}}\beta_t/(1-\bar\alpha_t)$. El segundo término captura la incertidumbre sobre la señal original. En general no es isotrópico. Por eso una media correcta con una varianza fija no garantiza un muestreador exacto.

**Ejemplo 6.** Si el generador solo produce $x_0=\pm2$ equiprobables y se observa un estado ruidoso igual a cero, ambas señales tienen la misma probabilidad posterior. Su media condicional es cero, que no es una muestra posible del generador. Este caso muestra la diferencia entre estimación por mínimos cuadrados y generación de muestras.

## 7. Modelo probabilístico inverso y ELBO

Definimos $p(x_T)=\mathcal N(0,I)$ y transiciones aprendidas $p_\theta(x_{t-1}\mid x_t)=\mathcal N(\mu_\theta(x_t,t),\sigma_t^2I)$ con varianza positiva para la formulación probabilística. La conjunta es $p_\theta(x_{0:T})=p(x_T)\prod_t p_\theta(x_{t-1}\mid x_t)$. La densidad marginal de los datos exige integrar todos los estados intermedios. Como en VAE, multiplicamos y dividimos por la distribución del proceso directo y aplicamos Jensen:

$$\log p_\theta(x_0)\ge E_q[\log p_\theta(x_{0:T})-\log q(x_{1:T}\mid x_0)].$$

Para descomponer la cota, factoricemos la cadena directa condicionada en $x_0$ en orden inverso: $q(x_{1:T}\mid x_0)=q(x_T\mid x_0)\prod_{t=2}^Tq(x_{t-1}\mid x_t,x_0)$. Esto es válido por Markov condicional y Bayes. Al sustituir y agrupar los logaritmos obtenemos la negativa de ELBO:

$$\mathcal J= D_{KL}(q(x_T\mid x_0)\Vert p(x_T)) + \sum_{t=2}^T E_q[D_{KL}(q(x_{t-1}\mid x_t,x_0)\Vert p_\theta(x_{t-1}\mid x_t))]-E_q[\log p_\theta(x_0\mid x_1)].$$

El primer término cuantifica el desajuste terminal y no depende de la red si el calendario es fijo. Los términos intermedios comparan gaussianas; el último mide reconstrucción. La cota no es necesariamente la log-verosimilitud exacta. La diferencia es una KL entre la cadena directa y el posterior del modelo generativo.

**Ejemplo 7.** Si $x_0=2$, acumulado terminal 0.01, la distribución terminal condicionada es $N(0.2,0.99)$. Su KL al prior es $\tfrac12(0.04+0.99-1-\ln0.99)\approx0.020025$. Esta magnitud es por observación escalar y crece si se mantienen muchas coordenadas informativas.

## 8. Predicción de ruido: parametrización de la media

Sustituimos $x_0=(x_t-\sqrt{1-\bar\alpha_t}\epsilon)/\sqrt{\bar\alpha_t}$ en la fórmula del posterior. Como $\bar\alpha_t=\alpha_t\bar\alpha_{t-1}$, el coeficiente de $x_t$ se simplifica a $1/\sqrt{\alpha_t}$ y el del ruido a $-\beta_t/(\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t})$. Entonces podemos escribir

$$\boxed{\mu_\theta(x_t,t)=\frac1{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right)}.$$

El entrenamiento de una red para predecir el ruido agregado equivale a parametrizar la media inversa. Para $t\ge2$ y varianza inversa fija $\sigma_t^2$, el término de KL dependiente de la red es $\|\tilde\mu_t-\mu_\theta\|^2/(2\sigma_t^2)$. Sustituyendo la media en función de ruido:

$$w_t\|\epsilon-\epsilon_\theta\|^2,\qquad w_t=\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}.$$

La pérdida simple de DDPM elimina la ponderación dependiente de tiempo y toma el promedio de errores de ruido para tiempos muestreados uniformemente. Es una elección de objetivo, no una igualdad exacta con toda la negativa de ELBO. Deben declararse la normalización por dimensión y la política de muestreo temporal.

**Ejemplo 8.** Para $\beta_t=0.02$, $\alpha_t=0.98$, $\bar\alpha_t=0.5$, $\sigma_t^2=0.02$, el peso variacional del cuadrado vale $0.020408$. Duplicar el número de coordenadas sin cambiar la normalización puede duplicar el error sumado pero no necesariamente el error medio por coordenada.

## 9. Score: gradiente espacial de log-densidad

Definimos el score $s_t(x)=\nabla_x\log q_t(x)$. No es el gradiente respecto a parámetros de la red ni una probabilidad. Para una normal con media $m$ y covarianza $C$, $s(x)=-C^{-1}(x-m)$. Señala localmente la dirección de aumento de la densidad y tiene unidades inversas a las de $x$. En una mezcla, no basta usar el score del modo más próximo: el score es promedio de los scores de cada componente ponderado por sus responsabilidades.

Para deducir la relación con ruido, escribimos $q_t(x)=\int q(x\mid x_0)q_0(x_0)dx_0$. Cuando es lícito intercambiar gradiente e integral, dividimos la derivada por la marginal y aplicamos Bayes:

$$s_t(x)=E[\nabla_x\log q(x\mid x_0)\mid x].$$

El score condicional del kernel gaussiano es $-(x-\sqrt{\bar\alpha_t}x_0)/(1-\bar\alpha_t)=-\epsilon/\sqrt{1-\bar\alpha_t}$. Por tanto,

$$\boxed{E[\epsilon\mid x_t,t]=-\sqrt{1-\bar\alpha_t}s_t(x_t)}.$$

La pérdida cuadrática se minimiza con una esperanza condicional. En efecto, al escribir $\epsilon-f=(\epsilon-E[\epsilon\mid x])+ (E[\epsilon\mid x]-f)$, el término cruzado tiene esperanza cero. Así, entrenar a predecir el ruido permite estimar el score marginal aunque el score marginal exacto no esté disponible. Esto constituye la idea de denoising score matching. La incertidumbre condicional irreducible impide que el mejor predictor tenga siempre error nulo.

**Ejemplo 9.** Si $q_t=N(0,2)$ y $x_t=1$, el score es -0.5. Con acumulado 0.36, el predictor óptimo de ruido vale $0.8\cdot0.5=0.4$. Un score igual a cero en un punto no demuestra que el punto sea un máximo; también puede ser un mínimo entre modos.

![Densidades de mezcla y ruido óptimo por tiempo](figuras/03-score.png)

En laboratorio C se verifica por diferencias finitas el gradiente de log-densidad de una mezcla de dos gaussianas. El error máximo del score a t=70 fue 1.02e-10. Se utiliza logsumexp para evitar desbordamiento al calcular responsabilidades en las colas.

## 10. Identidad de Tweedie y estimación de señal

Reordenando la relación anterior:

$$\boxed{E[x_0\mid x_t]=\frac{x_t+(1-\bar\alpha_t)s_t(x_t)}{\sqrt{\bar\alpha_t}}}.$$

Esta es una forma de la identidad de Tweedie para observaciones gaussianas escaladas. Permite pasar de estimación de ruido a una estimación limpia. Es útil para comprender la reducción de ruido, pero la división por $\sqrt{\bar\alpha_t}$ puede amplificar errores cuando queda poca señal. En ese caso el resultado depende fuertemente del prior aprendido. La salida de un restaurador no debe confundirse con una medición.

**Ejemplo 10.** Con $x_t=0.3$, acumulado 0.25 y score -0.2, la media de la señal es $(0.3-0.15)/0.5=0.3$. Si el score cambia por 0.1, la señal estimada cambia 0.15. El factor de amplificación aumenta cuando el acumulado se acerca a cero.

## 11. Muestreo ancestral DDPM

Después de ajustar el modelo, se toma $x_T\sim N(0,I)$ y se recorre $t=T,\ldots,1$. En cada paso calculamos la media con el predictor de ruido y generamos $x_{t-1}=\mu_\theta(x_t,t)+\sigma_t\xi_t$. La varianza puede fijarse a $\beta_t$ o a $\tilde\beta_t$, entre otras elecciones. En el muestreador didáctico usamos esta última y omitimos ruido en $t=1$; esa decisión de muestreo no significa que la likelihood del primer paso tenga varianza nula. Un modelo que use varianza aprendida requiere una pérdida adecuada para estimarla.

El entrenamiento necesita típicamente una predicción por lote de tiempos aleatorios; la generación ancestral necesita T evaluaciones sucesivas. Se pueden paralelizar las muestras dentro de un lote, pero no todos los pasos de una misma trayectoria de manera trivial. Métodos de muestreo acelerado, como DDIM, cambian el proceso inverso y el calendario efectivo; no son simplemente saltarse índices conservando las fórmulas originales sin cambios.

**Ejemplo 11.** Con $\alpha_t=.9$, $\beta_t=.1$, acumulado .5, $x_t=1$ y ruido predicho .4, la media es $(1-.1\cdot.4/\sqrt{.5})/\sqrt{.9}\approx0.9944$. Si la desviación inversa es .2 y el ruido nuevo -1, la muestra vale aproximadamente .7944. El ruido nuevo es independiente del ruido predicho.

![Inversión exacta de mezcla y aproximación de varianza fija](figuras/04-inversion.png)

En laboratorio D se conoce la distribución generadora. Las responsabilidades de la mezcla al tiempo actual permiten seleccionar una componente y condicionar la gaussiana conjunta de estados sucesivos. Esta es una referencia privilegiada que reproduce las marginales exactas en distribución si parte de la marginal terminal verdadera. La comparación de la aproximación DDPM también comienza con esa misma marginal, aislando el error de transición de la aproximación inicial por una normal estándar.

En la ejecución, las desviaciones estándar de |x|-2 fueron 0.29941 para datos originales, 0.30122 para inversa exacta y 0.27416 para gaussiana fija. Esta última subestima la dispersión incluso usando el score exacto; el efecto corresponde a este calendario y elección de varianza.

## 12. Tiempo continuo y proceso de Ornstein–Uhlenbeck

La difusión VP (variance preserving) admite una interpretación como proceso estocástico en tiempo continuo. Para tasas positivas $b(t)$, la SDE es $dX=-\tfrac12 b(t)X\,dt+\sqrt{b(t)}\,dW$. Una discretización exacta sobre un intervalo tiene coeficiente cuadrático $\alpha=\exp(-\int b(s)ds)$; su innovación tiene varianza $1-\alpha$. Esto conecta la cadena discreta con una relajación lineal gaussiana, no con la ecuación de calor pura, que no posee el término de contracción.

En física, el proceso de Ornstein–Uhlenbeck describe un modelo de relajación de una variable en contacto con un baño idealizado:

$$dX=-\gamma Xdt+\sqrt{2D}\,dW.$$

La solución formal, mediante factor integrante, es $X(t)=e^{-\gamma t}X(0)+\sqrt{2D}\int_0^t e^{-\gamma(t-s)}dW(s)$. La integral estocástica tiene media cero y varianza $2D\int_0^t e^{-2\gamma(t-s)}ds=D(1-e^{-2\gamma t})/\gamma$. La distribución estacionaria es normal centrada de varianza $D/\gamma$ para $\gamma>0$. Si $X$ representa velocidad de una partícula con fricción lineal y equilibrio térmico, la varianza puede relacionarse con equipartición bajo hipótesis adicionales. No toda agenda de difusión representa un baño físico real.

**Ejemplo 12.** Para $\gamma=1.4$, $D=.8$, la varianza estacionaria es .57143. En pasos de .2, el coeficiente exacto es $e^{-.28}\approx .75578$. Euler–Maruyama usa $1-.28=.72$ y varianza de innovación .32. Su varianza estacionaria discreta es $.32/(1-.72^2)\approx .66445$. El integrador numérico puede alterar los estadísticos aun siendo estable.

![Relajación OU exacta y discretizada](figuras/05-ou.png)

La varianza final simulada fue 0.57501 en transición exacta y 0.66860 en Euler–Maruyama, frente a 0.57143 de equilibrio continuo. Esto ilustra el error de discretización, no un error de muestreo neuronal.

## 13. Ecuación de Fokker–Planck y reversión temporal

La densidad de una difusión de Itô con deriva $f(x,t)$ y coeficiente isotrópico dependiente solo del tiempo $g(t)$ satisface la ecuación $\partial_t p=-\nabla\cdot(fp)+(g^2/2)\Delta p$. Para OU, la deriva concentra hacia el centro y la parte difusiva dispersa la distribución. En equilibrio ambas contribuciones se compensan; no desaparecen las fluctuaciones de una trayectoria individual.

Bajo condiciones de regularidad, la SDE inversa, usando la variable creciente $\tau=T-t$, tiene deriva $-f(x,t)+g(t)^2\nabla\log p_t(x)$ y difusión $g(t)$. Se trata de un resultado general de reversión de difusión que enunciamos, no demostramos completamente. En una variable temporal decreciente se suele escribir con deriva $f-g^2s_t$ y diferencial $dt$ negativo. Es imprescindible mantener la convención de tiempo para no invertir el signo del score. El campo aprendido orienta la reconstrucción de densidades. Una ecuación diferencial ordinaria de flujo de probabilidad puede compartir marginales bajo hipótesis apropiadas; sus trayectorias no tienen la misma distribución conjunta que la SDE.

**Ejemplo 13.** Para OU estacionario con $D/\gamma=1$, el score es $-x$. Como $g^2=2D=2\gamma$, la deriva inversa en tiempo creciente es $\gamma x-2\gamma x=-\gamma x$. Esto reproduce la misma dinámica estacionaria en distribución. No implica que se reconstruya exactamente el ruido de una trayectoria concreta.

## 14. Arquitectura del predictor y condicionamiento

La red recibe simultáneamente el estado ruidoso y una representación del tiempo. Para imágenes, convoluciones y U-Net permiten conservar detalles espaciales; para señales, convoluciones 1D o atención pueden aprovechar dependencias temporales. El laboratorio utiliza una MLP con activación SiLU y un embedding de tiempo que concatena $t/T$ con senos y cosenos de cuatro frecuencias. Es un problema bidimensional, de manera que una U-Net sería innecesaria.

Las entradas pueden incluir condiciones adicionales como etiqueta de régimen, temperatura o información de otro sensor. En ese caso se aprende $\epsilon_\theta(x_t,t,c)$ y el objetivo es aproximar la distribución condicional. La orientación libre de clasificador (classifier-free guidance) combina predicciones condicionada e incondicionada, por ejemplo $\epsilon_u+w(\epsilon_c-\epsilon_u)$; $w=1$ usa la predicción condicionada, $w=0$ la incondicionada. Aumentar $w$ puede mejorar adherencia a una condición y reducir diversidad o introducir artefactos. No se implementa en esta práctica ni se supone que preserve exactamente la distribución condicional.

**Ejemplo 14.** En una dimensión, si $\epsilon_u=.3$, $\epsilon_c=.1$ y $w=3$, la predicción guiada vale -.3. Está fuera del intervalo entre ambas predicciones: guidance es extrapolación, no promedio convexo. Una condición de temperatura no garantiza que la distribución generada satisfaga una ley termodinámica.

## 15. Entrenamiento de nuestro modelo DDPM

En laboratorio F se generan diez mil vectores de dos amplitudes modales. Cuatro gaussianas de igual peso, centros $(\pm1.5,\pm1.5)$ y desviación .25 representan regímenes sintéticos. Se ajusta con ocho mil observaciones, se reservan dos mil y se usan cuatro mil muestras nuevas para evaluar generación. El modelo conoce las amplitudes como datos, no recibe etiquetas de régimen. Se usa una red 11→96→96→96→2, con nueve características temporales y dos espaciales. Adam realiza 2800 actualizaciones de lote 256. No se elige el mejor modelo usando prueba; el presupuesto está fijado previamente. El generador verdadero solo se usa como referencia para el predictor óptimo y las métricas.

![Pérdida de ruido y comparación con el predictor óptimo](figuras/06-entrenamiento.png)

![Muestras generadas a distintos pasos inversos](figuras/07-trayectoria.png)

Las instantáneas muestran distribuciones de estados de difusión, no trayectorias físicas de amplitudes. El mismo índice de generación se usa para todas las muestras del lote. La evaluación de ruido utiliza exactamente las mismas realizaciones ruidosas en la red y el predictor de referencia; esto reduce la variabilidad de la comparación. El MSE cambia con el tiempo porque la incertidumbre condicional cambia, por lo que no es razonable exigir el mismo error a todos los niveles.

La red contiene 19 970 parámetros. A tiempos 5, 25, 50, 75 y 100, los MSE reservados de ruido son 0.65982, 0.34726, 0.41144, 0.09600 y 0.01208; los del predictor óptimo son 0.64451, 0.34105, 0.40813, 0.09457 y 0.00996. El MSE bajo a tiempo 100 no demuestra una mejor reconstrucción, porque casi todo el estado es ruido.

**Ejemplo 15.** El predictor nulo de ruido normal estándar tiene MSE esperado uno por coordenada. Si una red logra 0.2 a cierto tiempo, mejora ese predictor, pero no sabemos cuánto margen queda hasta el error irreducible sin conocer el posterior. El predictor de referencia proporciona ese límite en esperanza, no una cota que deba cumplirse para cada conjunto finito de observaciones.

## 16. Evaluación generativa: fidelidad, cobertura y dispersión

Un generador puede acertar los centros de los cuatro regímenes pero asignarles pesos incorrectos. Puede también aproximar los pesos y producir una dispersión excesiva. Por ello medimos frecuencias de asignación al centro más cercano, distancias medianas a los centros y fracción de puntos fuera de un radio .75 fijado para la demostración. La asignación al centro no certifica que un punto pertenezca físicamente a ese modo; la distancia complementa ese indicador. En una mezcla sin etiquetas de referencia, se necesitarían estadísticas experimentales alternativas o un modelo físico independiente.

![Cobertura de modos y distribución de distancias](figuras/08-cobertura.png)

Las frecuencias generadas fueron 0.2435, 0.2635, 0.2510 y 0.2420. La mediana de distancia al centro más próximo fue 0.30058 para datos reservados y 0.26543 para los generados; la fracción fuera del radio .75 aumentó de 1.10% a 2.175%. La distribución aprendida tiene un núcleo más concentrado y también una cola más pesada según estos indicadores. La cobertura nominal no equivale a fidelidad completa.

**Ejemplo 16.** Un generador que emite siempre los cuatro centros exactos con igual probabilidad obtiene cobertura nominal perfecta y distancia a los centros cero. Pero tiene varianza intramodal nula, mientras que la población de referencia tiene varianza .0625 por coordenada dentro de cada modo. Es un generador incorrecto a pesar de sus buenas métricas de proximidad y cobertura.

Otros diagnósticos son distancias de Wasserstein o MMD, momentos, autocorrelaciones, espectros y validación mediante estadísticas físicas. Ninguna métrica individual asegura igualdad entre distribuciones. En espacios altos, una imagen plausible puede ocultar defectos en distribuciones locales o en eventos poco frecuentes. La comparación debe repetirse con diferentes semillas y un tamaño suficiente de muestra generada.

## 17. Aplicación a señales físicas y límites de la inferencia

Si dos amplitudes son coeficientes de modos ortonormales, una señal se reconstruye como $x(s)=a_1b_1(s)+a_2b_2(s)$. Generar amplitudes plausibles permite simular señales de esta familia simplificada; no implica aprender la dinámica temporal de esas amplitudes ni la transferencia de energía entre modos. Para extender el experimento se pueden generar series completas, incluir un operador de medición y evaluar frecuencia, energía, amplitud y tiempos de llegada. Las restricciones físicas deben verificarse en las unidades originales después de deshacer cualquier estandarización.

En un problema inverso de medición $y=Hx+\eta$, una distribución aprendida puede actuar como prior para reconstruir $x$ condicionado a $y$. La generación no condicionada no resuelve ese problema automáticamente: hace falta incorporar likelihood, condicionamiento o proyección de consistencia. Si el operador elimina componentes, la posterior puede admitir múltiples señales; debe conservarse la incertidumbre, no inventar un detalle y presentarlo como observado.

Para datos de plantas o sensores, dividir por unidad experimental y día antes de entrenar evita memorizar huellas instrumentales. Ajustar escalas solo en entrenamiento; separar calibración de prueba; comparar con referencia física y verificar sensibilidad a eventos raros. Datos generados no son nuevas unidades experimentales independientes y no aumentan automáticamente el tamaño muestral de una prueba estadística. Evitar que una señal sintética obtenida de una unidad de prueba aparezca en entrenamiento. Si se busca aumentar datos para clasificación, evaluar la mejora exclusivamente sobre unidades reales reservadas.

## 18. Laboratorios y proyecto integrador

Trabaja en orden A–F. A verifica momentos de la cadena y calendario. B deduce y prueba posterior condicionada. C calcula score de una mezcla con diferencias finitas. D usa un oracle para separar limitaciones del muestreador de errores de red. E compara OU exacto y Euler–Maruyama. F entrena DDPM, estima ruido reservado y genera desde el prior. PyTorch es opcional en F; los demás bloques usan NumPy, SciPy y Matplotlib. El notebook conserva resultados ejecutados en CPU.

Proyecto: diseña un generador de amplitudes o señales con tres o más regímenes y escalas físicas conocidas. Declara distribución inicial, agenda y dimensiones; conserva observaciones independientes para prueba. Compara una inversa aproximada o entrenada con una referencia que conozca el generador, y mide cobertura, dispersión, momentos y una estadística física relevante. Cambia una variable por vez, por ejemplo número de pasos o tamaño de la red, y repite con tres semillas. Sin PyTorch puedes estudiar una mezcla analítica y comparar agendas usando el score exacto. Registra incertidumbres y limitaciones, no solo las gráficas favorables. Consulta [evaluación](evaluacion.md), [ejercicios](ejercicios.ipynb) y [laboratorio](laboratorio.ipynb).

## 19. Formulario y errores frecuentes

| Símbolo | Significado |
|---|---|
| $\beta_t$ | Varianza incremental de ruido |
| $\alpha_t$ | Retención cuadrática por paso |
| $\bar\alpha_t$ | Producto acumulado de retención |
| $\tilde\beta_t$ | Varianza posterior condicionada en señal limpia |
| $\epsilon_\theta$ | Predicción de ruido agregado |
| $s_t$ | Gradiente espacial de log-densidad marginal |
| $\mu_\theta$ | Media inversa parametrizada |

Errores frecuentes: sumar betas en vez de multiplicar alfas; sustituir varianza por desviación; confundir score con gradiente de parámetros; comparar el MSE de ruido con RMSE de señal en distintas unidades; asumir que la normal terminal es exacta; confundir posterior condicionada en dato y reversa marginal; tratar toda la ELBO como MSE uniforme; usar la fórmula de una varianza degenerada en una densidad normal; interpretar los índices generativos como tiempo del fenómeno. El ruido de entrenamiento no se debe reutilizar como innovación de cada paso inverso. El objetivo es muestrear una distribución, no recuperar el mismo ruido con el que se inició el proceso directo.

## 20. Cierre y autoevaluación

Al concluir deberías poder deducir la marginal cerrada sin memorizarla, completar cuadrados para la posterior, explicar la ELBO y sus ponderaciones, implementar una pérdida de ruido y relacionarla con el score. Verifica además si puedes explicar por qué una aproximación gaussiana puede fallar al representar una posterior multimodal, cómo evaluar generación separada de reconstrucción y por qué un modelo generativo no demuestra una ley física.

Resuelve los diez ejercicios sin consultar la solución, luego ejecuta las comprobaciones y realiza la evaluación sobre veinte puntos. La siguiente clase aborda aprendizaje por refuerzo: decisiones secuenciales, procesos de decisión de Markov, ecuaciones de Bellman y Q-learning. No confundiremos una cadena de difusión prescrita con un proceso controlado por acciones y recompensas.
