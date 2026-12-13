# Clase 38 — Generalización, regularización, inicialización y normalización

**Módulo III · Unidad 14 · Deep Learning.** Prerrequisitos: clases 22, 35, 36 y 37. Dedicación sugerida: 12–14 horas. Lecturas: Prince, capítulos 7–9 y §11.4; Zhang et al., §§5.4–5.6, 8.5 y 11.7.3. Las derivaciones adicionales y las simulaciones de esta clase son material didáctico original.

## 0. Ruta de aprendizaje

En la clase anterior aprendimos a calcular gradientes y actualizar pesos. Ahora distinguiremos tres problemas diferentes: transmitir información y gradientes a través de muchas capas, optimizar la pérdida y obtener predicciones válidas en observaciones nuevas. Resolver uno no garantiza resolver los otros. Estudiaremos inicializaciones Xavier y He, penalizaciones L1/L2, decaimiento desacoplado, parada temprana, dropout, normalización por lotes y por capas, recorte de gradientes y diagnóstico experimental. La meta es que puedas explicar por qué cada técnica funciona en un modelo simplificado, identificar cuándo dejan de cumplirse sus hipótesis y comprobarlo con código.

Trabaja en este orden: teoría y ejemplos, laboratorio A–F, ejercicios sin soluciones, comparación con las soluciones y evaluación. PyTorch se introduce en la última práctica; las cinco primeras y la evaluación no lo requieren. Las figuras reproducen las salidas del laboratorio ejecutado en CPU. No se necesita GPU. Un resultado en datos artificiales no demuestra validez para un instrumento real.

## 1. Riesgo, optimización y generalización

Sea $D$ un conjunto de entrenamiento, $f_\theta$ una red y $\ell$ una pérdida. El riesgo empírico y el riesgo poblacional se definen como

$$\hat R_D(\theta)=\frac1n\sum_i\ell(y_i,f_\theta(x_i)),\qquad R(\theta)=E_{(X,Y)\sim P}\ell(Y,f_\theta(X)).$$

Para una red ajustada con $D$, su riesgo es aleatorio antes de observar la muestra. La brecha de generalización es $R(\hat\theta)-\hat R_D(\hat\theta)$. No es necesariamente positiva en cada muestra, aunque optimizar sobre los mismos datos suele introducir optimismo. Una baja pérdida de entrenamiento indica que el procedimiento encontró parámetros que explican los ejemplos observados; no certifica que identifique la ley física subyacente. Un modelo demasiado simple puede presentar error alto en ambos conjuntos, otro con exceso de flexibilidad puede interpolar ruido instrumental.

En redes sobreparametrizadas, el número de pesos no determina por sí solo el rendimiento. La arquitectura, distribución de datos, trayectoria del optimizador, escala de parámetros y simetrías influyen en las funciones que se aprenden. No debe interpretarse una curva clásica de sesgo-varianza como garantía de una única forma en todos los regímenes. El sobreajuste puede incluso cambiar de comportamiento al aumentar la capacidad. La validación debe medir el objetivo concreto, no presuponer una relación monótona con el tamaño del modelo.

**Ejemplo 1.** Un sensor presenta error de entrenamiento de 0.01 V² y error de validación de 0.09 V². Los RMSE son 0.1 V y 0.3 V; la brecha en pérdida es 0.08 V². Esto no prueba por sí mismo sobreajuste: también puede existir deriva instrumental o diferencias de distribución. Verifica cómo fueron obtenidos ambos conjuntos, incluyendo si contienen las mismas unidades experimentales.

## 2. Regularización explícita: L2, L1 y escalas

El objetivo regularizado añade un término a la pérdida de datos:

$$J(\theta)=\hat R_D(\theta)+\lambda_1\sum_j|w_j|+\frac{\lambda_2}{2}\sum_jw_j^2.$$

Normalmente distinguimos pesos de sesgos y parámetros de normalización; no hay una obligación matemática de excluirlos, pero hacerlo evita penalizar innecesariamente el nivel de referencia y escalas aprendidas. Para L2, $\nabla_w J=\nabla_w\hat R_D+\lambda_2 w$. L1 utiliza el subgradiente signo cuando $w_j\ne0$, y el intervalo $[-1,1]$ cuando $w_j=0$. Un paso proximal de L1 tras calcular el gradiente de datos es

$$u=w-\eta\nabla_w\hat R_D,\quad w_j^+=\operatorname{sign}(u_j)\max(|u_j|-\eta\lambda_1,0).$$

La expresión se deriva minimizando por coordenada $\tfrac12(v-u)^2+\eta\lambda_1|v|$: en la rama positiva se obtiene $u-\eta\lambda_1$, en la negativa $u+\eta\lambda_1$; cuando $|u|$ no supera el umbral, cero satisface el subgradiente. No debe confundirse un paso de subgradiente simple con este operador, que genera ceros exactos. L2 reduce magnitudes, no impone ceros en general.

Las unidades importan. Si duplicamos el valor numérico de una característica y dividimos su peso por dos, la predicción lineal no cambia pero su penalización L2 disminuye cuatro veces. Por eso se requiere escalado coherente, o penalizaciones definidas respecto a escalas físicas conocidas. En redes ReLU hay además simetrías de escala internas; una norma de pesos no es directamente una medida invariante de complejidad funcional.

**Ejemplo 2.** Con $u=(-0.5,0.12,1.8)$ y $\eta\lambda_1=0.2$, el paso proximal produce $(-0.3,0,1.6)$. Con L2 y $\eta\lambda_2=0.2$, el paso proximal correspondiente sería $u/1.2$. Los operadores no son equivalentes.

## 3. Interpretación probabilística y decaimiento de pesos

Para mediciones gaussianas independientes $y_i=f_\theta(x_i)+\varepsilon_i$ con varianza conocida $\sigma^2$, la log-verosimilitud negativa (hasta constantes) es $\sum_i(y_i-f_\theta(x_i))^2/(2\sigma^2)$. Un prior gaussiano independiente $w_j\sim N(0,\tau^2)$ añade $\|w\|^2/(2\tau^2)$. Multiplicando el objetivo MAP por $\sigma^2/n$, obtenemos la pérdida media medio-cuadrática con $\lambda_2=\sigma^2/(n\tau^2)$. Esta relación depende de la convención de reducción: una implementación con suma de cuadrados utiliza otro coeficiente numérico. Un prior Laplace conduce de forma análoga a L1. MAP no equivale a inferencia bayesiana completa: devuelve un punto, no toda la distribución posterior.

En SGD sin momentum, añadir L2 al gradiente da $w^+=(1-\eta\lambda_2)w-\eta g$. Aquí coincide con decaimiento multiplicativo. En Adam, el gradiente penalizado también alimenta los momentos y el precondicionador adaptativo; por tanto añadir L2 no equivale a multiplicar cada peso por el mismo factor. AdamW desacopla el decaimiento: si $d_t$ es la dirección adaptativa calculada con el gradiente de datos, $w^+=(1-\eta_t\lambda)w-\eta_t d_t$. No se debe llamar a ese procedimiento MAP exacto.

**Ejemplo 3.** Si $w=2$, $g=0.3$, $\eta=0.1$ y $\lambda=0.2$, SGD con L2 da $w^+=2-0.1(0.3+0.4)=1.93$. Si un precondicionador fijo fuese 0.1, el paso acoplado sería $2-0.1(0.1)(0.7)=1.993$; el desacoplado sería $0.98(2)-0.1(0.1)(0.3)=1.957$. Esta diferencia se amplía si los momentos evolucionan de manera distinta.

## 4. Parada temprana y regularización implícita

El entrenamiento no necesita alcanzar el mínimo de la pérdida de datos. La parada temprana selecciona un punto de la trayectoria mediante una métrica de validación. Para comprenderla, consideremos el modelo lineal con $J=\|Aw-y\|^2/(2n)$, $H=A^TA/n$ y $b=A^Ty/n$. Partiendo de $w_0=0$, $w_{t+1}=(I-\eta H)w_t+\eta b$. En la base de autovectores de $H$, una coordenada de autovalor $s_j>0$ cumple

$$w_{t,j}=\frac{1-(1-\eta s_j)^t}{s_j}b_j.$$

Se obtiene al sumar una serie geométrica. Con $0<\eta s_j\le1$, los modos de mayor autovalor se aprenden antes. Los de pequeño autovalor, asociados a direcciones mal determinadas, tardan más. Ridge utiliza el filtro $1/(s_j+\lambda)$ en vez de ese filtro temporal. Ambos pueden controlar direcciones débiles, pero no son idénticos. En redes no lineales el Hessiano cambia a lo largo de la trayectoria, de modo que esta analogía espectral no es una demostración general.

Implementación: separa validación de entrenamiento; monitoriza la métrica predefinida, guarda una copia real de los parámetros (y buffers de BN), y restaura el mejor checkpoint. La paciencia es el número de evaluaciones sin mejora suficiente que se toleran. Si se usa una tolerancia mínima, define cuándo se reinicia la paciencia y qué checkpoint se conserva. No evalúes la prueba final en cada época. Si comparas múltiples arquitecturas, la misma validación también se puede sobreajustar.

**Ejemplo 4.** Con $s=0.01$, $\eta=0.1$ y $t=100$, el filtro relativo al ajuste de mínimos cuadrados es $1-0.999^{100}\simeq0.0952$. Para $s=1$ es $1-0.9^{100}\simeq0.99997$. Se aprenden primero direcciones fuertes. Para un autovalor cero, $b_j=0$ en el problema exacto y la coordenada inicial cero permanece cero.

![Curvas de regularización y parada](figuras/02-regularizacion.png)

![Reconstrucción de una señal con ruido](figuras/03-reconstruccion.png)

El laboratorio B emplea 24 mediciones de $\sin(3x)$ con ruido y 19 bases de Chebyshev. El ajuste seleccionó $\lambda=0.12328$ y la parada en el paso 16. El RMSE limpio fue 0.42924 para ridge, 0.38953 para parada y 0.44298 al paso 2000. Este experimento lineal aísla el mecanismo; no implica que una MLP comparta exactamente los filtros.

## 5. Propagación del segundo momento

Estudiamos una capa con $z_j=\sum_{i=1}^{d_{in}}W_{ij}a_i$ y sesgo inicialmente cero. Supongamos pesos independientes de las activaciones, centrados, independientes entre sí y de varianza $s^2$. Para una realización fija de las activaciones, la esperanza condicional de $z_j$ es cero. Al elevar al cuadrado, los términos cruzados desaparecen en esperanza por independencia y media cero de los pesos:

$$E[z_j^2]=s^2\sum_i E[a_i^2].$$

Si todos los segundos momentos son $q$, entonces $E[z_j^2]=d_{in}s^2q$. No se ha exigido que las activaciones ReLU tengan media cero. Si la distribución de $z$ es simétrica, $E[\operatorname{ReLU}(z)^2]=E[z^2]/2$ porque la mitad positiva contribuye la mitad de la integral del cuadrado. Por tanto

$$q_l=\frac{d_{in}s^2}{2}q_{l-1}.$$

Esta recurrencia es una aproximación estadística sobre inicializaciones, no una identidad de una red entrenada. El segundo momento no es la varianza centrada: para una normal $Z\sim N(0,v)$, $E[\operatorname{ReLU}(Z)]=\sqrt{v/(2\pi)}$ y $\operatorname{Var}(\operatorname{ReLU}(Z))=v(1/2-1/(2\pi))$. Confundirlos conduce a un factor incorrecto.

**Ejemplo 5.** Si $d_{in}=128$ y $s^2=1/128$, el segundo momento esperado se reduce por un factor 1/2 por capa ReLU. Tras 24 capas sería $2^{-24}\simeq5.96\times10^{-8}$ del inicial bajo la aproximación. Aumentar $s^2$ a $2/128$ compensa ese factor en esperanza.

## 6. Xavier, He y el gradiente hacia atrás

Para una activación aproximadamente lineal, la propagación hacia delante sugiere $d_{in}s^2\approx1$. La propagación del adjunto hacia atrás bajo hipótesis similares sugiere $d_{out}s^2\approx1$. Xavier o Glorot usa el compromiso $s^2=2/(d_{in}+d_{out})$. Para distribución uniforme en $[-a,a]$ la varianza es $a^2/3$, así que $a=\sqrt{6/(d_{in}+d_{out})}$. Xavier no neutraliza el factor de saturación de cualquier activación; en sigmoide la derivada máxima es 1/4 y puede ser mucho menor.

Para ReLU, la condición hacia delante es $s^2=2/d_{in}$ (He o Kaiming, modo fan-in). Para leaky ReLU de pendiente negativa $a$, el segundo momento se multiplica por $(1+a^2)/2$; por tanto $s^2=2/[(1+a^2)d_{in}]$. El modo fan-out prioriza la propagación de gradientes. Si las anchuras cambian, no puede suponerse que una sola elección conserve exactamente ambas direcciones. La derivación del backward también aproxima independencia entre derivadas locales y adjuntos, una hipótesis que no tiene por qué mantenerse después del entrenamiento.

Los pesos iniciales aleatorios rompen la simetría entre neuronas: si todas tienen exactamente los mismos parámetros y reciben idénticos gradientes, permanecen iguales bajo actualizaciones deterministas. Los sesgos sí pueden comenzar en cero porque los pesos ya diferencian las unidades. Inicializaciones ortogonales conservan la norma en transformaciones lineales cuadradas, pero activaciones y cuellos de botella alteran esa propiedad.

**Ejemplo 6.** En una capa 64→256, Xavier tiene varianza $2/320=0.00625$ y desviación 0.07906. He fan-in tiene varianza $2/64=0.03125$ y desviación 0.17678. He fan-out sería $2/256=0.0078125$. No confundas varianza con el argumento `std` de una distribución normal.

![Propagación de segundos momentos](figuras/01-inicializacion.png)

En A se utilizan 24 capas de ancho 96 y la misma realización de pesos reescalada. El segundo momento final con He fue 0.10213, frente a $6.09\times10^{-9}$ con Xavier y $1.71\times10^6$ con escala excesiva. He conserva el orden de magnitud mucho mejor en esta realización, pero no garantiza que sea exactamente uno. Una realización finita puede desviarse de la predicción media.

## 7. Dropout invertido: esperanza y varianza

Sea $m_j\sim\operatorname{Bernoulli}(q)$ una máscara independiente de probabilidad de conservación $q=1-p$. Durante entrenamiento, dropout invertido utiliza $\tilde h_j=m_jh_j/q$, con $q>0$. En evaluación devuelve $h_j$ sin aplicar máscara. Condicionado a una activación fija,

$$E[\tilde h_j\mid h_j]=h_j,\qquad\operatorname{Var}(\tilde h_j\mid h_j)=\frac{1-q}{q}h_j^2.$$

La primera identidad sigue de $E[m_j]=q$; la segunda de $E[m_j^2]=q$ y la resta del cuadrado de la media. La convención original de dropout puede no dividir durante entrenamiento y compensar en evaluación; no se deben combinar ambas. PyTorch usa la convención invertida. Aunque conserva la esperanza local, una red no lineal posterior no satisface en general $E[f(\tilde h)]=f(h)$. No se puede afirmar que apagar dropout en inferencia promedie exactamente todas las redes posibles.

**Ejemplo 7.** Para $h=3$ y $p=0.25$, la salida vale 4 con probabilidad 0.75 y 0 con probabilidad 0.25. Su media es 3 y su varianza es $9(0.25/0.75)=3$. A mayor descarte, mayor ruido de entrenamiento. Una tasa cercana a uno puede hacer inviable el aprendizaje.

## 8. Dropout como penalización dependiente de los datos

Consideremos una salida lineal $z=w^T\tilde h$ con máscaras independientes y pérdida cuadrática. La esperanza de la pérdida se descompone usando la identidad de sesgo y varianza para una variable aleatoria:

$$E[(z-y)^2\mid h]=(w^Th-y)^2+\frac{p}{1-p}\sum_jw_j^2h_j^2.$$

La demostración expande el cuadrado alrededor de $E[z]$; el término cruzado tiene esperanza cero. Por independencia, la varianza de la suma es la suma de varianzas. Promediando sobre los datos, la penalización es diagonal con coeficiente proporcional al segundo momento de cada característica. Es un caso exacto para salida lineal y pérdida cuadrática, no una equivalencia universal entre dropout y ridge en redes profundas. Correlacionar máscaras cambia la varianza al introducir covarianzas.

**Ejemplo 8.** Si $h=(0.5,-1,2)$, $w=(2,-0.4,0.7)$ y $p=0.8$, $\sum_jw_j^2h_j^2=1+0.16+1.96=3.12$. La varianza de salida es $4(3.12)=12.48$. Con $p=0.2$ es 0.78. El laboratorio C obtiene 12.51894 y 0.77562 mediante 80 000 máscaras por configuración.

![Varianza y pérdida esperada con dropout](figuras/04-dropout.png)

## 9. Batch Normalization: dimensiones y estadísticos

Para una matriz de activaciones $Z$ de $B$ observaciones y $d$ características, BN normaliza cada columna durante entrenamiento:

$$\mu_j=B^{-1}\sum_iZ_{ij},\quad v_j=B^{-1}\sum_i(Z_{ij}-\mu_j)^2,$$

$$\hat Z_{ij}=\frac{Z_{ij}-\mu_j}{\sqrt{v_j+\epsilon}},\qquad Y_{ij}=\gamma_j\hat Z_{ij}+\beta_j.$$

$\gamma,\beta$ son parámetros entrenables (a menudo iniciados en uno y cero), mientras $\epsilon>0$ protege de divisiones por cero. La media de la columna normalizada es cero y su segundo momento es $v_j/(v_j+\epsilon)$, no exactamente uno. La transformación afín final permite recuperar escalas y desplazamientos aprendidos. En CNN normalmente se normaliza cada canal usando dimensiones de lote y espaciales; estudiaremos su forma tensorial más adelante.

En evaluación ordinaria se utilizan estadísticas acumuladas del entrenamiento, no los otros ejemplos de prueba. Una media móvil puede actualizarse como $\mu_{run}^+=(1-m)\mu_{run}+m\mu_{batch}$. En PyTorch el argumento `momentum` de BatchNorm se refiere a esta mezcla; no es el momentum del optimizador. PyTorch usa varianza con denominador B en el forward de entrenamiento y una estimación corregida para el buffer móvil de varianza. Las estadísticas son buffers persistentes y deben incluirse al guardar el modelo. BN durante entrenamiento hace que una predicción dependa de los demás ejemplos del lote; esto puede introducir problemas con lotes muy pequeños o unidades altamente correlacionadas.

**Ejemplo 9.** Para una característica con valores 1, 2, 3, la media es 2 y varianza poblacional 2/3. Ignorando epsilon, las salidas son $(-1.224745,0,1.224745)$. Con $\gamma=2,\beta=5$ resultan aproximadamente $(2.55051,5,7.44949)$.

## 10. Deducción del backward de BN

Para una sola columna escribamos $c=z-\mu\mathbf1$, $s=\sqrt{B^{-1}c^Tc+\epsilon}$, $\hat z=c/s$. El proyector de centrado es $P=I-\mathbf1\mathbf1^T/B$, así que $dc=Pdz$. Como $c^T\mathbf1=0$, $ds=c^Tdz/(Bs)$. Diferenciando el cociente,

$$d\hat z=\frac{Pdz}{s}-\frac{c}{s^2}\frac{c^Tdz}{Bs}=\frac1s\left(P-\frac{\hat z\hat z^T}{B}\right)dz.$$

Si $u=\partial J/\partial\hat z$ es el adjunto de entrada a la normalización (incluido el factor gamma de la transformación posterior), el Jacobiano es simétrico y su producto con el adjunto es

$$\frac{\partial J}{\partial z}=\frac{u-\overline u\mathbf1-\hat z\,\overline{u\hat z}}{s}.$$

Para $g_i=\partial J/\partial Y_i$, $u_i=\gamma g_i$, $\partial J/\partial\gamma=\sum_i g_i\hat z_i$ y $\partial J/\partial\beta=\sum_i g_i$. Se observa que $\sum_i\partial J/\partial z_i=0$ por invariancia a traslaciones uniformes. Si epsilon no es cero, la dirección de escala no desaparece exactamente. El backward de evaluación trata las estadísticas acumuladas como constantes; no utiliza esta fórmula acoplada entre ejemplos.

**Ejemplo 10.** Para $u=(1,1,1)$, la media de $u$ es uno y la media de $u\hat z$ es cero. El gradiente respecto a $z$ es cero: sumar todas las salidas centradas produce una constante. En el laboratorio D verificamos las 36 entradas de una matriz mediante diferencias finitas; el error relativo fue $3.58\times10^{-11}$.

## 11. Layer Normalization y comparación de ejes

LN utiliza la misma transformación básica pero calcula media y varianza a lo largo de las características de cada observación. Para $Z$ de forma $B\times d$ se reduce el eje de características: $\mu_i=d^{-1}\sum_jZ_{ij}$, $v_i=d^{-1}\sum_j(Z_{ij}-\mu_i)^2$. Los parámetros afines suelen ser por característica. No necesita estadísticas de otros ejemplos y normalmente funciona igual en entrenamiento y evaluación. En una secuencia, LN suele operar sobre la dimensión de representación de cada token, no sobre todo el eje temporal. El backward se deduce con la misma fórmula sustituyendo B por d y cambiando el eje de reducción.

BN y LN no decorrelacionan todas las características: solo normalizan momentos en sus respectivos ejes. Tampoco garantizan estabilidad para cualquier tasa de aprendizaje. LN puede eliminar información de nivel y escala absoluta de un vector, lo que resulta importante si la amplitud de una señal es una magnitud física relevante. Preservarla en una rama separada o usar normalizaciones coherentes con el sensor puede ser necesario.

**Ejemplo 11.** Para una observación $(2,3)$, LN con epsilon despreciable da $(-1,1)$, con independencia de las otras filas. En el laboratorio D, BN aplicada a esa misma fila en dos lotes produce $(0.4472,0.9622)$ y $(-1.7042,-1.6971)$. No es un fallo: son estadísticas de lotes distintos. En evaluación, BN con buffers congelados no cambia por añadir otros ejemplos.

![Normalización sobre diferentes ejes](figuras/05-normalizacion.png)

![Dependencia de los compañeros de lote](figuras/06-companeros.png)

## 12. Recorte de gradientes y estabilidad numérica

Considera el vector de gradientes concatenados $g$. Clipping global por norma con umbral $c>0$ usa $g'=g\min(1,c/\|g\|_2)$ para $g\ne0$, y deja cero inalterado. Es la proyección euclídea sobre la bola de radio c: si la norma original supera c, el punto más próximo sobre la bola está en la misma dirección (por Cauchy–Schwarz). En cambio, recortar componente por componente puede cambiar esa dirección. Si SGD puro usa $g'$, su paso tiene norma como máximo $\eta c$; con Adam, momentum o weight decay, esa cota no aplica directamente al paso de parámetros.

Se recomienda recortar después de backpropagation y antes de actualizar. Si hay acumulación de gradientes, define primero la reducción efectiva del lote. Con precisión mixta, el escalado de pérdida debe deshacerse antes de recortar. Un gradiente NaN o infinito no se repara simplemente con clipping: hay que identificar la operación no finita, la pérdida, las escalas y los datos. Registra la norma antes del recorte; una fracción alta de pasos recortados puede señalar una configuración problemática.

**Ejemplo 12.** $g=(3,4,12)$ tiene norma 13. Con $c=2$, el factor es 2/13 y el gradiente final tiene norma 2. Con SGD y $\eta=0.01$, el paso máximo tiene norma 0.02. El laboratorio E verifica esta igualdad.

## 13. Diagnóstico mediante curvas y distribuciones

Comienza con una red pequeña y una muestra reducida para comprobar que puede reducir la pérdida. Si no puede memorizar unos pocos ejemplos (cuando se deshabilita regularización), investiga errores de formas, etiquetas, gradientes, saturación y tasas. Luego registra curvas de entrenamiento y validación con la misma reducción y modo de evaluación. Con dropout activo, el valor instantáneo de pérdida de entrenamiento no es directamente comparable con la pérdida de evaluación; computar ambas en modo eval para diagnóstico separa esa diferencia. No se debe incluir penalización explícita solo en una curva si se desea comparar errores predictivos.

La norma de gradientes por capa, proporción de activaciones cero, RMS de preactivaciones, norma de pesos y frecuencia de clipping ayudan a localizar patologías. Una red ReLU puede tener unidades permanentemente inactivas con preactivaciones negativas; modificar inicialización o tasa puede ayudar. Un gradiente pequeño puede ser normal cerca de un óptimo, o indicar saturación; no basta observar un único número. El error de validación alto puede deberse a datos incompatibles, ruido irreducible o un error de implementación, no siempre a sobreajuste.

**Ejemplo 13.** Si las pérdidas evaluadas después de cada época son entrenamiento 0.4, 0.2, 0.1, 0.05 y validación 0.5, 0.35, 0.38, 0.45, se selecciona época 2 bajo el criterio mínimo de validación. No se selecciona la última por tener menor pérdida de entrenamiento. Si posteriormente se modifica la arquitectura guiándose por los mismos datos, esa selección también forma parte del ajuste.

## 14. Introducción práctica a PyTorch

PyTorch organiza parámetros mediante módulos `nn.Module`. `nn.Linear(d_in,d_out)` almacena pesos de forma salida por entrada, a diferencia de la convención matricial NumPy de la clase 37; internamente calcula $XW^T+b$. Los tensores `float32` son habituales para entrenamiento; `float64` puede ser útil al verificar derivadas. El dispositivo CPU es suficiente para esta clase. `loss.backward()` acumula gradientes en `.grad`; `optimizer.zero_grad(set_to_none=True)` evita acumular accidentalmente entre minibatches. La función de pérdida debe recibir las formas esperadas: una salida (B,1) y etiquetas (B,) podrían causar broadcasting incorrecto en MSE.

```python
import torch
from torch import nn
model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(),
                      nn.LayerNorm(32), nn.Dropout(0.2),
                      nn.Linear(32, 1))
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
x = torch.randn(16, 2)
y = torch.randn(16, 1)
model.train()
optimizer.zero_grad(set_to_none=True)
loss = nn.functional.mse_loss(model(x), y)
loss.backward()
nn.utils.clip_grad_norm_(model.parameters(), 5.0)
optimizer.step()
model.eval()
with torch.no_grad():
    prediction = model(x)
```

`train()` y `eval()` cambian el comportamiento de módulos como dropout y BN; no desactivan por sí mismos el cálculo de gradientes. `torch.no_grad()` controla el registro de operaciones; no cambia el modo de los módulos. Para inferencia normal se usan ambos. El optimizador actualiza solo los parámetros que recibió al crearse; si reemplazas capas después debes revisar el optimizador. Guarda una copia profunda de `state_dict()` al mejorar la validación, no una referencia que pueda mutar durante el entrenamiento. Para retomar un entrenamiento exactamente, almacena también el estado del optimizador y generadores aleatorios cuando corresponda.

**Ejemplo 14.** Una red 2→32→1 tiene $32(2+1)+(32+1)=129$ parámetros densos. Si añades LayerNorm con parámetros afines para 32 características, agregas 64 y obtienes 193. Dropout no agrega pesos. En un modelo con BN debes guardar también sus buffers, aunque no sean parámetros optimizados.

## 15. Diseño de experimentos de regularización

Una comparación útil fija los conjuntos de entrenamiento, validación y prueba, el presupuesto de ajuste, la métrica y las semillas antes de evaluar. Una ablación cambia un solo factor mientras mantiene los demás; un experimento factorial puede estudiar interacciones entre inicialización, normalización y regularización. Igualar solo el número de épocas no siempre iguala el costo, porque el tamaño de minibatch cambia los pasos y las técnicas pueden cambiar la velocidad. Una comparación justa debe explicar si iguala pasos, tiempo o costo de cómputo.

En el laboratorio F se entrenan tres MLP de dos capas ocultas, 64 unidades cada una, con una superficie sintética $f(x_1,x_2)=\sin(4x_1)+0.6\cos(3x_2)$. Se utilizan 65 mediciones para entrenamiento, 80 para validación y 275 reservadas. El MLP base obtuvo RMSE limpio 0.26362; con AdamW y decaimiento de pesos 0.24498; con dropout y LN 0.27142. Se seleccionó un checkpoint por validación en cada configuración y se midió la prueba al final. El objetivo no es decidir que una técnica siempre funciona mejor, sino demostrar una metodología. Dropout y LN se modifican juntos en la tercera configuración, por lo que no se puede atribuir su resultado a una sola técnica. Además, una semilla no estima variabilidad estadística.

![Curvas de entrenamiento y validación con PyTorch](figuras/08-pytorch.png)

**Ejemplo 15.** Si un modelo con dropout gana por 0.01 de RMSE en una sola ejecución, pero la dispersión entre semillas es 0.05, esa diferencia puede ser irrelevante. Mantén particiones idénticas para comparaciones pareadas, repite semillas y comunica incertidumbre; no elijas la semilla que produce la mejor prueba.

## 16. Aplicación a física experimental: dependencia y escalas

Una medición puede representarse como $x_{ij}=s(y_i,t_{ij})+b_i+\varepsilon_{ij}$, donde i identifica una unidad experimental, j una ventana, s representa señal del fenómeno, $b_i$ una huella instrumental o individual y $\varepsilon$ ruido. Si se dividen ventanas aleatoriamente, el modelo puede aprender $b_i$ y memorizar etiquetas de unidades ya vistas. Regularizar pesos, aplicar dropout o utilizar normalización no convierte esas ventanas en observaciones independientes. La unidad de partición debe corresponder al objetivo de generalización: nueva planta, sensor, sesión o lote de fabricación.

En el laboratorio E el control logístico regularizado obtiene 1.0 de exactitud balanceada con identidad individual incluida al separar ventanas, y 0.63542 al separar unidades. Sin identidad, se obtiene 0.69 y 0.58958. La diferencia no cuantifica exclusivamente fuga porque también cambia el conjunto de evaluación. Ilustra la vulnerabilidad de un protocolo de ventanas, incluso con penalización. En experimentos acústicos, mantener ganancias y calibración documentadas, evitar normalizar por toda la campaña, y revisar dependencia temporal antes de interpretar la exactitud.

![Validación por ventanas y unidades independientes](figuras/07-grupos.png)

**Ejemplo 16.** Con 20 plantas por tratamiento y 50 ventanas por planta, hay 2000 filas pero solo 40 unidades si la planta es la unidad experimental. Un split por planta permite evaluar generalización a plantas nuevas; una estimación de incertidumbre debe preservar esa estructura, por ejemplo mediante bootstrap de plantas completas. Si el objetivo es predecir futuras ventanas de una planta ya monitorizada, otro diseño temporal puede ser apropiado, pero debe declararse.

## 17. Protocolo reproducible de entrenamiento

Registra arquitectura, inicialización, semilla, versiones, dispositivo, tamaño del lote y orden de datos. Fija de antemano la unidad de evaluación. Ajusta escaladores solo en entrenamiento. Predefine métrica de validación y paciencia, incluyendo criterio de desempate. Aplica decay de forma consistente (documenta grupos de parámetros); monitoriza las normas y pérdidas no finitas. Restaura checkpoint y usa modo eval al predecir; evalúa una prueba reservada solo después de la selección. Para comparaciones sólidas, reporta media y dispersión entre semillas y particiones, y no uses una mejora de entrenamiento como evidencia de generalización.

Las herramientas no son sustitutas: inicialización actúa antes de aprender, normalización modifica la transformación interna, regularización explícita cambia el objetivo, dropout introduce ruido durante entrenamiento, parada limita la trayectoria, y clipping altera el paso de optimización. Un modelo físico de referencia sigue siendo indispensable: si una ley conocida explica el sistema dentro de su dominio, una red flexible debe justificar qué información adicional captura.

## 18. Laboratorios y proyecto integrador

| Práctica | Objetivo | Evidencia |
|---|---|---|
| A | Comparar escalas Xavier/He | Segundo momento por capa |
| B | Seleccionar L2 y parada por validación | Curvas y reconstrucción |
| C | Derivar dropout | Monte Carlo y pérdida esperada |
| D | Implementar BN y LN | Diferencias finitas y ejes |
| E | Recortar gradientes y evaluar por unidades | Norma y exactitud balanceada |
| F | Entrenar MLP con PyTorch | Checkpoints y curvas de pérdida |

Proyecto: simula una señal física periódica con ruido y desviaciones por unidad. Construye una red de referencia y compara al menos tres configuraciones de regularización. Usa una separación por unidades antes de generar ventanas de prueba; congela hiperparámetros con validación. Reporta error en unidades físicas, curva de aprendizaje, estadísticas de gradientes y coste. Incluye una ablación de inicialización manteniendo la arquitectura. Si no instalaste PyTorch, realiza la comparación con NumPy reutilizando la red de clase 37, implementando L2 y parada temprana; declara las técnicas que no se prueban. Entrega código reproducible, tabla de resultados, explicación de incertidumbre y límites. No se requiere un resultado favorable a ninguna técnica.

## 19. Formulario y errores frecuentes

| Concepto | Fórmula o regla |
|---|---|
| L2 | $\nabla J=g+\lambda w$ |
| L1 proximal | Umbral suave $\eta\lambda$ |
| Xavier | $\operatorname{Var}(W)=2/(d_{in}+d_{out})$ |
| He ReLU | $\operatorname{Var}(W)=2/d_{in}$ |
| Dropout | $E[\tilde h]=h$, varianza $ph^2/(1-p)$ |
| BN | Normalizar por característica en lote |
| LN | Normalizar por características de cada observación |
| Clipping | Proyección del gradiente sobre bola de norma c |
| Early stopping | Restaurar el mejor checkpoint de validación |

Errores frecuentes: pasar varianza como desviación estándar; asumir que ReLU está centrada; usar dropout durante inferencia sin intención; usar BN de entrenamiento sobre prueba; confundir `eval` y `no_grad`; interpretar AdamW como L2 idéntico; recortar gradientes antes del backward; escoger hiperparámetros usando prueba; normalizar señales sin revisar si se pierde información física; comparar curvas con reducciones distintas. Para corregirlos, utiliza gradcheck, comprobaciones de formas y momentos, registros reproducibles y un diseño experimental definido antes de los ajustes.

## 20. Cierre y autoevaluación

Responde sin consultar: ¿por qué He conserva segundo momento y no necesariamente varianza? ¿por qué el gradiente de BN suma cero? ¿qué se pierde al aplicar LN a una señal de amplitud absoluta relevante? ¿cuándo coincide L2 con decaimiento multiplicativo? ¿qué hace que parada temprana actúe como filtro espectral en mínimos cuadrados? ¿por qué dropout local insesgado no implica una predicción global insesgada? ¿qué diferencia hay entre un checkpoint de validación y un modelo elegido por prueba? Revisa las respuestas en los apartados anteriores y desarrolla los ejercicios antes de la evaluación. En la próxima clase iniciaremos convolución, filtros espaciales y redes CNN.
