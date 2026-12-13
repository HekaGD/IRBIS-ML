# Clase 12 · Optimización avanzada y restricciones

**IRBIS ML — Módulo I, Unidad 4.** Edición universitaria. Tiempo orientativo: 12–14 horas, distribuidas en teoría y demostraciones (5 h), cálculo a mano (2 h), laboratorio (4 h), ejercicios y evaluación (2–3 h). Prerrequisitos: clases 05–11. Trabajaremos en espacios reales finito-dimensionales con gradientes columna; los vectores se representan en NumPy mediante arreglos de una dimensión.

## 0. Ruta de estudio

Al finalizar podrás formular restricciones físicas, calcular multiplicadores, verificar condiciones KKT, construir cotas duales, proyectar iteraciones sobre conjuntos convexos y comparar métodos adaptativos con cuasi-Newton. Podrás explicar por qué una tasa de aprendizaje pequeña no garantiza una estimación físicamente correcta, por qué un multiplicador no es necesariamente positivo y por qué un mínimo de una función penalizada no equivale automáticamente al problema restringido. Primero estudia los apartados 1–11; reproduce los ejemplos sin Python. Luego estudia 12–19 y ejecuta los laboratorios. Finalmente resuelve `ejercicios.ipynb` antes de mirar `soluciones.ipynb`.

Lectura central: Deisenroth, Faisal y Ong, §§7.2–7.3 (pp. 233–246 del ejemplar del proyecto); Zhang et al., §§12.7–12.11 (pp. 519–545); Prince, §§6.3.1 y 6.4 (pp. 87–90). KKT, condiciones de regularidad, proyección, proximal, BFGS y aplicaciones físicas son desarrollos complementarios propios; no se atribuyen íntegramente a esas secciones. Consulta [referencias](referencias.md) para el itinerario exacto.

## 1. De la optimización libre a las leyes físicas

En la clase anterior minimizamos una función $f:\mathbb R^n\to\mathbb R$ actualizando $x$ en la dirección opuesta al gradiente. Pero un conjunto de parámetros puede ser matemáticamente imaginable y físicamente imposible: masas negativas, fracciones de composición que no suman uno, concentraciones por debajo de cero, corrientes que incumplen Kirchhoff. Definimos

$$
\min_{x\in C} f(x),\qquad C=\{x:h_j(x)=0,\ g_i(x)\leq0\}.
$$

Usamos siempre la convención $g_i\leq0$ y minimización. $h_j$ representa igualdad y $g_i$ desigualdad. La región $C$ es factible; un punto fuera de ella no es candidato al óptimo, aunque su pérdida sea pequeña. Un mínimo local relativo a $C$ solo se compara con puntos factibles suficientemente próximos. Un mínimo global se compara con todo $C$. Por ejemplo, para estimar cantidades en un experimento espectroscópico, las fracciones $x_i$ pueden exigir $x_i\ge0$ y $\sum_i x_i=1$, mientras la pérdida mide discrepancia de las intensidades predichas. Las fracciones son adimensionales; los multiplicadores tendrán unidades determinadas por las de la pérdida y las restricciones. No se deben sumar términos de unidades incompatibles sin coeficientes adecuados.

**Ejemplo 1.** Minimizar $f(x)=(x-3)^2$ con $0\le x\le2$. El mínimo libre es $3$, que no pertenece al intervalo. Como $f'(x)=2(x-3)<0$ dentro del intervalo, la función decrece hasta $x^*=2$, con $f=1$. La derivada en el mínimo restringido es $-2$, no cero. Es incorrecto exigir gradiente nulo en la frontera. La dirección hacia la derecha sería descendente, pero viola la restricción.

## 2. Geometría de restricciones de igualdad

Sea $h:\mathbb R^n\to\mathbb R^m$ de clase $C^1$. Supongamos que $h(x^*)=0$ y que su Jacobiano $J_h(x^*)$ tiene rango fila $m$. El teorema de la función implícita garantiza localmente una variedad regular de dimensión $n-m$. Si $x(t)$ es una curva factible diferenciable con $x(0)=x^*$, entonces $h(x(t))=0$. Al derivar resulta $J_h(x^*)x'(0)=0$. Recíprocamente, la parametrización local de la variedad permite realizar cada vector del núcleo como velocidad tangente de una curva. Por ello el espacio tangente es $T=\ker J_h$.

En un mínimo local la derivada de $f(x(t))$ respecto de $t$ es cero, pues hay variaciones factibles en ambos sentidos. De aquí $\nabla f(x^*)^Tv=0$ para todo $v\in T$. Usando la relación entre núcleo y espacio fila de la clase 06, $T^\perp=\operatorname{im}J_h^T$. Así existe $\nu\in\mathbb R^m$ tal que

$$\nabla f(x^*)+J_h(x^*)^T\nu=0.$$

Este es el fundamento geométrico de los multiplicadores. El signo más es una convención. No se exige $\nu\ge0$: la restricción de igualdad impide desplazamientos en los dos sentidos normales. Si las filas son independientes, el multiplicador es único para ese punto. Esto no prueba que cada punto estacionario sea mínimo. Una superficie curva puede tener máximos y sillas restringidos.

**Ejemplo 2.** Minimizar $x^2+4y^2$ sobre $x+y=1$. El Lagrangiano $\mathcal L=x^2+4y^2+\nu(x+y-1)$ da $2x+\nu=0$, $8y+\nu=0$, luego $x=4y$. Sustituyendo $5y=1$, $y=1/5$, $x=4/5$, $\nu=-8/5$. El valor es $4/5$. Para comprobarlo por eliminación, $y=1-x$ implica $f=5(x-4/5)^2+4/5$. El cuadrado es no negativo, por lo cual el mínimo es global y único. El multiplicador negativo no supone un error de signo.

## 3. Lagrangiano y sistemas de punto silla

Para un objetivo cuadrático y restricciones lineales,

$$f(x)=\tfrac12 x^THx-c^Tx,\quad H=H^T\succ0,\quad Ax=b,$$

la estacionariedad y factibilidad producen el sistema de bloques

$$
\begin{pmatrix}H&A^T\\A&0\end{pmatrix}\begin{pmatrix}x\\\nu\end{pmatrix}=\begin{pmatrix}c\\b\end{pmatrix}.
$$

Si $A$ tiene rango fila completo, el sistema es invertible. **Demostración.** En el sistema homogéneo, $Hx+A^T\nu=0$, $Ax=0$. Multiplicar por $x^T$ da $x^THx=0$, luego $x=0$ por positividad. Entonces $A^T\nu=0$ implica $\nu=0$. El núcleo trivial garantiza invertibilidad. Despejando se obtiene $x=H^{-1}(c-A^T\nu)$ y

$$ (AH^{-1}A^T)\nu=AH^{-1}c-b.$$

El complemento de Schur $AH^{-1}A^T$ es definido positivo: para $z\ne0$, $A^Tz\ne0$ y $z^TAH^{-1}A^Tz>0$. En implementación se resuelven sistemas, no se forman inversas explícitas. La matriz de bloques es simétrica pero, si existen restricciones no triviales, indefinida: no debe utilizarse Cholesky ordinario sobre ella. Puede usarse un método de factorización apropiado o el complemento de Schur con atención al condicionamiento. Si las igualdades son redundantes, puede haber solución primal única con multiplicadores no únicos.

**Ejemplo 3 (reparto de energía).** Dos depósitos con cantidades $q_1,q_2$ que suman $Q=3$ y energía $U=\tfrac12(2q_1^2+q_2^2)$. Tomamos $H=\operatorname{diag}(2,1)$, $c=0$, $A=(1,1)$. Se tiene $AH^{-1}A^T=1/2+1=3/2$, por tanto $\nu=-3/(3/2)=-2$. Así $q=-H^{-1}A^T\nu=(1,2)^T$ y $U=3$. Las derivadas parciales de energía son iguales: $2q_1=q_2=2$. La igualdad corresponde al equilibrio bajo una transferencia infinitesimal de cantidad entre depósitos, no a una energía individual mínima. Si se exigiera además $q_i\ge0$, ya se satisface.

## 4. Desigualdades y condiciones KKT

Para $f,g_i,h_j$ diferenciables, definimos

$$\mathcal L(x,\lambda,\nu)=f(x)+\sum_i\lambda_i g_i(x)+\sum_j\nu_jh_j(x).$$

Las condiciones de Karush–Kuhn–Tucker (KKT), con nuestra convención, son:

- Factibilidad primal: $g_i(x^*)\le0$, $h_j(x^*)=0$.
- Factibilidad dual: $\lambda_i\ge0$.
- Estacionariedad: $\nabla f+\sum_i\lambda_i\nabla g_i+\sum_j\nu_j\nabla h_j=0$.
- Holgura complementaria: $\lambda_i g_i(x^*)=0$ para cada $i$.

Una restricción activa cumple $g_i(x^*)=0$; una inactiva tiene $g_i(x^*)<0$. Esta última exige $\lambda_i=0$, pero una activa puede tener multiplicador cero. En un mínimo local regular, la ausencia de direcciones factibles de descenso lleva a KKT. Precisamente, bajo LICQ (gradientes de igualdades y desigualdades activas linealmente independientes), el cono tangente coincide con el cono linealizado $\{d:J_hd=0,\nabla g_i^Td\le0\ (i\text{ activo})\}$. La condición $\nabla f^Td\ge0$ en ese cono implica por la alternativa de Farkas que $-\nabla f$ pertenece al cono generado por los gradientes activos más el espacio fila de $J_h$. Sus coeficientes son no negativos para las desigualdades y libres para las igualdades; fijando a cero los inactivos se obtiene KKT. Esta justificación emplea el teorema del cono tangente bajo LICQ y el lema de Farkas (resultados estándar enunciados, no demostrados aquí).

**Ejemplo 4.** Para el ejemplo 1, escribir $g_1=-x$, $g_2=x-2$. En $x^*=2$, $g_1=-2$ implica $\lambda_1=0$. Estacionariedad $2(2-3)-\lambda_1+\lambda_2=0$ da $\lambda_2=2$. Ambos multiplicadores son admisibles, la segunda restricción es activa y se verifica la complementariedad. La condición de frontera se ha explicado algebraicamente.

**Contraejemplo de regularidad.** Minimizar $f(x)=x$ sujeto a $x^2\le0$. Solo es factible $x=0$; por tanto es un mínimo global. Pero $1+\lambda(2x)=1$ en cero, así que no existe multiplicador KKT. La restricción activa tiene gradiente nulo: LICQ falla. No confundas una condición necesaria bajo hipótesis con un axioma universal. Tampoco KKT implica por sí sola optimalidad en un problema no convexo: $f=-x^2$ sin restricciones tiene estacionariedad en cero, un máximo.

## 5. Convexidad, suficiencia y segundo orden

Consideremos $f,g_i$ convexas diferenciables y $h_j$ afines. Si un par primal-dual cumple KKT, el punto primal es un mínimo global. **Demostración.** Para $x$ factible, por convexidad de $\mathcal L(\cdot,\lambda^*,\nu^*)$ y estacionariedad,

$$\mathcal L(x,\lambda^*,\nu^*)\ge\mathcal L(x^*,\lambda^*,\nu^*).$$

Como $\lambda^*\ge0$ y $g(x)\le0$, se tiene $f(x)\ge\mathcal L(x,\lambda^*,\nu^*)$. Por complementariedad y factibilidad del candidato, $\mathcal L(x^*,\lambda^*,\nu^*)=f(x^*)$. Encadenando desigualdades obtenemos $f(x)\ge f(x^*)$. Si $f$ es estrictamente convexa en el conjunto factible, el mínimo es único: dos soluciones distintas darían un punto medio factible con valor estrictamente inferior. Convexidad fuerte añade estabilidad respecto a ciertas perturbaciones del objetivo, pero no elimina la necesidad de estudiar si el conjunto es no vacío.

Para igualdades regulares de clase $C^2$, derivar dos veces $h(x(t))=0$ produce $J_hx''+\{v^TH_{h_j}v\}_j=0$. A la vez $\frac{d^2}{dt^2} f(x(t))=v^TH_fv+\nabla f^Tx''$. Sustituyendo $\nabla f=-J_h^T\nu$ se obtiene $v^T\nabla^2_{xx}\mathcal L v$. Es necesario que sea no negativo sobre el espacio tangente en un mínimo regular. Si es estrictamente positivo para todo tangente no nulo, la parametrización local y Taylor garantizan mínimo local estricto. Para desigualdades, el segundo orden utiliza el cono crítico y condiciones adicionales; no aplicaremos sin más el test de Hessiano completo.

**Ejemplo 5.** Minimizar $f(x,y)=x$ sobre $x^2+y^2=1$. Estacionariedad: $1+2\nu x=0$, $2\nu y=0$, de modo que $y=0$, $x=\pm1$. En $(-1,0)$, $\nu=1/2$ y el Hessiano de $\mathcal L$ es $I$; sobre el tangente vertical la curvatura es positiva. En $(1,0)$, $\nu=-1/2$ y es $-I$. El objetivo lineal tiene Hessiano cero en todo el plano, pero la curvatura restringida es distinta. La curvatura de la restricción es indispensable.

## 6. Dualidad y certificados de optimalidad

Definimos la función dual $d(\lambda,\nu)=\inf_x\mathcal L(x,\lambda,\nu)$, permitiendo $-\infty$. Para cualquier punto factible $x$ y multiplicador dual factible, $d\le\mathcal L(x,\lambda,\nu)\le f(x)$. Tomando ínfimo primal y supremo dual resulta $d^*\le p^*$, la dualidad débil, válida aun sin convexidad. La función dual es cóncava: para dos multiplicadores $u,v$ y $t\in[0,1]$, el ínfimo de $t\mathcal L(x,u)+(1-t)\mathcal L(x,v)$ es al menos $td(u)+(1-t)d(v)$. La brecha $f(x)-d(\lambda,\nu)$ es no negativa y acota el exceso del objetivo factible sobre el óptimo. Si es cero, tenemos certificado global.

La dualidad fuerte significa igualdad de valores $p^*=d^*$. No se garantiza solo por escribir un problema convexo. Una condición suficiente usual de Slater para funciones convexas finitas y continuas en $\mathbb R^n$, igualdades afines y óptimo primal finito, es la existencia de un punto que cumpla las igualdades y todas las desigualdades estrictamente. En ese caso hay dualidad fuerte y se alcanza el óptimo dual. Esta es una versión suficiente del teorema, que enunciamos sin prueba general de separación convexa; versiones más generales utilizan interior relativo. Si Slater falla puede haber o no dualidad fuerte. También un certificado KKT prueba directamente brecha cero en el caso convexo, sin necesidad de invocar Slater.

**Ejemplo 6.** Minimizar $f=\tfrac12(x-3)^2$ con $x\le b=2$. El Lagrangiano es $\tfrac12(x-3)^2+\lambda(x-b)$. Para $\lambda\ge0$, el mínimo en $x$ satisface $x=3-\lambda$, y $d(\lambda)=(3-b)\lambda-\lambda^2/2$. Maximizar la parábola en $\lambda\ge0$ da $\lambda^*=1$. Entonces $x^*=2$, $d^*=1/2=p^*$. Si se usa $\lambda=0.8$, $d=0.8-0.32=0.48$; evaluar $f(2)=0.5$ da una brecha certificada de 0.02. No necesitamos conocer el óptimo exacto para certificar un error menor o igual a esa brecha.

## 7. Multiplicadores como sensibilidad física

Considera $p(b)=\min f(x)$ sujeto a $Ax=b$. Si $x^*(b)$ y $\nu^*(b)$ son diferenciables localmente, derivar $Ax^*(b)=b$ da $A\,D_bx^*=I$. Por regla de la cadena, $\nabla_b p=(D_bx^*)^T\nabla_x f=-(D_bx^*)^TA^T\nu=-\nu$. Para la desigualdad $a^Tx\le b$ bajo condiciones análogas y conjunto activo estable, $p'(b)=-\lambda^*$: relajar un límite activo no puede aumentar el mínimo. En cambios de conjunto activo puede perderse diferenciabilidad de órdenes superiores o incluso del valor. No interpretaremos la sensibilidad como una predicción global.

En el ejemplo de los depósitos, si $Q$ varía, $q=(Q/3,2Q/3)$ y $p(Q)=Q^2/3$. Por tanto $p'(Q)=2Q/3$; para $Q=3$ es $2=-\nu$. Si $Q$ está en moles y $U$ en J, el multiplicador de la igualdad tiene unidades J/mol. Este significado explica por qué un multiplicador puede representar una reacción mecánica o un potencial químico, según la formulación. No es una constante universal: depende de la normalización de la restricción. Si multiplicamos $h$ por $10$, el multiplicador se divide por $10$ y la fuerza normal física $J_h^T\nu$ permanece igual.

## 8. Programación cuadrática y restricciones en ML

Un programa cuadrático convexo tiene objetivo $\tfrac12x^THx+c^Tx$ con $H\succeq0$ y restricciones lineales. Si $H\succ0$, es estrictamente convexo. Resolver por conjunto activo significa elegir restricciones candidatas activas, resolver el sistema de igualdades correspondiente y verificar KKT incluyendo las demás desigualdades. Es útil didácticamente para problemas pequeños, pero enumerar todos los subconjuntos cuesta exponencialmente. Los métodos especializados de programación cuadrática son preferibles a esa enumeración en dimensión alta.

**Ejemplo 7 (pesos no negativos).** Sean dos mediciones de mezcla $x_1,x_2$ con objetivo $\tfrac12[(x_1-1.4)^2+(x_2+0.4)^2]$ y $x_1+x_2=1$, $x\ge0$. La solución libre $(1.4,-0.4)$ ya suma uno, pero viola positividad. Sobre el simplex, $x_2=1-x_1$ con $x_1\in[0,1]$, la pérdida es $(x_1-1.4)^2$; el óptimo es $(1,0)$, valor $0.16$. El gradiente allí es $(-0.4,0.4)$. Para $g_i=-x_i$, $\nabla f+\nu(1,1)-\lambda=0$: $\lambda_1=0$, $\nu=0.4$, $\lambda_2=0.8$. Si un algoritmo retorna $(1.01,-0.01)$ con menor pérdida, no ha mejorado el problema restringido. En aprendizaje automático, restricciones de simplex aparecen en mezclas y pesos de modelos; su interpretación como probabilidades requiere además que los datos y el modelo lo justifiquen.

## 9. Proyección sobre conjuntos convexos

Sea $C$ cerrado, convexo y no vacío. Su proyección euclidiana es $P_C(z)=\arg\min_{x\in C}\tfrac12\|x-z\|_2^2$. Existe porque un subnivel que contiene algún punto factible es compacto; es única por convexidad estricta del cuadrado de la norma. Para $p=P_C(z)$ y $y\in C$, el segmento $p+t(y-p)$ es factible. La derivada en $t=0^+$ de la distancia cuadrática no puede ser negativa, de donde

$$ (z-p)^T(y-p)\le0 \quad\forall y\in C.$$

Recíprocamente, expandiendo $\|y-z\|^2=\|p-z\|^2+\|y-p\|^2-2(z-p)^T(y-p)$ se prueba que esta desigualdad caracteriza la proyección. Para $p=P_C(z),q=P_C(w)$, aplicar la desigualdad a $q$ y $p$ respectivamente y sumar lleva a $\|p-q\|^2\le(p-q)^T(z-w)$. Cauchy–Schwarz implica $\|p-q\|\le\|z-w\|$: la proyección no expande distancias. Si $C$ no es convexo, la proyección puede no ser única (por ejemplo, sobre dos puntos a igual distancia).

Casos computables: en una caja $[l_i,u_i]$, la proyección se aplica coordenada por coordenada, $p_i=\min(u_i,\max(l_i,z_i))$. Sobre un hiperplano $a^Tx=b$ con $a\ne0$, resolver el multiplicador de la distancia da $p=z-a(a^Tz-b)/\|a\|^2$. Para el simplex $\{x_i\ge0,\sum_i x_i=1\}$, las KKT dan $p_i=\max(z_i-\tau,0)$, donde $\sum_i\max(z_i-\tau,0)=1$. Ordenando $z_{(1)}\ge\cdots\ge z_{(n)}$, se identifica $\rho=\max\{j:z_{(j)}>(\sum_{k\le j}z_{(k)}-1)/j\}$ y $\tau=(\sum_{k\le\rho}z_{(k)}-1)/\rho$. La fórmula se obtiene suponiendo las $\rho$ componentes positivas y comprobando consistencia del umbral. Complejidad $O(n\log n)$ por ordenamiento.

**Ejemplo 8.** Proyectar $z=(0.8,0.4,-0.2)$ sobre el simplex. Si las dos primeras componentes son positivas, $\tau=(0.8+0.4-1)/2=0.1$. Resulta $p=(0.7,0.3,0)$ y la tercera satisface $-0.2-0.1\le0$. La suma es uno. Normalizar la parte positiva daría $(2/3,1/3,0)$, que no es la proyección euclidiana. La distancia cuadrática del primer método es $0.01+0.01+0.04=0.06$; la del segundo es aproximadamente $0.06222$. No confundir normalización con proyección.

## 10. Descenso proyectado y criterio de parada

El paso de descenso proyectado es

$$x_{k+1}=P_C(x_k-\eta\nabla f(x_k)).$$

Es el mínimo sobre $C$ del modelo $f(x_k)+\nabla f(x_k)^T(y-x_k)+(2\eta)^{-1}\|y-x_k\|^2$, obtenido completando cuadrados. Si $f$ tiene gradiente $L$-Lipschitz y $x_k\in C$, la condición variacional de proyección con $y=x_k$ da $\nabla f(x_k)^Td_k\le-\|d_k\|^2/\eta$, donde $d_k=x_{k+1}-x_k$. El lema de descenso de la clase 11 permite deducir

$$f(x_{k+1})\le f(x_k)-(1/\eta-L/2)\|d_k\|^2.$$

Por tanto para $0<\eta<2/L$ hay descenso si el paso no es cero. Si $f$ está acotada inferiormente en $C$ y $\eta$ es fija, sumar telescópicamente implica $\sum_k\|d_k\|^2<\infty$ y $d_k\to0$. Esto no prueba por sí solo convergencia de toda la sucesión. Definimos el mapeo de gradiente $G_\eta(x)=(x-P_C(x-\eta\nabla f(x)))/\eta$. Vale cero exactamente cuando $\nabla f(x)^T(y-x)\ge0$ para todo $y\in C$. En convexidad esto equivale a óptimo global, mediante la desigualdad de primer orden. Es un criterio de parada mejor que $\|\nabla f\|$ cuando el mínimo está en la frontera.

**Ejemplo 9.** Desde $x=0$, minimizar $\tfrac12(x-3)^2$ en $[0,2]$ con $\eta=0.5$. El primer paso libre es $1.5$, factible. El segundo es $2.25$, proyectado a $2$. El siguiente también se proyecta a $2$, luego $G_\eta(2)=0$ aunque $f'(2)=-1$. No se debe aumentar el número de iteraciones esperando que ese gradiente libre desaparezca.

## 11. Penalización, barreras y cambio de variables

Una penalización cuadrática para igualdad es $F_\rho=f+\tfrac\rho2\|h\|^2$, y para desigualdad $F_\rho=f+\tfrac\rho2\sum_i\max(0,g_i)^2$. Aumentar $\rho$ suele reducir violaciones pero cambia el problema y empeora el condicionamiento. Para el caso $f=\tfrac12(x-3)^2$, $h=x-2$, el mínimo penalizado satisface $x-3+\rho(x-2)=0$, así $x=2+1/(1+\rho)$. Nunca es exactamente factible para $\rho$ finito. La barrera logarítmica $f-\mu\sum_i\log(-g_i)$ exige un punto inicial estrictamente factible; divergencia al acercarse desde dentro a la frontera no equivale a imponer la frontera exactamente. Los métodos de punto interior disminuyen $\mu$ siguiendo una trayectoria central. Para $x\le2$, minimizar $\tfrac12(x-3)^2-\mu\log(2-x)$ implica $x-3+\mu/(2-x)=0$. Con $s=2-x>0$ se obtiene $s^2+s=\mu$, de modo que $s=(\sqrt{1+4\mu}-1)/2$ y $x\uparrow2$ cuando $\mu\downarrow0$. Ambas estrategias aproximan desde lados diferentes.

Una reparametrización $k=e^\theta$ impone positividad estricta, pero $\partial_\theta f=k\partial_k f$ y $\partial_{\theta\theta}^2 f=k^2\partial_{kk}^2 f+k\partial_k f$. Si $k$ es muy pequeño, el gradiente en $\theta$ puede ser pequeño aun cuando la derivada física sea grande. La reparametrización cambia la geometría de la optimización y no representa $k=0$ con $\theta$ finito. Para fracciones, softmax impone positividad y suma unitaria; no alcanza exactamente componentes nulas y es invariante a añadir una constante común a sus logits. Un modelo físico debe decidir si permite la frontera.

## 12. Introducción a la optimización proximal

Para $F(x)=f(x)+r(x)$, donde $f$ es suave y $r$ convexa posiblemente no diferenciable, definimos

$$\operatorname{prox}_{\eta r}(z)=\arg\min_u\{\tfrac12\|u-z\|^2+\eta r(u)\}.$$

El paso proximal es $x^+=\operatorname{prox}_{\eta r}(x-\eta\nabla f(x))$. Si $r$ es la función indicadora convexa de $C$ (cero dentro, infinito fuera), recuperamos descenso proyectado. Si $r=\lambda\|x\|_1$, el subproblema se separa por coordenadas. Para una coordenada, $u>0$ exige $u-z+\eta\lambda=0$, luego $u=z-\eta\lambda>0$; $u<0$ exige $u=z+\eta\lambda<0$. En $u=0$, el subdiferencial $[-1,1]$ de $|u|$ permite $0\in-z+\eta\lambda[-1,1]$ si $|z|\le\eta\lambda$. Unificando:

$$S_{\eta\lambda}(z)=\operatorname{sign}(z)\max(|z|-\eta\lambda,0).$$

**Ejemplo 10.** Minimizar $\tfrac12\|x-(2,-0.3,0.7)\|^2+0.5\|x\|_1$. La solución es $S_{0.5}(2,-0.3,0.7)=(1.5,0,0.2)$. La coordenada nula tiene gradiente suave $0.3$, compensado por un subgradiente de $0.5|x|$ en $[-0.5,0.5]$. En cambio Ridge con $r=\tfrac\lambda2\|x\|^2$ da $x=z/(1+\lambda)$, que no anula coordenadas no nulas. Esta diferencia es importante al estudiar regresión dispersa, pero no garantiza que la solución dispersa corresponda a la verdad física.

## 13. Nesterov: anticipar el desplazamiento

En la clase 11 usamos el Momentum no normalizado. Para comparar con una convención de desplazamiento, escribimos $v_{k+1}=\beta v_k-\eta\nabla f(x_k)$, $x_{k+1}=x_k+v_{k+1}$. El Nesterov con punto anticipado evalúa el gradiente en $y_k=x_k+\beta v_k$:

$$v_{k+1}=\beta v_k-\eta\nabla f(y_k),\quad x_{k+1}=x_k+v_{k+1}.$$

Para una cuadrática con curvatura $\lambda$, el error respecto al mínimo satisface $e_{k+1}=(1-\eta\lambda)[(1+\beta)e_k-\beta e_{k-1}]$. En efecto, $v_k=e_k-e_{k-1}$ y $y_k-x^*=(1+\beta)e_k-\beta e_{k-1}$. La recurrencia característica es $r^2-(1-\eta\lambda)(1+\beta)r+(1-\eta\lambda)\beta=0$. Sus raíces determinan estabilidad; esta recurrencia no es la de heavy-ball. Para una función convexa suave existe un esquema de aceleración con parámetros dependientes de la iteración y tasa $O(1/k^2)$ en pérdida bajo las hipótesis usuales, frente a $O(1/k)$ de GD. No atribuimos automáticamente esa tasa a cualquier elección fija de $\eta,\beta$, ni al caso no convexo. En el caso fuertemente convexo con constantes conocidas se puede usar $\eta=1/L$ y $\beta=(\sqrt L-\sqrt\mu)/(\sqrt L+\sqrt\mu)$ en el esquema anticipado. Se necesita conocer o estimar la curvatura; una elección demasiado agresiva puede oscilar.

**Ejemplo 11.** En $f(x)=2x^2$, $x_k=1$, $v_k=-0.2$, $\eta=0.1$, $\beta=0.8$. Momentum usa $g=4$, $v^+=-0.16-0.4=-0.56$, $x^+=0.44$. Nesterov usa $y=0.84$, $g(y)=3.36$, $v^+=-0.16-0.336=-0.496$, $x^+=0.504$. En esta iteración particular Momentum obtiene menor pérdida; no es una prueba de superioridad a largo plazo. El punto de anticipación reduce aquí la intensidad de la corrección porque está más cerca del mínimo. En una red profunda se reutiliza una evaluación de gradiente por paso, como en Momentum, aunque el estado debe almacenarse.

## 14. AdaGrad y geometría adaptativa

El descenso con precondicionamiento diagonal modifica la escala de cada coordenada, $x_{t+1}=x_t-\eta D_t^{-1}g_t$. Si $D_t\succ0$, la dirección $-D_t^{-1}g_t$ es descendente cuando $g_t\ne0$, pues su producto con el gradiente es $-g_t^TD_t^{-1}g_t<0$. Sin embargo la longitud de paso debe ser adecuada: una dirección descendente no garantiza descenso para un paso arbitrariamente grande. AdaGrad acumula cuadrados de gradientes:

$$s_t=s_{t-1}+g_t\odot g_t,\qquad x_t=x_{t-1}-\eta\frac{g_t}{\sqrt{s_t}+\epsilon}.$$

Aquí $g_t=\nabla f(x_{t-1})$ y todas las operaciones de división y raíz son por componente. $s_0=0$. Usamos $\epsilon$ fuera de la raíz; Zhang presenta variantes con el estabilizador dentro, y ambas convenciones difieren sobre todo cuando el acumulador es pequeño. La magnitud del paso de una coordenada sin historial (y gradiente no nulo) se acerca a $\eta$; una coordenada con muchos gradientes grandes recibe pasos relativamente menores. Si $g_t=c$ constante en una coordenada, $s_t=tc^2$, y para $\epsilon$ despreciable el paso tiene magnitud $\eta/\sqrt t$. El acumulador nunca disminuye: en un problema no estacionario, un periodo de gradientes grandes puede impedir ajustes posteriores efectivos. No se trata de una estimación de la matriz Hessiana, ni de una varianza centrada; es una suma de cuadrados de gradientes. El método depende de las coordenadas, lo cual importa si los parámetros físicos tienen unidades y escalas distintas.

**Ejemplo 12.** Con $g_1=(2,0.1)$, $g_2=(2,0.3)$, $\eta=0.1$ y omitiendo $\epsilon$ solo en este cálculo, $s_1=(4,0.01)$ y el primer paso es $(-0.1,-0.1)$. $s_2=(8,0.10)$, por lo que el segundo paso es $(-0.07071,-0.09487)$. Si el segundo parámetro solo hubiera recibido su primer gradiente en el segundo paso, su acumulador sería $0.09$ y el paso casi $-0.1$. Estas magnitudes explican el interés de AdaGrad en características escasas; no garantizan un menor error de prueba.

## 15. RMSProp y Adadelta

RMSProp reemplaza la suma creciente por una media móvil exponencial:

$$s_t=\rho s_{t-1}+(1-\rho)g_t^2,\quad x_t=x_{t-1}-\eta g_t/(\sqrt{s_t}+\epsilon).$$

Desarrollando por inducción con $s_0=0$ se obtiene $s_t=(1-\rho)\sum_{j=1}^t\rho^{t-j}g_j^2$. La suma de pesos es $1-\rho^t$. La memoria efectiva es del orden $1/(1-\rho)$, no una ventana rectangular. Si el gradiente permanece constante $c$, $s_t=c^2(1-\rho^t)$: a diferencia de AdaGrad no crece ilimitadamente. RMSProp clásico no aplica necesariamente corrección de sesgo inicial; por eso el primer paso puede ser aproximadamente $\eta/\sqrt{1-\rho}$, superior a $\eta$. Si el gradiente se vuelve cero, $s_t$ decae exponencialmente. No hay garantía de que converja con tasa fija al mínimo exacto; puede mantener oscilaciones pequeñas.

Adadelta usa además una media de los cuadrados de los desplazamientos, $u_t=\rho u_{t-1}+(1-\rho)\Delta x_t^2$. En una convención común:

$$\Delta x_t=-\frac{\sqrt{u_{t-1}+\epsilon}}{\sqrt{s_t+\epsilon}}g_t.$$

La relación entre raíces compensa dimensiones en una formulación idealizada; la implementación usa estabilizadores numéricos y puede incluir un factor global de aprendizaje. $u_0=0$ requiere un estabilizador positivo para que el primer desplazamiento no sea cero. Se actualiza $u$ después de calcular $\Delta x_t$, no antes. Es un método relacionado, no un algoritmo libre de decisiones: $\rho$, $\epsilon$ y las escalas siguen afectando su comportamiento. En los laboratorios nos concentraremos en AdaGrad, RMSProp y Adam, y dejamos Adadelta como ejercicio de extensión.

## 16. Adam: momentos, sesgo inicial y límites

Adam combina medias móviles del gradiente y su cuadrado. Para una sucesión de gradientes $g_t$:

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,$$
$$\hat m_t=m_t/(1-\beta_1^t),\qquad \hat v_t=v_t/(1-\beta_2^t),\qquad x_t=x_{t-1}-\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon).$$

**Demostración de la corrección inicial.** Para $m_0=0$, desenrollar la recurrencia da $(1-\beta_1)\sum_{j=1}^t\beta_1^{t-j}g_j$. Si las esperanzas marginales de los gradientes son iguales a $\mu$, la linealidad de esperanza da $E[m_t]=(1-\beta_1^t)\mu$. Análogamente, bajo segundo momento marginal constante $\xi=E[g_t^2]$, $E[v_t]=(1-\beta_2^t)\xi$. Dividir por esos factores elimina el efecto de inicialización bajo dichas hipótesis, no todos los sesgos de un proceso de entrenamiento no estacionario. En particular $E[\hat m/\sqrt{\hat v}]$ no se obtiene dividiendo esperanzas. $v_t$ estima un segundo momento no centrado, no la varianza $E[g^2]-E[g]^2$. El exponente comienza en $t=1$, nunca en cero. La raíz y división son componente a componente. Implementaremos Adam con el estabilizador fuera de la raíz y el cuadrado del gradiente medio del minibatch. En el libro de Prince, la formulación ilustrativa del momento estocástico incluye sumas por muestra; el cuadrado de la media y la media de los cuadrados no coinciden en general. Nuestra convención coincide con la actualización de Zhang para un gradiente por paso. No mezclaremos ambas al comparar códigos.

**Ejemplo 13.** Con $g_1=4$, $\beta_1=0.9$, $\beta_2=0.999$, $\eta=0.01$: $m_1=0.4$, $v_1=0.016$. Tras corregir, $\hat m_1=4$, $\hat v_1=16$, y el desplazamiento es aproximadamente $-0.01$. Sin corregir sería aproximadamente $-0.03162$. Para un gradiente constante, los momentos corregidos son exactamente $g$ y $g^2$ para cualquier paso. En un entrenamiento real el gradiente varía, y esa identidad deja de cumplirse. No debe usarse Adam como certificado de optimalidad: incluso existen problemas convexos para los que variantes de Adam con pasos particulares no convergen. Una norma de gradiente pequeña, pérdida estable o número grande de iteraciones son indicadores diferentes. La generalización también depende de datos, arquitectura, regularización y validación. Compara métodos con el mismo presupuesto de evaluaciones, no solo con el número de épocas.

AdamW desacopla el decaimiento de parámetros del gradiente adaptativo: $x^+=(1-\eta\lambda)x-\eta\hat m/(\sqrt{\hat v}+\epsilon)$. En GD sin precondicionador, añadir $\lambda x$ al gradiente produce el mismo término de contracción; en Adam, introducirlo en el gradiente modifica además ambos momentos y no equivale en general a AdamW. Aquí solo se presenta como distinción conceptual, no se prescribe una intensidad universal de regularización.

## 17. Programación de tasas y protocolo de comparación

Una tasa constante simplifica el análisis; una tasa variable puede acelerar la etapa inicial y disminuir las oscilaciones tardías. Ejemplos son escalones, decaimiento exponencial $\eta_t=\eta_0\gamma^t$, y coseno $\eta_t=\eta_{\min}+(\eta_{\max}-\eta_{\min})(1+\cos(\pi t/T))/2$ para $0\le t\le T$. El calentamiento inicial aumenta gradualmente la tasa para reducir actualizaciones excesivas al inicio; no es obligatorio en problemas pequeños. Si la suma de pasos es finita, un algoritmo puede recorrer una distancia total finita y detenerse lejos del mínimo. Para SGD clásico con hipótesis adicionales, condiciones frecuentes son $\sum_t\eta_t=\infty$ y $\sum_t\eta_t^2<\infty$. La familia $\eta_t=a/(b+t)^p$ cumple ambas si $1/2<p\le1$. Un calendario coseno finito no pretende satisfacer condiciones asintóticas de Robbins–Monro: se utiliza con un presupuesto finito. No extrapolar su comportamiento más allá de $T$ sin definir un reinicio.

Compara al menos GD, Momentum, Nesterov y Adam con el mismo punto de inicio, datos, función de pérdida y número de gradientes. Registra además tiempo, número de evaluaciones de función y memoria; Newton y cuasi-Newton hacen trabajo adicional por iteración. Ajusta hiperparámetros sobre validación, mantén prueba reservada, repite semillas cuando hay muestreo y reporta dispersión. Para comparar optimizadores en un problema físico no basta con una gráfica de la pérdida: debes incluir error de parámetro (si existe verdad sintética), violaciones de restricciones, gradiente proyectado y diagnóstico de identificabilidad. En problemas experimentales sin verdad conocida, reporta incertidumbre, residuos y límites de validez. Las unidades de los parámetros influyen en los pasos; conviene trabajar con variables adimensionales y regresar al sistema físico al interpretar los resultados.

## 18. Cuasi-Newton: BFGS y L-BFGS

Newton requiere calcular y resolver con el Hessiano. BFGS construye una aproximación simétrica $B$ del Hessiano, o $H$ de su inversa, a partir de diferencias de iterados $s=x_{k+1}-x_k$ y gradientes $y=\nabla f(x_{k+1})-\nabla f(x_k)$. Por Taylor, $y\approx\nabla^2 f(x_k)s$. La condición secante para la inversa es $H_{k+1}y=s$. Una actualización que la satisface es, con $\rho=1/(y^Ts)$,

$$H_{k+1}=(I-\rho sy^T)H_k(I-\rho ys^T)+\rho ss^T.$$

**Demostración de secante y positividad.** Multiplicando por $y$, $(I-\rho ys^T)y=y-\rho y(s^Ty)=0$; el segundo término da $\rho s(s^Ty)=s$. La expresión es simétrica. Para $z\ne0$, escribir $w=(I-\rho ys^T)z$ y $z^TH_{k+1}z=w^TH_kw+\rho(s^Tz)^2$. Si $H_k\succ0$ y $y^Ts>0$, ambos términos son no negativos y no pueden ser simultáneamente cero: $s^Tz=0$ implicaría $w=z\ne0$. Luego $H_{k+1}\succ0$. En consecuencia $p=-H_k\nabla f$ es dirección descendente si el gradiente no es cero. Una búsqueda lineal con condiciones de Wolfe (incluyendo curvatura) garantiza $y^Ts>0$ para dirección descendente y paso positivo: $s=\alpha p$ y $y^Ts=\alpha(g_{k+1}^Tp-g_k^Tp)\ge\alpha(c_2-1)g_k^Tp>0$. Armijo sola no basta para asegurar esa desigualdad; el código didáctico usa una búsqueda con verificación explícita de curvatura y reinicio si falla.

**Ejemplo 14.** Para $f=\tfrac12(4x^2+y^2)$, $H_0=I$, $x_0=(1,1)$ y un paso de longitud $1/4$ en dirección $-g=(-4,-1)$, $x_1=(0,0.75)$. Entonces $s=(-1,-0.25)$, $y=(-4,-0.25)$ y $y^Ts=4.0625>0$. Se puede calcular $H_1$ por los dos productos de la fórmula y comprobar $H_1(-4,-0.25)^T=(-1,-0.25)^T$. El resultado no es todavía necesariamente la inversa exacta $\operatorname{diag}(0.25,1)$, porque solo se impuso información de una dirección. BFGS denso usa $O(n^2)$ memoria; L-BFGS conserva un historial pequeño de pares $(s,y)$ y usa una recurrencia de dos bucles para aplicar la aproximación sin construir la matriz. El costo de memoria es $O(mn)$ para $m$ pares. L-BFGS-B añade tratamiento de cotas de caja; no resuelve automáticamente cualquier igualdad o desigualdad no lineal. En SciPy utilizaremos `minimize` con L-BFGS-B y SLSQP como contrastes, verificando independientemente las restricciones, no suponiendo que `success=True` sea una demostración.

## 19. Caso integrador: reconstrucción física con restricciones

Modelaremos una medición espectral $b=Aq+\varepsilon$, donde cada columna de $A$ es la respuesta de una especie o fuente, $q$ sus fracciones y $b$ el espectro registrado. La calibración es lineal solo bajo la hipótesis de superposición de respuestas; no representa reacciones, saturación ni interacciones. El problema es

$$\min_q \tfrac12\|Aq-b\|^2+\tfrac\alpha2\|q\|^2,\qquad q\ge0,\ \mathbf1^Tq=1.$$

Gradiente $A^T(Aq-b)+\alpha q$, Hessiano $A^TA+\alpha I$. Para $\alpha>0$ es definido positivo, de modo que sobre el simplex el mínimo es único. Si el espectro es normalizado, la pérdida y el factor $\alpha$ tienen escalas que deben declararse. La restricción de suma conserva cantidad total conocida, la positividad excluye soluciones físicamente imposibles. La regularización no crea información: si dos columnas son casi iguales, cambiar una fracción por la otra apenas altera las mediciones. El vector $e_i-e_j$ es tangente al simplex y puede pertenecer a una dirección de curvatura pequeña. Aun una solución única puede ser poco fiable. Para certificar un candidato, computa la suma y la mínima fracción, estima el multiplicador de igualdad a partir de componentes positivas, calcula $\lambda=\nabla f+\nu\mathbf1$, y comprueba no negatividad, estacionariedad y complementariedad. No se deben redondear fracciones pequeñas antes de comprobar KKT. La comparación incluye el ajuste libre, proyección y solución restringida, además de la respuesta en observaciones de prueba independientes. Un menor residuo libre puede corresponder a valores negativos e ininterpretables. La verdad sintética solo se consulta al final para comparar errores; no se usa para elegir el optimizador.

## 20. Laboratorios y proyecto integrador

El [laboratorio](laboratorio.ipynb) tiene seis prácticas independientes. A resuelve equilibrio con igualdad, verifica la sensibilidad del valor y el sistema de bloques. B muestra KKT, brecha dual y descenso proyectado, incluyendo penalización y barrera. C compara proyección sobre simplex, descenso proximal y el caso de señales dispersas. D compara GD, Momentum, Nesterov, AdaGrad, RMSProp, Adam y un calendario en una cuadrática mal condicionada y en Rosenbrock. E implementa BFGS con control de curvatura y contrasta L-BFGS-B con ajuste térmico acotado. F recupera fracciones espectrales con restricciones y evalúa el error físico y el de predicción. Todos emplean datos sintéticos, semilla fija y gráficos reproducibles.

Proyecto: plantea una mezcla de tres fuentes con fracciones conocidas para simular, agrega ruido independiente, reserva observaciones de prueba antes del ajuste, formula el simplex, implementa descenso proyectado y verifica KKT. Compara un problema bien condicionado con otro de respuestas casi colineales. Explica con autovalores o valores singulares por qué la recuperación cambia. Registra la sensibilidad al ruido y distingue error de predicción y de fracción. Si decides probar varios $\alpha$, emplea validación separada o un nivel de ruido conocido; nunca ajustes utilizando la prueba. Presenta hipótesis físicas, dimensiones y unidades, parámetros, semilla, resultados y límites. No atribuyas mediciones simuladas a un experimento real.

## 21. Formulario, glosario y errores frecuentes

| Concepto | Expresión | Condición |
|---|---|---|
| Estacionariedad restringida | $\nabla_x\mathcal L=0$ | regularidad para necesidad |
| Complementariedad | $\lambda_i g_i=0$ | $\lambda_i\ge0$, $g_i\le0$ |
| Brecha dual | $f(x)-d(\lambda,\nu)$ | puntos primal y dual factibles |
| Proyección | $P_C(z)$ | $C$ cerrado, convexo, no vacío |
| Gradiente proyectado | $G_\eta=(x-P_C(x-\eta g))/\eta$ | $\eta>0$ |
| Proximal L1 | $S_{\eta\lambda}(z)$ | $\lambda\ge0$ |
| Adam | $\eta\hat m/(\sqrt{\hat v}+\epsilon)$ | momentos por coordenada |
| BFGS | $H^+y=s$ | $y^Ts>0$ mantiene positividad |

Glosario: feasible set = conjunto factible; active constraint = restricción activa; multiplier = multiplicador; complementary slackness = holgura complementaria; duality gap = brecha dual; projected gradient = gradiente proyectado; proximal operator = operador proximal; learning rate schedule = calendario de tasa; bias correction = corrección de sesgo inicial; curvature condition = condición de curvatura; limited memory = memoria limitada.

Errores a evitar: exigir gradiente libre cero en la frontera; aplicar KKT sin revisar regularidad; tomar multiplicadores de igualdad no negativos; afirmar dualidad fuerte solo por convexidad; confundir proyección con normalización; penalizar unidades heterogéneas sin escalamiento; confundir segundo momento de Adam con varianza; usar $t=0$ en la corrección; afirmar que una tasa pequeña garantiza convergencia; elegir por error de prueba; formar inversas innecesarias; interpretar un mínimo regularizado como prueba de recuperación física. Para detectar errores de implementación, usa un caso analítico simple, compara diferencias finitas centrales de los gradientes, comprueba factibilidad y registra tolerancias antes de confiar en una biblioteca.

## 22. Evaluación y cierre de unidad

Resuelve los diez [ejercicios](ejercicios.ipynb), contrasta con las [soluciones](soluciones.ipynb) únicamente después de intentar los problemas y realiza la [evaluación](evaluacion.md) sobre 20 puntos. Meta de aprendizaje: explicar los supuestos y reproducir una derivación sin consultar código, además de ejecutar y verificar los experimentos. El registro de avance debe reflejar resultados reales, no la mera existencia del material. Con esta clase finaliza la Unidad 4. En la Unidad 5 empezaremos probabilidad: espacios muestrales, axiomas, probabilidad condicional, independencia y teorema de Bayes, seguidos de variables aleatorias y estadística inferencial. La fuente principal será el capítulo 6 de Deisenroth complementado por Casella–Berger y Ahn.
