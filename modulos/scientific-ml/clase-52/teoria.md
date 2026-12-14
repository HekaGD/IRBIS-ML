# Clase 52 — Problemas inversos

**IRBIS ML · Módulo V · Unidad 28 · Nivel universitario**

## 0. Ruta de aprendizaje

Tiempo sugerido: 14 horas (5 de teoría y demostraciones, 2 de ejercicios, 4 de laboratorio, 2 de proyecto y 1 de evaluación). Requisitos: álgebra lineal y SVD (clases 07–08), estimación e inferencia bayesiana (17–19), regularización (22), PINNs (49), sistemas dinámicos (50) y ecuaciones de física matemática (51). El objetivo es distinguir la reconstrucción de una cantidad física de la mera predicción de una observación. Al finalizar podrás construir un operador de observación, diagnosticar no unicidad e inestabilidad, derivar regularizadores, cuantificar incertidumbre local, identificar parámetros y campos, descubrir ecuaciones y diseñar sensores para mejorar la observabilidad. La fuente principal es Calin, capítulos 10–14; las páginas, convenciones y ampliaciones propias se detallan en [Referencias](referencias.md). No se reproducen los códigos del texto: todos los experimentos son originales, autocontenidos y sintéticos.

## 1. Del problema directo al inverso

En una ley física $\mathcal F(u,m)=0$, $u$ representa el estado (temperatura, desplazamiento o campo) y $m$ el objeto que lo gobierna (parámetro, fuente, condición inicial o coeficiente). Un problema directo fija $m$ y calcula $u=S(m)$ mediante la ley y las condiciones conocidas. Un instrumento no suele observar todo el campo. Si $\mathcal H$ representa el proceso de medición, definimos

$$d=G(m)+\epsilon,\qquad G=\mathcal H\circ S,$$

con $d\in\mathbb R^N$, $\epsilon$ ruido, y $G$ el operador directo de observación. En la inversión, $d$ es conocido y buscamos $m$. El operador $\mathcal H$ puede consistir en muestrear algunos puntos, integrar el campo sobre el área de un detector o aplicar una respuesta instrumental. Separar estos niveles permite distinguir error del sensor, error de discretización y error del modelo físico. La misma ecuación admite diferentes problemas inversos según cuál sea la incógnita.

**Ejemplo 1.** Un resorte ideal obedece $F=kx$. Si $k=200\,\mathrm{N/m}$ y $x=0.015\,\mathrm m$, predecimos $F=3\,\mathrm N$. Si medimos $F=3.1\,\mathrm N$ a esa elongación, obtenemos $\hat k=206.67\,\mathrm{N/m}$. Si la elongación también tiene error, el cociente ya no es un estimador de mínimos cuadrados ordinarios sin hipótesis adicionales. Si desconocemos tanto la calibración de fuerza como $k$, una medición solo identifica su combinación. Un aprendizaje más complejo no crea información adicional.

## 2. Existencia, unicidad y estabilidad de Hadamard

Un problema bien planteado satisface existencia de solución en el espacio elegido, unicidad y dependencia continua de los datos. Hay que especificar las normas: estabilidad en la norma de energía no equivale necesariamente a estabilidad de una derivada puntual. La existencia puede fallar porque el ruido desplaza las observaciones fuera del rango de $G$. La unicidad falla si dos objetos diferentes producen los mismos datos. La estabilidad falla cuando perturbaciones pequeñas de $d$ causan cambios grandes en la reconstrucción. En dimensión finita, una matriz de rango completo tiene inversa continua sobre su rango, pero puede estar extremadamente mal condicionada; en dimensión infinita la inversa puede no ser continua aun cuando sea única.

**Ejemplo 2.** Sea $G(m_1,m_2)=m_1+m_2$ y $d=3$. Todas las parejas $(3-s,s)$ son soluciones. La de norma euclídea mínima es $(1.5,1.5)$: sustituyendo obtenemos $(3-s)^2+s^2$ y su derivada $4s-6=0$. Elegirla equivale a introducir un criterio adicional, no a descubrir que la naturaleza necesariamente produjo dos contribuciones iguales. Un segundo sensor que observe $m_1-m_2=1$ elimina la ambigüedad y da $(2,1)$.

Para el problema lineal $d=Am+\epsilon$, el núcleo $\ker A$ contiene perturbaciones invisibles. Si $Ah=0$, $A(m+h)=Am$. En problemas no lineales, el rango del Jacobiano proporciona una prueba local de identificabilidad bajo condiciones de regularidad, pero no descarta simetrías globales. En el modelo $G(m)=m^2$ con $m\in\mathbb R$, $m$ y $-m$ son indistinguibles aunque $G'(m)\ne0$ fuera del origen. Restringir el signo puede ser físicamente razonable si $m$ es una magnitud positiva; debe justificarse antes de ajustar.

## 3. Descomposición singular y amplificación del ruido

Sea $A\in\mathbb R^{N\times P}$ de rango $r$. Su SVD compacta es $A=U_r\Sigma_rV_r^T$, con vectores singulares ortonormales y $\sigma_1\ge\cdots\ge\sigma_r>0$. El estimador de norma mínima que minimiza el residual es

$$m^\dagger=A^\dagger d=\sum_{i=1}^r\frac{u_i^Td}{\sigma_i}v_i.$$

Insertando $d=Am_*+\epsilon$:

$$m^\dagger=V_rV_r^Tm_*+\sum_i\frac{u_i^T\epsilon}{\sigma_i}v_i.$$

El primer término es la proyección visible; el segundo es el ruido amplificado. Con ruido centrado de covarianza $s^2I$, los coeficientes de error tienen varianza $s^2/\sigma_i^2$. La razón $\kappa_2=\sigma_1/\sigma_r$ mide el condicionamiento sobre el subespacio visible. Para una matriz invertible, $\|\delta m\|\le\|A^{-1}\|\|\delta d\|$ y $\|\delta m\|/\|m\|\le\kappa_2\|\delta d\|/\|d\|$. En unidades diferentes, esta razón depende del escalamiento de variables: antes de comparar parámetros heterogéneos debemos adimensionalizarlos o normalizarlos por escalas físicas.

**Ejemplo 3.** $A=\mathrm{diag}(1,0.01)$, $m_*=(1,1)$. Con $\delta d=(0,0.005)$, el dato pasa de $(1,0.01)$ a $(1,0.015)$; el estimador cambia a $(1,1.5)$. El error absoluto de la segunda medición es 0.005 y el de su parámetro es 0.5. El segundo canal es cien veces menos sensible. Añadir más muestras idénticas puede disminuir ruido independiente, pero no corrige una dirección exactamente invisible.

## 4. Tikhonov: problema variacional, filtros y sesgo

El problema lineal regularizado adopta la forma

$$J_\lambda(m)=\tfrac12\|Am-d\|_2^2+\tfrac\lambda2\|L(m-m_0)\|_2^2,$$

con $\lambda>0$, referencia $m_0$ y operador $L$ (identidad, derivada discreta, etc.). Al perturbar $m$ por $h$ obtenemos

$$\delta J=h^T[A^T(Am-d)+\lambda L^TL(m-m_0)].$$

La ecuación estacionaria es $(A^TA+\lambda L^TL)m=A^Td+\lambda L^TLm_0$. Su Hessiano es positivo definido si $\ker A\cap\ker L=\{0\}$. No es recomendable formar una inversa explícita: resolvemos el sistema aumentado $[A;\sqrt\lambda L]m\simeq[d;\sqrt\lambda Lm_0]$ por QR o SVD para evitar cuadrar innecesariamente el condicionamiento.

Con $m_0=0,L=I$, se diagonaliza en la base singular:

$$m_\lambda=\sum_i\frac{\sigma_i}{\sigma_i^2+\lambda}(u_i^Td)v_i.$$

En ausencia de ruido, el factor sobre cada componente real es $\sigma_i^2/(\sigma_i^2+\lambda)$. Aparece sesgo hacia cero, pero se reduce la varianza a $s^2\sigma_i^2/(\sigma_i^2+\lambda)^2$. La regularización no recupera mágicamente los modos ocultos: cambia el compromiso entre resolución y estabilidad. Si $L$ aproxima derivadas, el peso de suavidad debe incluir el paso de malla adecuado para que el significado de $\lambda$ no cambie arbitrariamente al refinar.

**Ejemplo 4.** Para el ejemplo 3, con dato $(1,0.015)$ y $\lambda=10^{-4}$, se obtiene $(1/1.0001,0.01(0.015)/(0.0001+0.0001))=(0.9999,0.75)$. El error en el segundo parámetro disminuye de 0.5 a 0.25 en esta realización, pero con datos exactos el mismo regularizador produciría 0.5 en lugar de 1. Por ello no se afirma que aumentar $\lambda$ mejore siempre.

## 5. TSVD, elección de regularización y resolución

La SVD truncada (TSVD) conserva únicamente los primeros $k$ términos: $m_k=\sum_{i=1}^k (u_i^Td/\sigma_i)v_i$. Funciona como filtro duro, a diferencia de la transición suave de Tikhonov. Se elige $k$ o $\lambda$ por datos reservados, principio de discrepancia o criterios de validación como GCV cuando sus supuestos son adecuados. Si $\epsilon\sim\mathcal N(0,s^2I)$, $E\|\epsilon\|^2=Ns^2$; buscamos un residual comparable con $s\sqrt N$, no necesariamente igual porque el ajuste consume grados de libertad y el ruido fluctúa. El principio de Morozov formal utiliza una cota de error y un factor de tolerancia. La curva L representa $\log\|Am-d\|$ frente a $\log\|Lm\|$: su esquina puede sugerir un equilibrio, no garantizar el óptimo. Validar en el espacio de observaciones tampoco garantiza identificar modos invisibles; se necesita información física complementaria.

**Ejemplo 5.** Con $A=\mathrm{diag}(1,0.1,0.001)$, $d=(1,0.1,0.002)$ y una escala típica del ruido de 0.001, la inversión directa da $(1,1,2)$. TSVD con $k=2$ da $(1,1,0)$ y residual 0.002. La tercera componente puede ser señal real o ruido; la decisión depende del prior y de la precisión exigida. Un sensor adicional sensible a esa componente vale más que una mera reducción de la pérdida.

![Espectro singular, reconstrucción de fuente y principio de discrepancia](figuras/01-poisson-inverso.png)

## 6. Inferencia probabilística y regularización bayesiana

Con errores gaussianos de covarianza $\Gamma\succ0$, la log-verosimilitud negativa, salvo constantes, es $\frac12(d-G(m))^T\Gamma^{-1}(d-G(m))$. Si el prior es $\mathcal N(m_0,C_0)$, su negativo logaritmo aporta $\frac12(m-m_0)^TC_0^{-1}(m-m_0)$. Bayes produce una distribución posterior, no solamente un punto. Para $G(m)=Am$, completando cuadrados:

$$C_{post}^{-1}=A^T\Gamma^{-1}A+C_0^{-1},$$

$$m_{post}=C_{post}(A^T\Gamma^{-1}d+C_0^{-1}m_0).$$

La media y el MAP coinciden en el caso gaussiano lineal; si $G$ es no lineal, pueden diferir y la posterior puede ser multimodal. Cuando $\Gamma=s^2I$ y $C_0=\tau^2I$, multiplicar el objetivo por $s^2$ revela $\lambda=s^2/\tau^2$. La elección del prior establece una escala de variación física. Una posterior estrecha bajo un prior extremadamente restrictivo no demuestra que los datos sean informativos. Si hay ruido correlacionado, el blanqueamiento mediante una factorización de $\Gamma$ transforma el problema al caso euclídeo. Un error de modelo ignorado puede producir intervalos demasiado estrechos.

**Ejemplo 6.** Una medición $d=am+\epsilon$ con $a=0.1$, $d=0.12$, $s=0.02$, prior $m\sim N(0,1)$: la precisión posterior es $0.01/0.0004+1=26$. La media es $(0.1\cdot0.12/0.0004)/26=1.15385$; desviación $1/\sqrt{26}=0.1961$. Sin prior, el estimador es 1.2 con desviación 0.2. Si $a=0$, posterior y prior coinciden exactamente.

## 7. Sensibilidades, Fisher y diseño de observaciones

Para $G$ diferenciable, cerca de $m_0$, $G(m_0+h)\approx G(m_0)+Jh$ con $J_{ij}=\partial G_i/\partial m_j$. Si el ruido gaussiano tiene covarianza fija, el gradiente de la pérdida ponderada es $J^T\Gamma^{-1}(G-d)$. La Hessiana de Gauss–Newton es $J^T\Gamma^{-1}J$, que coincide con la información de Fisher para este modelo de observación. La Hessiana exacta incluye además segundas derivadas de $G$ multiplicadas por residuos. El método de Levenberg–Marquardt amortigua las direcciones poco sensibles; el amortiguamiento de la iteración no es necesariamente el prior final. Bajo un modelo correcto, regularidad y suficiente información, la inversa de Fisher aproxima la covarianza del estimador. Si $J$ tiene columnas proporcionales hay degeneración local de primer orden. D-optimalidad maximiza $\det(J^T\Gamma^{-1}J)$ (volumen de incertidumbre local); E-optimalidad maximiza el menor autovalor y protege la dirección peor observada. Ambas dependen de las escalas y del modelo nominal.

**Ejemplo 7.** Dos sensores de igual ruido con Jacobiano $J_1=[1,1]$ solo observan una combinación. Con un segundo sensor $[1,-1]$ se obtiene $J^TJ=2I$. Si $s=0.1$, la varianza lineal de cada parámetro es $0.01/2=0.005$. En experimentos reales, variar la condición de excitación puede ser más eficaz que repetir la misma condición. Nunca se deben maximizar determinantes sin tener en cuenta unidades, costos y correlaciones.

## 8. Diferenciación ruidosa y reconstrucción de fuerzas

En mecánica, la ley $m\ddot q=F(t,q,\dot q)$ sugiere estimar aceleración a partir de posiciones. Para observaciones igualmente espaciadas $q_i=q(t_i)+\epsilon_i$, con ruido independiente de varianza $s^2$, la diferencia central de primera derivada tiene error de ruido $(\epsilon_{i+1}-\epsilon_{i-1})/(2h)$ de varianza $s^2/(2h^2)$. La segunda derivada usa $(q_{i+1}-2q_i+q_{i-1})/h^2$, varianza $6s^2/h^4$. Aunque el error de truncamiento es $O(h^2)$ para una función suave, reducir $h$ incrementa drásticamente la amplificación de ruido a nivel de ruido por muestra fijo. El suavizado polinómico local, splines, formulaciones débiles o el ajuste de trayectorias mediante un integrador son alternativas. Suavizar demasiado elimina información física rápida; la ventana debe justificarse mediante validación o conocimiento de banda.

**Ejemplo 8.** Con $s=10^{-3}$ m y $h=0.01$ s, la desviación del ruido en velocidad es $0.0707$ m/s y en aceleración es $\sqrt6(10^{-3})/10^{-4}=24.49$ m/s². Aumentar frecuencia de muestreo no garantiza mejores derivadas si no disminuye el ruido o se cambia el estimador. En el laboratorio B se observa esta diferencia directamente.

Calin §§10.2–10.3 propone aprender trayectoria y campo conjuntamente mediante una pérdida de datos y consistencia diferencial. Si la masa no se conoce, las posiciones identifican aceleración $F/m$, no fuerza absoluta. Una representación de primer orden $\dot q=v,\dot v=a(t,q,v)$ evita derivadas de segundo orden de la red de posición, pero requiere dos ecuaciones residuales. Con una sola trayectoria, funciones que coinciden sobre ella pero difieren fuera son indistinguibles; se necesitan múltiples condiciones iniciales.

![Descubrimiento de la fuerza y prueba en una trayectoria nueva](figuras/02-descubrimiento.png)

## 9. Descubrimiento disperso de ecuaciones

Si sospechamos $\dot z=\sum_{j=1}^P\xi_j\phi_j(z)$, construimos una biblioteca de funciones candidatas. Para datos $z_i$, la matriz $\Theta_{ij}=\phi_j(z_i)$ y la velocidad estimada $Y$ permiten $Y\simeq\Theta\xi$. La hipótesis de parsimonia favorece pocos términos: minimizar $\|\Theta\xi-Y\|^2+\lambda\|\xi\|_1$ produce una solución tipo LASSO; otra opción es mínimos cuadrados con umbral secuencial (STLSQ). Primero se ajustan todos los términos; después se anulan coeficientes pequeños y se reajustan los restantes, repitiendo hasta estabilizar el soporte. Hay que escalar las columnas antes de usar umbrales y devolver los coeficientes a unidades físicas. No garantiza descubrir una ley ausente de la biblioteca ni es insensible a ruido y colinealidad. La validación incluye integrar la ley identificada, no solo explicar derivadas de entrenamiento.

**Ejemplo 9.** Para $\ddot q=-2q-0.4v-0.5q^3$, los estados $(q,v)=(1,0),(0,1),(2,0)$ producen aceleraciones $(-2.5,-0.4,-8)$. De la segunda ecuación $\xi_v=-0.4$; las restantes dan $\xi_q+\xi_3=-2.5$ y $2\xi_q+8\xi_3=-8$. Restando dos veces la primera, $6\xi_3=-3$; por tanto $\xi_3=-0.5,\xi_q=-2$. En una región de pequeñas amplitudes $q^3$ se vuelve pequeño y la estimación de ese coeficiente resulta sensible. Excitar amplitudes variadas aumenta información.

## 10. Identificar leyes de conservación

Un invariante escalar $I(z)$ de un campo autónomo satisface $dI/dt=\nabla I\cdot f=0$ a lo largo de soluciones. Para una función explícitamente temporal se añade $\partial_t I$. Calin §11.1 trata relaciones explícitas e implícitas entre variables observadas; aquí distinguimos una relación diferencial de un invariante escalar genuino. Si $I(z)=c^T\phi(z)$, el problema se vuelve $Dc=0$, $D_{ij}=\nabla\phi_j(z_i)\cdot f(z_i)$. Con ruido resolvemos $\min_{\|c\|=1}\|Dc\|^2$ por el autovector mínimo de $D^TD$ (o último vector singular de $D$). Excluimos la constante de la biblioteca; sin normalización, $I=0$ siempre sería una solución trivial. La escala física requiere información adicional y $I$ puede no ser único: cualquier función suave de un invariante también lo es.

**Ejemplo 10.** Duffing conservativo con masa unitaria, $\dot q=v,\dot v=-kq-gq^3$. Tomamos $I=c_1q^2+c_2v^2+c_3q^4$. Entonces $\dot I=(2c_1-2kc_2)qv+(4c_3-2gc_2)q^3v$. Para anularlo en una región se exige $c_1=kc_2,c_3=gc_2/2$. Fijando $c_2=1/2$ obtenemos la energía $H=v^2/2+kq^2/2+gq^4/4$. Con amortiguamiento $-bv$, la derivada es $-bv^2$: ya no es invariante. Una red con un falso prior de conservación podría forzar una ley incorrecta.

![Espectro de la matriz de derivadas e invariante identificado](figuras/03-invariante.png)

## 11. Calibración de parámetros y problema reducido

Si conocemos la estructura de una EDO $\dot z=f(z,m,t)$ y las condiciones iniciales, resolvemos $z=S(m)$ por cada parámetro candidato. Para observaciones $d_i=H_i z(t_i)+\epsilon_i$, el objetivo reducido es $J(m)=\frac12\sum_i\|H_i S(m)(t_i)-d_i\|_{\Gamma_i^{-1}}^2+R(m)$. La sensibilidad directa $S_m=\partial z/\partial m$ cumple $\dot S_m=f_zS_m+f_m$ y condición inicial dada por la derivada de $z_0$. Por regla de la cadena el gradiente de cada dato es $S_m(t_i)^TH_i^T\Gamma_i^{-1}(H_i z(t_i)-d_i)$. Recuperamos aquí los adjuntos de clase 50: para muchos parámetros, el coste de integrar sensibilidades crece con su número; un adjunto acumula las contribuciones de las observaciones (con saltos en tiempos de medición). La discretización y el método de diferenciación deben ser consistentes.

**Ejemplo 11.** Enfriamiento $\dot T=-k(T-T_a)$ con $T_a=20^\circ\mathrm C$, $T_0=80^\circ\mathrm C$ y $T(5\,\mathrm s)=50^\circ\mathrm C$, resulta $30=60e^{-5k}$, por tanto $k=\ln2/5=0.13863\,\mathrm{s^{-1}}$. Si $T_a$ también es desconocida, un solo dato deja infinitas parejas compatibles. Ajustar el logaritmo del exceso supone un modelo de ruido distinto del ruido aditivo en temperatura; cerca del fondo la transformación puede amplificar error y no ser definida si una medida cae por debajo de $T_a$.

## 12. PINNs inversas y restricciones físicas

En la clase 49 resolvimos problemas directos penalizando el residual. Ahora tanto $u_\theta$ como $m_\eta$ son entrenables. Definimos

$$J(\theta,\eta)=w_d\|\mathcal H u_\theta-d\|^2+w_f\|\mathcal F(u_\theta,m_\eta)\|^2+w_b J_b+w_0 J_0+\lambda R(m_\eta).$$

Cada norma discreta debe indicar si es suma o promedio y qué puntos se usan. En unidades físicas, un residual de temperatura por segundo no es comparable directamente con uno de temperatura. Se normalizan con escalas características y, si se conoce la incertidumbre, se ponderan los datos por su covarianza. Condiciones duras reducen el espacio admisible: si $u(0,x)=g(x)$, $u_\theta=g+tN_\theta$ la cumple exactamente; si se conocen fronteras homogéneas en un intervalo, multiplicar la corrección por $x(L-x)$ preserva los extremos, siempre que $g$ sea compatible. Para positividad se puede usar $m=m_{ref}e^\eta$ o softplus con escala y límite inferior justificado. Evitar regularizar parámetros con unidades distintas sin escalas. Optimizar el residual y los datos es una relajación del problema restringido exacto: un mínimo de pérdida no garantiza unicidad ni equilibrio entre sus componentes. Además, derivadas automáticas son exactas para la red salvo redondeo, no para el campo físico desconocido.

## 13. Difusividad térmica: deducción y estimación

Para una barra de longitud $L$ sin flujo en sus extremos, $u_t=\alpha u_{xx}$ y $u_x(0,t)=u_x(L,t)=0$. Si el exceso inicial es $U_0\cos(\pi x/L)$, la solución separable $u=U_0 A(t)\cos(\pi x/L)$ implica $A'=-\alpha(\pi/L)^2 A$, $A(0)=1$. La temperatura media del exceso es cero y permanece constante; con fondo no nulo, se conserva la integral total de temperatura bajo capacidad calorífica uniforme. Esta estructura permite identificar $\alpha$ a partir de la razón de amplitudes sin conocer el campo entero. En la PINN del laboratorio D se usa el modo espacial conocido y se aprende $A_\theta(t)=1+(t/t_{ref})N_\theta(t/t_{ref})$, con $t_{ref}=1$ s. Se impone el residuo temporal y se ajustan mediciones ruidosas; no se usa la amplitud exacta como objetivo.

**Ejemplo 12.** $L=1$ m, $A(0)=1,A(1\,\mathrm s)=0.45$. Entonces $\alpha=-L^2\log(0.45)/(\pi^2\cdot1\,\mathrm s)=0.0809\,\mathrm{m^2/s}$. La sensibilidad de una medición es $\partial_\alpha u=-(\pi/L)^2 t u$. En $x=L/2$, $u=0$ para el exceso del modo y no hay información sobre $\alpha$. Para un sensor fijo no nodal, $t e^{-\alpha(\pi/L)^2t}$ se maximiza cuando $t=1/[\alpha(\pi/L)^2]$. Medir solo en $t=0$ o cuando el modo ha desaparecido proporciona poca información. Con ruido fijo y modelo correcto, la varianza local es $s^2/\sum_i(\partial_\alpha u_i)^2$. La PINN no necesita resolver un sistema general de EDP en este ejemplo deliberadamente reducido; comparar con el ajuste exacto es una referencia exigente y barata.

![Perfil de verosimilitud de la difusividad](figuras/04-difusividad.png)

![Entrenamiento de la PINN inversa con modo espacial conocido](figuras/05-pinn-inversa.png)

## 14. Reconstruir una fuente de Poisson

Sea $-u_{xx}=f$ en $0<x<L$ con $u(0)=u(L)=0$. Las autofunciones $e_k=\sqrt{2/L}\sin(k\pi x/L)$ son ortonormales en $L^2(0,L)$ y $-e_k''=\mu_k e_k$, $\mu_k=(k\pi/L)^2$. Expandiendo $f=\sum f_ke_k$ y $u=\sum u_ke_k$:

$$u_k=f_k/\mu_k,\qquad f_k=\mu_k u_k.$$

El operador directo suaviza dos derivadas, la inversión las amplifica. La fuente puede ser única si el campo completo exacto es conocido, pero no estable en la norma $L^2$ de observación. Un ejemplo riguroso: perturbaciones $\delta u_k=e_k/\mu_k$ tienen norma que tiende a cero cuando $k\to\infty$, mientras que $-\delta u_k''=e_k$ tiene norma uno. Si observamos puntos en lugar de coeficientes, la matriz de observación incluye la evaluación de las funciones de base; muestreo escaso crea aliasing adicional. Para la fuente se puede imponer positividad, soporte o suavidad si existen razones físicas, por ejemplo densidad de carga conocida en signo. La pérdida PINN inversa $\|u_\theta''+f_\eta\|^2+\|\mathcal H u_\theta-d\|^2$ admite muchas fuentes si faltan datos: se necesita regularización de $f_\eta$ y validación.

**Ejemplo 13.** Para $L=1$ y $k=10$, $\mu_k=100\pi^2\approx986.96$. Un error modal de $10^{-4}$ en $u$ induce error $0.0987$ en $f$. En el modo 1 induce solo $9.87\times10^{-4}$. El laboratorio A muestra este crecimiento cuadrático y la reducción del error al filtrar modos ruidosos.

## 15. Reconstrucción del pasado térmico

Para el calor sin fuente con Dirichlet homogéneo, el mismo sistema de autofunciones diagonaliza la evolución: $a_k'(t)=-\alpha\mu_k a_k(t)$, de donde $a_k(t)=a_k(0)e^{-\alpha\mu_k t}$. El inverso formal de una observación a $t=t_o>0$ es

$$a_k(0)=e^{\alpha\mu_k t_o}a_k(t_o).$$

La inestabilidad es exponencial en $k^2$; a diferencia de Poisson, no es solo crecimiento polinómico. Para demostrar falta de continuidad, elige perturbación inicial $e_k$ de norma uno: su observación tiene norma $e^{-\alpha\mu_kt_o}\to0$. No se debe simular el calor hacia atrás con un esquema explícito de paso negativo y esperar estabilidad; la ecuación inversa amplifica las frecuencias físicas y numéricas. La regularización en amplitudes, una cota de energía inicial, un modelo paramétrico o mediciones tempranas son formas de estabilizar el problema. En una recta infinita, la solución es convolución con $K_t(x)=(4\pi\alpha t)^{-1/2}e^{-x^2/(4\alpha t)}$; su transformada de Fourier es $e^{-\alpha\xi^2t}$ para convención $e^{-i\xi x}$. La formulación con kernel de Calin §14.2 introduce directamente la física y regulariza el perfil inicial. En un dominio finito la base debe respetar las condiciones de frontera, no se debe aplicar ciegamente el kernel de toda la recta.

**Ejemplo 14.** En $L=1$, $\alpha=0.04$ y $t_o=0.18$, el modo 10 se atenúa por $e^{-0.04\pi^2(100)(0.18)}\approx8.2\times10^{-4}$. Ruido modal de $10^{-3}$ implica una incertidumbre del orden de 1.22 en su amplitud inicial. Un ajuste casi perfecto de la temperatura tardía puede ocultar un perfil inicial muy incorrecto. La clase utiliza TSVD y Tikhonov, no promete recuperar modos debajo de la resolución instrumental.

![Atenuación térmica y recuperación regularizada de la condición inicial](figuras/06-calor-inverso.png)

## 16. Recuperar frontera de Laplace y condiciones de onda

**Laplace.** En el disco de radio $R$ la solución armónica regular en el origen se obtiene separando en polares. Para $u=r^k\cos k\varphi$, $u_{rr}+r^{-1}u_r+r^{-2}u_{\varphi\varphi}=0$ (los términos $k(k-1)+k-k^2$ se cancelan). Por tanto, si la traza es $a_0+\sum_{k\ge1}(a_k\cos k\varphi+b_k\sin k\varphi)$, el campo interior multiplica cada término por $(r/R)^k$. La continuación armónica hacia la frontera es altamente sensible para $r\ll R$. La fórmula integral de Poisson de Calin §14.1 implementa el mismo operador directo; la base modal es una ampliación para geometría circular. Mediciones de borde adicionales o próximas al borde mejoran las singularidades. Para una geometría irregular se necesita un operador numérico o una representación apropiada, no reutilizar sin más la fórmula circular.

**Ejemplo 15.** Un armónico de orden 8 se atenúa a $0.5^8=0.003906$ en la mitad del radio, pero a $0.9^8=0.4305$ cerca de la frontera. Con igual ruido, el segundo sensor tiene sensibilidad unas 110 veces mayor a ese modo. No sustituye una cobertura angular adecuada: un sensor en un nodo del armónico sigue sin observarlo.

![Reconstrucción de frontera con dos configuraciones de sensores](figuras/07-frontera-laplace.png)

**Onda.** En cuerda fija, $u_{tt}=c^2u_{xx}$; $\omega_k=ck\pi/L$. Para datos iniciales $u(x,0)=\sum a_ke_k$ y $u_t(x,0)=\sum b_ke_k$,

$$u(x,t)=\sum_k[e_k(x)(a_k\cos\omega_k t+(b_k/\omega_k)\sin\omega_k t)].$$

Cada instantánea de desplazamiento completo entrega una ecuación por modo para dos coeficientes. Con dos tiempos $t_1,t_2$, el determinante del sistema modal es $\sin[\omega_k(t_2-t_1)]/\omega_k$. Se anula si la separación es múltiplo de medio período para ese modo. Varios tiempos no conmensurados mejoran la observabilidad; en el dominio infinito la fórmula de d'Alembert usa traslaciones e integral de la velocidad inicial (§14.3). A diferencia del calor, la evolución ideal de onda conserva energía y es reversible con el estado completo; sin embargo, observar solo desplazamiento o una zona limitada puede generar problemas inversos no únicos.

**Ejemplo 16.** Para un modo con $\omega=\pi$ s⁻¹, $t_1=0$, $t_2=0.5$ s, medidas modales $u_k(0)=0.3$ m y $u_k(0.5)=0.2$ m, resulta $a=0.3$ m y $b=0.2\pi=0.6283$ m/s, usando una base espacial adimensional. Si $t_2=1$ s, $\sin\pi=0$ y no hay información sobre $b$. Diseñar tiempos variados es parte del problema inverso.

![Desplazamiento y velocidad iniciales reconstruidos desde una o cuatro instantáneas](figuras/08-onda-inversa.png)

## 17. Descubrimiento de operadores de EDP y protocolo científico

Calin §13.7 plantea inferir coeficientes de $u_t=a(x)u_{xx}+b(x)u_x+c(x)u$. Si todos son constantes, una regresión con columnas $(u_{xx},u_x,u)$ es posible después de suavizar datos; si varían espacialmente, se necesitan bases o redes para representarlos. Para $u=e^{-\gamma t}\sin(kx)$ se tiene $u_{xx}=-k^2u$ y no podemos distinguir $a$ y $c$ por una sola frecuencia: $-\gamma=-ak^2+c$ admite infinitas parejas. Con dos frecuencias distintas, $\gamma_1=ak_1^2-c$, $\gamma_2=ak_2^2-c$, luego $a=(\gamma_2-\gamma_1)/(k_2^2-k_1^2)$; el diseño de excitación resuelve la degeneración ideal. Con ruido, se requiere estimación de covarianza y validación. Si el modelo es difusión variable por conservación de flujo, la forma física es $(a(x)u_x)_x=a u_{xx}+a'u_x$, no necesariamente $a u_{xx}$; ambas representan distintas hipótesis. Los coeficientes, sus unidades y restricciones deben declararse.

Protocolo: delimitar cantidades observables, unidades, ruido y modelo directo; realizar prueba de rango/sensibilidad; construir referencia clásica; seleccionar prior y regularización con datos de validación; reservar ensayos completos; verificar ley y condiciones en el dominio independiente; reportar error de parámetros, predicción, residual, coste, incertidumbre y resolución. Para evitar el *crimen inverso*, simular observaciones con un discretizador más fino o distinto al utilizado para reconstrucción cuando sea posible. Los laboratorios aquí usan operadores exactos truncados o simulaciones del mismo modelo estructural como pruebas de concepto, no una demostración de robustez a error de modelo. En datos reales, calibrar sensores, verificar discrepancias sistemáticas, considerar incertidumbre de modelo y repetir experimentos. Una única semilla no basta para estudiar variabilidad. Un parámetro físico puede estar sesgado pese a una buena predicción. No usar valores verdaderos sintéticos para ajustar hiperparámetros y luego presentarlos como evidencia de generalización.

## 18. Laboratorios y proyecto integrador

Abre [Laboratorio](laboratorio.ipynb) y ejecuta en orden: A fuente de Poisson y SVD; B fuerza de Duffing desde posiciones; C invariante conservativo; D difusividad por ajuste y PINN; E reconstrucción de temperatura y frontera; F condiciones iniciales de onda. Compara con soluciones exactas, revisa los supuestos de ruido y la dependencia de escala. A–C, E–F no requieren PyTorch; D tiene un bloque opcional. Las ocho figuras proceden de las celdas ejecutadas, están disponibles sin ejecutar Python. Los ensayos de Duffing se hacen en variables normalizadas. En la estimación térmica se especifican L en metros y tiempo en segundos; los valores son sintéticos, no una recomendación de material real.

Proyecto: diseña un experimento inverso de una barra térmica con difusividad y perfil inicial parcialmente desconocidos. Usa al menos dos modos y dos tiempos, con sensores que no coincidan con nodos; separa ensayos para calibración, validación y prueba. Genera datos con un modelo más fino o añade un sesgo instrumental controlado. Compara un estimador modal regularizado y una PINN (o ajuste reducido si no tienes PyTorch). Evalúa tres semillas de ruido y dos diseños de sensores. Deriva sensibilidades, inspecciona singularidades, reporta intervalos de incertidumbre y explica qué cantidad no puedes resolver. No se exige que la red gane a la referencia clásica. Entrega notebook reproducible, figuras y un informe que justifique las conclusiones; rúbrica en [Evaluación](evaluacion.md).

## 19. Formulario, glosario y errores frecuentes

| Concepto | Expresión o significado |
|---|---|
| Operador directo | $d=\mathcal H S(m)+\epsilon$ |
| Pseudoinversa | $A^\dagger=V_r\Sigma_r^{-1}U_r^T$ |
| Tikhonov | $(A^TA+\lambda L^TL)m=A^Td+\lambda L^TLm_0$ |
| Fisher local | $J^T\Gamma^{-1}J$ |
| Posterior gaussiana lineal | $C_{post}^{-1}=A^T\Gamma^{-1}A+C_0^{-1}$ |
| Residual PINN | $\mathcal F(u_\theta,m_\eta)$ |
| Invariante | $\nabla I\cdot f=0$ para sistema autónomo |
| Atenuación calor | $e^{-\alpha\mu_k t}$ |
| Atenuación Poisson | $\mu_k^{-1}$ |
| Observabilidad modal de onda | $\sin(\omega_k\Delta t)/\omega_k$ |

**Glosario.** Identificabilidad: posibilidad de distinguir objetos por las mediciones y el modelo; observabilidad: inferencia del estado desde salidas conocidas, relacionada pero no idéntica a identificar parámetros. Regularización: incorporación de estructura para estabilizar la inversión. Problema reducido: se elimina el estado usando el solver directo. Problema conjunto: estado y parámetros se optimizan a la vez. Discrepancia: diferencia entre datos y modelo. Prior: conocimiento probabilístico previo. Resolución: escala de detalle recuperable con datos y restricciones. Invariante: cantidad constante a lo largo de las soluciones. Parsimonia: preferencia por leyes con pocos términos justificados.

Errores frecuentes: confundir residual pequeño con unicidad; invertir singularidades diminutas; formar inversas explícitas; tomar ruido independiente sin comprobarlo; confundir fuerza con aceleración; forzar conservación en sistemas disipativos; seleccionar $\lambda$ usando la verdad de prueba; interpretar sensibilidad local como unicidad global; comparar coeficientes con unidades diferentes sin escalamiento; ignorar el error del modelo directo; confundir incertidumbre de medición con variabilidad de entrenamiento. Toda red requiere restricciones que correspondan al experimento, no solo una arquitectura grande.

## 20. Cierre y autoevaluación

Antes de pasar a la unidad 29, explica por qué el inverso del calor no es continuo en $L^2$, deduce el filtro singular de Tikhonov, diferencia no unicidad y mala condición, muestra por qué una única instantánea de onda no identifica ambas condiciones iniciales y justifica el diseño temporal para estimar difusividad. Demuestra la relación de Fisher con sensibilidades y explica por qué un prior fuerte puede dominar las mediciones. Resuelve los diez [Ejercicios](ejercicios.ipynb), consulta después [Soluciones](soluciones.ipynb) y realiza la [Evaluación](evaluacion.md). El material disponible no significa aprobación. La próxima clase aborda aplicaciones científicas avanzadas, combinando modelos probabilísticos, diseño experimental y sistemas de predicción física.
