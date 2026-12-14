# Clase 51 — Ecuaciones de física matemática

**IRBIS ML · Módulo V · Unidad 27 · Nivel universitario**

## 0. Ruta de aprendizaje

Tiempo sugerido: 14 horas (4 de teoría, 2 de ejercicios manuales, 5 de laboratorio, 2 de proyecto y 1 de evaluación). Requisitos: cálculo vectorial, autovalores y series de Fourier, redes neuronales, PINNs (Clase 49), mecánica Hamiltoniana y sistemas dinámicos (Clase 50). Esta clase transforma la pregunta «¿cómo evoluciona el estado de una partícula?» en «¿cómo evoluciona o se distribuye un campo en el espacio y el tiempo?». Estudiaremos seis ecuaciones, no como fórmulas aisladas, sino como problemas físicos con condiciones que determinan su solución.

Resultados: clasificar operadores, deducir modelos a partir de leyes físicas, imponer condiciones iniciales y de frontera, obtener soluciones analíticas por separación de variables, construir discretizaciones estables, formular PINNs fuertes y variacionales, cuantificar errores y conservación, y reconocer los límites de la aproximación neuronal. La fuente principal es Calin, §§7.1–7.3 y §§9.1–9.5; véase [Referencias](referencias.md) para páginas y aclaraciones. Las deducciones físicas, diferencias finitas, Crank–Nicolson y experimentos propios amplían el tratamiento del texto. Trabajaremos en SI cuando se indiquen magnitudes físicas; los experimentos computacionales son adimensionales salvo indicación explícita.

## 1. Campos, operadores y leyes locales

Un campo escalar $u: \Omega\times[0,T]\to\mathbb R$ asigna un valor a cada punto espacial y temporal. Una temperatura no es una única coordenada de estado: su perfil completo $u(\cdot,t)$ es el estado. Al discretizarlo en $N$ puntos obtenemos un vector, pero la ecuación continua tiene, en general, infinitos grados de libertad. Una red neuronal de coordenadas aproxima el campo, no necesariamente el operador que lleva condiciones iniciales arbitrarias a sus soluciones.

En coordenadas cartesianas, $\nabla u=(u_{x_1},\dots,u_{x_d})$, $\nabla\cdot\mathbf J=\sum_i\partial_{x_i}J_i$ y

$$\Delta u=\nabla\cdot\nabla u=\sum_{i=1}^d\frac{\partial^2u}{\partial x_i^2}.$$

El gradiente apunta hacia el crecimiento más rápido; la divergencia mide el flujo neto local por unidad de volumen. El laplaciano no es la magnitud del gradiente: mide la traza del Hessiano, con signo. Para una bola pequeña, el promedio esférico de un campo suave difiere de su valor central en $r^2\Delta u/(2d)+o(r^2)$: se deduce al expandir Taylor y promediar, porque $\langle n_i\rangle=0$, $\langle n_i n_j\rangle=\delta_{ij}/d$. Esto explica su relación con curvatura y equilibrio.

**Ejemplo 1.** Si $u=3x^2-2y^2+xy$, entonces $\nabla u=(6x+y,-4y+x)$, $u_{xx}=6$, $u_{yy}=-4$, $\Delta u=2$. En $(1,2)$ el gradiente es $(8,-7)$ y no es cero a pesar de que la curvatura media sea constante. En coordenadas polares, para un campo radial, $\Delta u=u_{rr}+u_r/r$ en dos dimensiones; no se puede omitir el segundo término.

## 2. Clasificación y naturaleza física

Para una EDP escalar de segundo orden en dos variables,

$$A u_{xx}+2B u_{xy}+C u_{yy}+\text{términos de menor orden}=f,$$

la parte principal corresponde a $M=\begin{pmatrix}A&B\\ B&C\end{pmatrix}$. Sus autovalores determinan la firma: $B^2-AC<0$ elíptica (definida), $=0$ parabólica en el caso típico de difusión con término temporal de primer orden, $>0$ hiperbólica. Esta prueba no se aplica sin adaptación a sistemas, ecuaciones complejas ni a ecuaciones de primer orden. La clasificación algebraica se obtiene porque $\det M=AC-B^2$ y una rotación ortogonal diagonaliza la matriz simétrica.

| Operador | Tipo | Datos típicos | Fenómeno |
|---|---|---|---|
| $\Delta u$ | Elíptico | Frontera | Equilibrio electrostático |
| $u_t-\alpha\Delta u$ | Parabólico | Inicial y frontera | Difusión irreversible |
| $u_{tt}-c^2\Delta u$ | Hiperbólico | Dos iniciales y frontera | Ondas con velocidad finita |
| $i\hbar\psi_t-\hat H\psi$ | Dispersivo | Inicial compleja y frontera | Evolución cuántica unitaria |
| $S_t+H(q,\nabla S,t)$ | Primer orden no lineal | Acción inicial | Mecánica y características |

**Ejemplo 2.** $u_{xx}+4u_{xy}+u_{yy}=0$: $A=C=1$, $B=2$; discriminante 3, autovalores 3 y −1, hiperbólica. En cambio $u_t-u_{xx}=0$ tiene matriz principal $\operatorname{diag}(-1,0)$ y describe difusión. Calin ubica Schrödinger en §9.3 junto a problemas parabólicos por la analogía formal con el calor; en tiempo real no presenta amortiguamiento parabólico. Su evolución es dispersiva y conserva norma para un Hamiltoniano autoadjunto. Esta distinción será importante en el laboratorio.

## 3. Formulación del problema y escalas

Una ecuación diferencial no especifica por sí sola una solución. En frontera $\partial\Omega$ se pueden prescribir valores (Dirichlet: $u=g$), flujo normal (Neumann: $\partial_n u=h$) o una relación (Robin: $a u+b\partial_n u=g$). Condiciones periódicas identifican lados de un dominio. En Neumann para $\Delta u=f$, el teorema de la divergencia exige $\int_\Omega f\,dx=\int_{\partial\Omega}h\,dS$; aun si se cumple, queda una constante libre en un dominio conectado. Para evolución hay que prescribir un estado inicial; la onda necesita también la velocidad inicial. Para soluciones suficientemente regulares, los datos iniciales y de frontera deben coincidir en las esquinas espacio-tiempo. Existencia, unicidad y dependencia continua de datos forman la noción de problema bien planteado (Hadamard). Los problemas inversos de la siguiente clase pueden violarla.

**Ejemplo 3.** Una barra de longitud $L=0.1$ m y difusividad $\alpha=10^{-5}$ m²/s tiene escala difusiva $t_*=L^2/\alpha=1000$ s. Si $x=L\xi$, $t=t_*\tau$, $T=T_b+\Delta T\,u$, entonces $T_t=\Delta T\,u_\tau/t_*$ y $T_{xx}=\Delta T\,u_{\xi\xi}/L^2$. La ecuación sin fuentes se convierte en $u_\tau=u_{\xi\xi}$. En el caso de ondas la escala natural es $L/c$; para Schrödinger libre es $2mL^2/\hbar$, con energía $\hbar^2/(2mL^2)$. Adimensionalizar evita sumar pérdidas con unidades incompatibles y reduce mal condicionamiento, aunque no elimina todos los problemas de optimización.

## 4. Laplace y Poisson: de Maxwell al potencial

En electrostática, $\nabla\times\mathbf E=0$ y $\nabla\cdot\mathbf E=\rho_e/\epsilon$ para permitividad constante. Localmente (y globalmente en un dominio simplemente conexo), $\mathbf E=-\nabla V$; sustituyendo:

$$-\Delta V=\frac{\rho_e}{\epsilon}.$$

$V$ se mide en voltios, $\rho_e$ en C/m³ y $\epsilon$ en F/m; ambos lados tienen unidades V/m². En ausencia de carga queda $\Delta V=0$. Con permitividad variable la ecuación correcta es $-\nabla\cdot(\epsilon\nabla V)=\rho_e$, no simplemente $-\epsilon\Delta V=\rho_e$. En conducción térmica estacionaria se obtiene análogamente $-k\Delta T=Q$ con fuente volumétrica $Q$. La convención de Calin es $\Delta u=f$; usaremos $-\Delta u=s$ con $s=-f$.

**Ejemplo 4.** Entre placas en $x=0$ y $x=L=0.02$ m, con potenciales 0 y 10 V, sin carga, $V''=0$. Integramos dos veces: $V=Ax+B$, $B=0$, $A=500$ V/m. Así $V(0.005)=2.5$ V y $E_x=-500$ V/m. Un campo eléctrico constante no implica potencial constante.

**Ejemplo 5.** Para $-u''=2$ en $(0,1)$ con extremos cero: $u'=-2x+C_1$, $u=-x^2+C_1x+C_2$. Las condiciones dan $C_2=0$, $C_1=1$. Por tanto $u=x(1-x)$, máximo $1/4$ en $x=1/2$. Con fuente positiva aparece una concavidad negativa. Si ambos extremos cambian a $a,b$, añadimos el término armónico $a+(b-a)x$ por linealidad.

![Campo armónico y campo de Poisson en el cuadrado](figuras/01-elipticas.png)

## 5. Unicidad, funciones de Green y formulación débil

Para dos soluciones de Poisson con misma fuente y frontera Dirichlet, su diferencia $w$ satisface $\Delta w=0$, $w|_{\partial\Omega}=0$. Multiplicamos por $w$ e integramos:

$$0=\int_\Omega w\Delta w=\int_{\partial\Omega} w\partial_nw-\int_\Omega|\nabla w|^2=-\int_\Omega|\nabla w|^2.$$

Por tanto $w$ es constante (dominio conectado) y la frontera obliga $w=0$. Este argumento establece unicidad, no existencia; se requieren hipótesis de regularidad apropiadas. En forma débil, para $-\Delta u=s$ con Dirichlet homogénea, buscamos $u\in H_0^1(\Omega)$ tal que $\int\nabla u\cdot\nabla v=\int sv$ para todo $v\in H_0^1$. Aquí las derivadas son débiles y solo de primer orden. La coercividad se obtiene por Poincaré en dominios acotados adecuados.

El Green de Dirichlet para $-\Delta$ satisface $-\Delta_xG(x,y)=\delta_y(x)$ y frontera cero. Para fuente y frontera homogénea, $u(x)=\int G(x,y)s(y)\,dy$. Para frontera $g$, se añade la extensión armónica; en dominios suaves se expresa como $-\int_{\partial\Omega}g(y)\partial_{n_y}G(x,y)dS_y$. Una carga puntual puede introducir singularidades: no es razonable exigir un residual fuerte clásico en su posición.

**Ejemplo 6.** En $(0,1)$, $G(x,y)=\min(x,y)[1-\max(x,y)]$. Es lineal en cada lado de $x=y$, continua y su pendiente salta −1. Integrando con $s=2$, $u=2[(1-x)x^2/2+x(1-x)^2/2]=x(1-x)$. La solución depende de fuentes en todo el dominio, coherente con un problema de equilibrio.

## 6. Energía de Dirichlet y método variacional neuronal

La formulación débil es la condición estacionaria de

$$J[u]=\int_\Omega\left(\frac12|\nabla u|^2-su\right)dx.$$

Tomamos $u+\varepsilon v$, con $v=0$ en frontera. Expandimos $|\nabla u+\varepsilon\nabla v|^2$, derivamos en cero y aplicamos integración por partes:

$$\delta J=\int(\nabla u\cdot\nabla v-sv)=\int(-\Delta u-s)v.$$

Por arbitrariedad de $v$, $-\Delta u=s$. La segunda variación es $\int|\nabla v|^2\ge0$. En la convención $\Delta u=f$, el término correcto es **$+fu$**. En Calin §9.1.1, p. 292 (PDF 311), el funcional escrito con $-fv$ corresponde a $-\Delta v=f$, no a la ecuación $\Delta v=f$ que lo precede. Aquí se explicita y corrige esa discrepancia en nuestra convención. Una PINN fuerte minimiza el cuadrado de $-\Delta u_\theta-s$; el método variacional minimiza $J[u_\theta]$, utilizando primeras derivadas y cuadratura espacial. Son formulaciones distintas; el valor de $J$ puede ser negativo y no se interpreta como MSE. Para Dirichlet no homogénea se utiliza una extensión $g_e$ y $u_\theta=g_e+bN_\theta$, con $b=0$ en frontera. Penalizar frontera en vez de imponerla exactamente modifica el problema de minimización y no garantiza que se cumpla.

**Ejemplo 7.** Con $s=2$, $u_a=a x(1-x)$, $\int_0^1(1-2x)^2 dx=1/3$ y $\int_0^1x(1-x)dx=1/6$. Entonces $J(a)=a^2/6-a/3$, $J'= (a-1)/3$, $J''=1/3>0$. El mínimo es $a=1$, $J=-1/6$. El residual fuerte vale $2a-2$ y también tiene mínimo en $a=1$. Este ejemplo explica la idea del método Ritz; un espacio de prueba más rico no elimina la necesidad de cuadratura y validación.

## 7. Diferencias finitas para Poisson

Expandimos Taylor alrededor de $x_i$:

$$u(x_i\pm h)=u_i\pm hu'_i+\frac{h^2}{2}u''_i\pm\frac{h^3}{6}u'''_i+\frac{h^4}{24}u^{(4)}_i+O(h^5).$$

Sumando, $D_{xx}u_i=(u_{i-1}-2u_i+u_{i+1})/h^2=u''_i+O(h^2)$ para funciones suficientemente suaves. En 2D se suma la misma fórmula en $y$, dando el stencil de cinco puntos. Para $-\Delta$ la diagonal vale $4/h^2$ y las conexiones interiores −$1/h^2$. Los valores prescritos de frontera se trasladan al lado derecho. En una malla cuadrada con Dirichlet homogénea, la matriz es simétrica definida positiva. No se construye una matriz densa para grandes mallas; se emplea representación dispersa y, cuando conviene, métodos iterativos/precondicionados.

**Ejemplo 8.** En 1D con $h=1/4$, fuente 2 y tres incógnitas, el sistema $\begin{pmatrix}2&-1&0\\-1&2&-1\\0&-1&2\end{pmatrix}U=(1/8,1/8,1/8)^T$ da $U=(3/16,1/4,3/16)^T$. Coincide exactamente en los nodos porque la segunda diferencia reproduce una cuadrática. Para medir orden usaremos $u=\sin(\pi x)\sin(\pi y)$, $s=2\pi^2u$, donde sí hay error de truncamiento. En una malla refinada por 2 esperamos que el error caiga aproximadamente por 4 en régimen asintótico. Esto se comprueba, no se presupone a partir del orden formal.

![Refinamiento de malla y error elíptico](figuras/02-convergencia.png)

## 8. Ecuación del calor: conservación y Fourier

La conservación de energía térmica en un volumen fijo, sin convección ni trabajo, da $\rho c_p T_t=-\nabla\cdot\mathbf j+Q$. Usamos la ley de Fourier $\mathbf j=-k\nabla T$ (flujo W/m²). Con $k,\rho,c_p$ constantes, $\alpha=k/(\rho c_p)>0$:

$$T_t=\alpha\Delta T+Q/(\rho c_p).$$

$\rho c_p$ tiene unidades J/(m³ K); $\alpha$ m²/s. El signo negativo de la ley constitutiva hace que el calor vaya hacia regiones más frías. En una barra aislada lateralmente, con extremos mantenidos a $T_b$, usamos $u=T-T_b$, $u(0,t)=u(L,t)=0$. Un estado estacionario sin fuentes satisface Laplace. Si los extremos son aislantes, $\partial_n u=0$ y la integral de temperatura (para calor específico constante) se conserva. Para extremos a temperatura fija existe intercambio con el entorno.

**Ejemplo 9.** Para $k=200$ W/(m K), $\rho=2700$ kg/m³ y $c_p=900$ J/(kg K), $\alpha=8.23\times10^{-5}$ m²/s. Si $\partial_x T=100$ K/m, $j_x=-2\times10^4$ W/m². No debe confundirse conductividad $k$ con difusividad $\alpha$.

## 9. Separación de variables, modos y disipación

Para $u_t=\alpha u_{xx}$ con frontera homogénea, sustituimos $u=X(x)A(t)$:

$$\frac{A'}{\alpha A}=\frac{X''}{X}=-\lambda.$$

Las condiciones $X(0)=X(L)=0$ descartan $\lambda\le0$ salvo solución trivial. Para $\lambda>0$, $X=B\sin(\sqrt\lambda x)+C\cos(\sqrt\lambda x)$, $C=0$, $\sqrt\lambda L=n\pi$. Por tanto $A=e^{-\alpha(n\pi/L)^2t}$, y por ortogonalidad de senos,

$$u(x,t)=\sum_{n=1}^\infty b_n\sin(n\pi x/L)e^{-\alpha(n\pi/L)^2t},\qquad b_n=\frac2L\int_0^L u_0(x)\sin(n\pi x/L)dx.$$

La ortogonalidad se obtiene de $2\sin a\sin b=\cos(a-b)-\cos(a+b)$. Modos de frecuencia espacial grande decaen más rápido. Multiplicando la EDP por $u$, integrando y anulando el término de frontera, obtenemos $d(\int u^2/2)/dt=-\alpha\int u_x^2\le0$. Esta es una norma cuadrática (no la energía térmica total). En un dominio ilimitado el núcleo de calor $G=(4\pi\alpha t)^{-d/2}\exp[-|x|^2/(4\alpha t)]$ proporciona la solución por convolución; tiene soporte global para $t>0$, idealización de propagación instantánea.

**Ejemplo 10.** Si $u_0=10\sin(\pi x/L)+4\sin(3\pi x/L)$ K, $L=0.1$ m y $\alpha=10^{-5}$ m²/s, a $t=100$ s el modo 1 tiene amplitud $10e^{-0.1\pi^2}\approx3.73$ K; el modo 3, $4e^{-0.9\pi^2}\approx0.000555$ K. La difusión borra detalles finos; invertir el tiempo amplifica su ruido de forma exponencial.

![Difusión: modos y mapa espacio-tiempo](figuras/03-calor.png)

## 10. Integración del calor y estabilidad CFL

La diferencia hacia adelante en tiempo y centrada en espacio da

$$U_i^{n+1}=U_i^n+r(U_{i-1}^n-2U_i^n+U_{i+1}^n),\qquad r=\alpha\Delta t/h^2.$$

Insertamos $U_i^n=g^ne^{\mathrm i\kappa ih}$ y obtenemos $g=1-4r\sin^2(\kappa h/2)$. Exigir $|g|\le1$ para toda frecuencia da $0\le r\le1/2$ en 1D (en $d$ dimensiones con paso uniforme, $r\le1/(2d)$). El método es de primer orden temporal y segundo espacial. Estabilidad no significa precisión. Euler implícito satisface $(I-\alpha\Delta t D_{xx})U^{n+1}=U^n$, con factor $1/[1+4r\sin^2(\kappa h/2)]$. Crank–Nicolson promedia ambos lados y tiene segundo orden temporal: puede oscilar en altas frecuencias para pasos muy grandes aunque sea estable en norma.

**Ejemplo 11.** Para $h=0.01$ m, $\alpha=10^{-5}$ m²/s, el paso máximo explícito es 5 s. Con $\Delta t=8$ s, $r=0.8$, la frecuencia de Nyquist tiene $g=-2.2$; una perturbación alternante crece en lugar de decaer. Un residual neural bajo no equivale a una prueba de estabilidad temporal; el modelo de coordenadas no utiliza esta recurrencia pero puede presentar otros errores.

![Amplificación estable e inestable del esquema explícito](figuras/04-estabilidad.png)

## 11. Ecuación de onda: fuerza y tensión

Para una cuerda de densidad lineal $\mu$ (kg/m) y tensión constante $\mathcal T$ (N), tomamos un segmento $dx$ con pendiente pequeña. La fuerza transversal neta es $\mathcal T[u_x(x+dx)-u_x(x)]\approx\mathcal T u_{xx}dx$. La segunda ley de Newton da $\mu dx\,u_{tt}=\mathcal T u_{xx}dx+F dx$:

$$u_{tt}=c^2u_{xx}+F/\mu,\qquad c=\sqrt{\mathcal T/\mu}.$$

En acústica lineal homogénea, el campo puede ser la perturbación de presión y $c$ la velocidad del sonido. El modelo de cuerda supone pequeñas pendientes y desplazamientos; una cuerda no lineal, dispersiva o amortiguada requiere otros términos. En la recta sin fuentes, definimos $\xi=x-ct$, $\eta=x+ct$. Por regla de la cadena, $u_{tt}-c^2u_{xx}=-4c^2u_{\xi\eta}=0$, de modo que $u=F_1(\xi)+F_2(\eta)$. Imponiendo $u_0$ y $v_0$ obtenemos d'Alembert:

$$u(x,t)=\frac{u_0(x-ct)+u_0(x+ct)}2+\frac1{2c}\int_{x-ct}^{x+ct}v_0(s)ds.$$

Con una fuente $f(x,t)$ de aceleración se suma $\frac1{2c}\int_0^t\int_{x-c(t-s)}^{x+c(t-s)}f(y,s)dy\,ds$. A diferencia del calor, solo influyen los datos dentro del cono de dependencia.

**Ejemplo 12.** $u_0=e^{-x^2}$, $v_0=0$, $c=2$ en unidades consistentes: en $x=0,t=1$ resulta $u=e^{-4}\approx0.0183$. La perturbación se divide en dos pulsos que viajan en sentidos opuestos. Si $\mathcal T=40$ N y $\mu=0.01$ kg/m, $c\approx63.25$ m/s.

## 12. Onda estacionaria, energía y discretización

Con extremos fijos, los autovalores espaciales son $(n\pi/L)^2$ y la amplitud modal satisface $A_n''+\omega_n^2 A_n=0$, $\omega_n=cn\pi/L$. Para condiciones $u_0$ y $v_0$,

$$u=\sum_n\sin(n\pi x/L)[a_n\cos\omega_nt+(b_n/\omega_n)\sin\omega_nt],$$

donde $a_n,b_n$ son coeficientes seno de desplazamiento y velocidad. La energía mecánica $E=\frac12\int_0^L(\mu u_t^2+\mathcal T u_x^2)dx$ se conserva sin fuentes con extremos fijos. Derivando e integrando por partes, $dE/dt=\mathcal T[u_tu_x]_0^L+\int Fu_t dx$. El flujo de frontera desaparece si $u_t=0$. El esquema centrado temporal es

$$U_i^{n+1}=2U_i^n-U_i^{n-1}+\nu^2(U_{i-1}^n-2U_i^n+U_{i+1}^n),\quad \nu=c\Delta t/h.$$

Por Taylor, $U^1=U^0+\Delta t V^0+\nu^2\delta_{xx}U^0/2$ sin fuente, usando aquí $\delta_{xx}$ como segunda diferencia sin dividir por $h^2$. La relación de dispersión discreta es $\sin^2(\omega_h\Delta t/2)=\nu^2\sin^2(\kappa h/2)$; estabilidad usual $\nu\le1$ en 1D. Aun estable, la velocidad de fase numérica puede diferir de $c$ y alterar tiempos de llegada. El laboratorio calcula energía aproximada con derivadas discretas; no se exige conservación exacta de esa cuadratura diagnóstica.

**Ejemplo 13.** Con $L=1$ m, $c=2$ m/s, $u_0=0.01\sin(\pi x/L)$ m y velocidad inicial nula, $f_1=c/(2L)=1$ Hz. En $x=0.5,t=0.25$ s el desplazamiento es cero, la velocidad es $-0.02\pi$ m/s. Toda la energía instantánea está en el término cinético para este modo.

![Onda estacionaria y energía](figuras/05-onda.png)

## 13. Schrödinger: amplitud compleja y corriente de probabilidad

Para una partícula no relativista, sin espín, con potencial real $V$ independiente del tiempo,

$$i\hbar\partial_t\psi=-\frac{\hbar^2}{2m}\Delta\psi+V\psi=\hat H\psi.$$

La ecuación es un postulado de la mecánica cuántica no relativista; no se deduce clásicamente de Newton. $|\psi|^2$ es densidad de probabilidad, no energía ni amplitud de una onda mecánica; en 1D tiene unidades m⁻¹ para estado normalizado. Multiplicando por $\psi^*$, restando la ecuación conjugada y usando la regla del producto,

$$\partial_t|\psi|^2+\nabla\cdot\mathbf j=0,\qquad \mathbf j=\frac{\hbar}{m}\operatorname{Im}(\psi^*\nabla\psi).$$

La integral de $|\psi|^2$ se conserva si el flujo neto de frontera es nulo (o con decaimiento suficiente en infinito). Equivalentemente, $d\langle\psi,\psi\rangle/dt=0$ para $\hat H$ autoadjunto. La energía esperada se conserva para un Hamiltoniano independiente de tiempo. La fase global no altera observables, pero las fases relativas controlan interferencias.

**Ejemplo 14.** En una caja infinita de longitud $L$, $V=0$ dentro y $\psi=0$ en los extremos. Al separar $\psi=\phi(x)e^{-iEt/\hbar}$, $-\hbar^2\phi''/(2m)=E\phi$. Los niveles son $E_n=\hbar^2 n^2\pi^2/(2mL^2)$ y $\phi_n=\sqrt{2/L}\sin(n\pi x/L)$. Para un electrón y $L=1$ nm, $E_1\approx6.02\times10^{-20}$ J (0.376 eV). La densidad de un autoestado no cambia; la superposición $(\phi_1e^{-iE_1t/\hbar}+\phi_2e^{-iE_2t/\hbar})/\sqrt2$ tiene término cruzado $\phi_1\phi_2\cos[(E_2-E_1)t/\hbar]$ y densidad temporalmente variable.

## 14. Schrödinger numérica y PINN compleja

Para $\psi=a+ib$, con $\beta=\hbar^2/(2m)$, las ecuaciones reales son

$$\hbar a_t+\beta\Delta b-Vb=0,\qquad -\hbar b_t+\beta\Delta a-Va=0.$$

Una red de dos salidas puede aproximar $a,b$. La pérdida de física es la suma de cuadrados de ambos residuos, más condiciones iniciales y de frontera; se puede añadir una penalización de norma $[\int(a^2+b^2)-1]^2$. La integral requiere pesos de cuadratura con unidades correctas (no un promedio simple si el dominio tiene longitud distinta de uno). Imponer norma sola no determina fase ni solución. En unidades adimensionales usamos $i\psi_t=H_h\psi$, $H_h=-D_{xx}+V$. Euler explícito tiene factor $1-i\Delta t E$ de módulo mayor que uno si $E\ne0$. Crank–Nicolson:

$$(I+i\Delta t H_h/2)\psi^{n+1}=(I-i\Delta t H_h/2)\psi^n.$$

En la base ortonormal de autovectores de $H_h=H_h^*$, cada factor es $(1-i\Delta t E/2)/(1+i\Delta t E/2)$, de módulo uno; por tanto el propagador es unitario discreto. Aun así introduce error de fase. El laboratorio usa superposición de dos modos y compara densidad, norma y error de función de onda compleja, no solo la norma.

![Interferencia cuántica y conservación de norma](figuras/06-schrodinger.png)

## 15. Hamilton–Jacobi: acción y características

Sea $L(q,\dot q,t)$ un lagrangiano regular, $p=\partial L/\partial\dot q$ y $H=p\cdot\dot q-L$. Consideramos una trayectoria estacionaria de la acción $S=\int_{t_0}^t L\,ds$ desde un punto inicial fijo, localmente antes de caústicas. Al variar los extremos, los términos interiores desaparecen por Euler–Lagrange. La variación en el extremo móvil es $\delta S=p\cdot\delta q-H\delta t$ (el desplazamiento de la trayectoria a tiempo fijo es $\delta q-\dot q\delta t$). Identificamos $p=\nabla_q S$ y $S_t=-H$, de donde

$$S_t+H(q,\nabla_q S,t)=0.$$

La acción tiene unidades J·s, su derivada espacial momento y su derivada temporal energía. Si $H$ es autónomo, $S=W(q)-Et$ da $H(q,\nabla W)=E$. No toda solución es una acción de dos extremos; el problema de Cauchy prescribe $S(q,0)=S_0(q)$. Para partícula libre con $H=p^2/(2m)$, $S(q,t)=p_0q-p_0^2t/(2m)$ satisface la ecuación y tiene dato inicial $p_0q$. Para un extremo inicial fijo, $S=m(q-q_0)^2/(2t)$ para $t>0$; no es un dato inicial regular en todos los puntos al tomar $t\to0$.

**Ejemplo 15.** Para $m=2$ kg, $q-q_0=3$ m, $t=2$ s, la acción de dos extremos vale 4.5 J·s, $p=m(q-q_0)/t=3$ kg·m/s y $H=p^2/(2m)=2.25$ J. Derivando a $q$ fijo, $S_t=-2.25$ J y se verifica el residual cero. El hecho de que $S(q_0,t)=0$ para esta partícula libre no es una condición inicial general aplicable a cualquier potencial.

## 16. Método de características y singularidades

Para una solución suave de $S_t+H(q,\nabla S,t)=0$, ponemos $p=\nabla S$. Derivamos respecto a $q$: $p_t+H_q+(D_qp)^TH_p=0$. El Hessiano es simétrico; sobre $\dot q=H_p$ se tiene $\dot p=p_t+D_qp\dot q=-H_q$. Además $\dot S=S_t+p\cdot\dot q=p\cdot H_p-H$. Se recuperan las ecuaciones de Hamilton de la Clase 50. Para la ecuación eikonal $|\nabla W|=n(q)$ (por ejemplo, tiempo de viaje con $n=1/c$), características se relacionan con rayos; las soluciones pueden no ser suaves al cruzarse. En HJ no lineal, soluciones débiles de viscosidad y criterios de selección pueden ser necesarios; una PINN con tanh no garantiza seleccionar esa solución.

**Ejemplo 16.** Con $H=p^2/2$, $S_0(q)=a q^2/2$ y $a>0$ (unidades adimensionales), probamos $S=A(t)q^2/2$. Entonces $A'+A^2=0$, $A=a/(1+at)$, y las características $q=q_i(1+at)$ nunca se cruzan para $t\ge0$. Si $a<0$, el denominador se anula en $t=-1/a$ y la solución clásica se rompe; esto ilustra por qué no extrapolar sin examinar regularidad. En el laboratorio usamos $a=1$ y verificamos $S$ y $p$ mediante características y diferencias centrales, además de formular un residual neuronal.

![Acción y características de Hamilton–Jacobi](figuras/07-hamilton-jacobi.png)

## 17. PINNs: diseño, residuos, errores y comparación

Sea $\mathcal N[u]=s$ y $\mathcal B[u]=g$. Una aproximación $u_\theta$ entrenada mediante colocación usa

$$\mathcal L=\lambda_r\frac1{N_r}\sum_j|\mathcal N[u_\theta]\,(z_j)-s(z_j)|^2+\lambda_b\frac1{N_b}\sum_j|\mathcal B[u_\theta]-g|^2+\lambda_i\mathcal L_i.$$

Para Dirichlet homogénea en el cuadrado $b=x(1-x)y(1-y)$; para calor en $(0,1)$ con inicial compatible $u_0$, $u_\theta=u_0(x)+t x(1-x)N_\theta(x,t)$; para onda con velocidad inicial $v_0$, $u_\theta=u_0+t v_0+t^2x(1-x)N_\theta$, siempre que los datos iniciales se anulen en ambos extremos. Las derivadas de $t^2$ en $t=0$ garantizan velocidad inicial. Para Schrödinger, un ansatz análogo al calor se aplica a partes real e imaginaria; HJ con acción inicial regular admite $S_\theta=S_0+tN_\theta$. Estas construcciones incorporan solo condiciones conocidas, no soluciones exactas interiores. Para ecuaciones con derivadas segundas evitamos ReLU como activación principal: su segunda derivada clásica es cero casi en todas partes y no es suave en los quiebres. Tanh permite autodiferenciación sucesiva, pero puede saturarse y representar mal frecuencias altas. En PyTorch se usa `create_graph=True` para derivar el residual respecto a los pesos; evaluar residuos requiere gradientes incluso en prueba.

La norma relativa $e_2=\|u_\theta-u_*\|_2/\|u_*\|_2$ en cuadratura independiente, el máximo absoluto, el residual en puntos no entrenados y los errores de invariantes aportan información diferente. Para Poisson con frontera exacta, si $e=u_\theta-u_*$, $-\Delta e=r$, multiplicamos por $e$: $\|\nabla e\|_2^2=\int re\le\|r\|_2 C_P\|\nabla e\|_2$. Así $\|e\|_2\le C_P^2\|r\|_2$. Este control supone residual continuo en norma y condiciones exactas; un promedio en puntos de entrenamiento no es esa norma. Para otros operadores la estabilidad y la norma adecuada cambian. Una malla de validación se usa para elegir modelos, y la prueba final debe reservarse. No se debe ajustar hiperparámetros después de observar el conjunto de prueba y presentarlo como independiente.

Compararemos dos PINNs (Poisson y calor) con soluciones exactas y esquemas numéricos; los bloques de onda, Schrödinger y HJ implementan referencias clásicas reproducibles, y sus PINNs quedan como ampliaciones de práctica. No se reclama superioridad neuronal: en un problema directo simple, un solver clásico suele ser más económico y preciso. Las PINNs pueden ser útiles al combinar observaciones dispersas, restricciones y geometrías complejas; su entrenamiento puede ser difícil, particularmente con alta frecuencia, capas límite o problemas rígidos. Un modelo entrenado para una única fuente o condición inicial no aprende automáticamente un operador solución general.

![Entrenamiento y comparación independiente de PINNs](figuras/08-pinn.png)

## 18. Laboratorio y proyecto integrador

Abre [Laboratorio](laboratorio.ipynb). Seis bloques: A (Laplace/Poisson, matriz dispersa, convergencia); B (calor y estabilidad); C (onda y energía); D (Schrödinger complejo y norma); E (HJ y características); F (PINNs y comparación). Los primeros cinco usan NumPy/SciPy/Matplotlib; F usa PyTorch CPU opcional, doble precisión y semilla fija. Las figuras se exportan y pueden consultarse sin ejecutar. No se necesitan datos externos. Los métodos de discretización son implementaciones propias, no transcripciones de código Keras. La máquina y los hiperparámetros influyen en el tiempo y los resultados; no se deben convertir los tiempos de una sola ejecución en un ranking universal.

Proyecto: considera una barra térmica con $u_0=\sin(\pi x)+0.3\sin(3\pi x)$ y difusividad conocida. Deduce la referencia modal; compara FTCS estable y una PINN con frontera/inicial embebidas. Usa tres resoluciones, tres semillas, una malla independiente de prueba y al menos dos tiempos. Reporta error relativo, error máximo, residual (para PINN), coste de entrenamiento y de inferencia por separado, y monotonicidad aproximada de $\int u^2dx$. Explora el error al extrapolar en tiempo y la dificultad de representar el modo 3. No entrenes con la solución analítica en los puntos de prueba; úsala como referencia. Si no dispones de PyTorch, realiza el análisis clásico y describe explícitamente la parte neuronal pendiente. Entrega un notebook reproducible y un informe breve con hipótesis y limitaciones.

## 19. Formulario, glosario y errores frecuentes

| Concepto | Fórmula o significado |
|---|---|
| Laplaciano | $\Delta u=\sum_i u_{x_ix_i}$ |
| Poisson | $-\Delta u=s$; $J=\int(|\nabla u|^2/2-su)$ |
| Calor | $u_t=\alpha\Delta u$; $r=\alpha\Delta t/h^2\le1/2$ en 1D |
| Onda | $u_{tt}=c^2\Delta u$; $\nu=c\Delta t/h\le1$ en 1D |
| Schrödinger | $i\hbar\psi_t=\hat H\psi$; $\int|\psi|^2=1$ |
| Hamilton–Jacobi | $S_t+H(q,\nabla S,t)=0$; $p=\nabla S$ |
| Colocación | Puntos donde se evalúa el residual diferencial |
| Ansatz | Forma funcional escogida para incorporar estructura |
| Residual | Diferencia entre ambos lados de la ecuación aplicada al campo aproximado |
| Consistencia | El operador discreto aproxima al continuo al refinar |
| Estabilidad | Control de crecimiento de perturbaciones bajo el esquema |
| Convergencia | Aproximación tiende a la solución bajo refinamiento apropiado |
| Condición CFL | Restricción entre escalas temporales y espaciales de ciertos esquemas |
| Caústica | Región donde una descripción clásica por características puede volverse multivaluada |
| Unitariedad | Conservación del producto interno en evolución cuántica |

Errores frecuentes: cambiar el signo de la fuente sin cambiar el funcional; confundir energía térmica con norma cuadrática; imponer una sola condición inicial en la onda; aplicar CFL del calor a la onda; tratar Schrödinger como difusión real; entrenar redes no suaves con segundas derivadas; omitir la escala espacial de una cuadratura; confundir pérdida de entrenamiento con error de solución; ignorar compatibilidad de datos; medir el tiempo de inferencia PINN contra todo el solver sin informar entrenamiento. En ecuaciones con singularidades no basta aumentar el número de puntos uniformes: la regularidad del modelo y la formulación débil importan.

## 20. Cierre y autoevaluación

Explica por qué Laplace representa equilibrio, calor pierde modos, onda conserva energía y Schrödinger conserva norma. Deriva el signo de Poisson desde Maxwell y desde la variación de energía. Reconstruye la restricción explícita del calor y la de onda; distingue estabilidad de dispersión. Demuestra la ecuación HJ mediante variación de extremos y explica la singularidad de la acción de dos puntos. Formula una PINN con condiciones duras para cada ecuación y justifica sus diagnósticos. Resuelve primero los diez [Ejercicios](ejercicios.ipynb), consulta luego [Soluciones](soluciones.ipynb) y realiza la [Evaluación](evaluacion.md). La siguiente clase aborda problemas inversos: pasar de predecir un campo con leyes conocidas a inferir parámetros, fuentes o condiciones desconocidas desde observaciones.
