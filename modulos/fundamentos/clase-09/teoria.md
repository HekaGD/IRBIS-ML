# Clase 09 · Cálculo diferencial y vectorial

**Módulo I · Unidad 4: Cálculo y optimización · Nivel universitario · 12–14 horas sugeridas.**

## 0. Ruta de aprendizaje

En la unidad anterior estudiamos transformaciones lineales, bases, normas, autovalores y SVD. Ahora damos un paso decisivo: una función no lineal puede parecer lineal si la observamos suficientemente cerca de un punto. El cálculo diferencial estudia esa aproximación y permite cuantificar su error. En física lo usamos para deducir velocidades, fuerzas, estabilidad y sensibilidad de mediciones; en aprendizaje automático, para determinar cómo cambia una predicción o una función de pérdida cuando variamos sus parámetros.

El objetivo de esta clase es que puedas reconstruir las ecuaciones a partir de sus definiciones, identificar las hipótesis de un teorema y comprobar una derivada con lápiz, Python y un experimento. Reserva tres horas para las secciones 1–8, tres para 9–15, tres o cuatro para las aplicaciones y laboratorios, y tres para ejercicios y evaluación. No avances solamente porque el código se ejecuta: debes poder explicar el significado y las unidades de sus resultados. Repasa las clases 05–08 si no recuerdas productos internos, normas o formas cuadráticas.

Fuente central: Deisenroth, Faisal y Ong, *Mathematics for Machine Learning*, capítulo 5, §§5.1–5.3 y 5.7–5.8. Complementos: Zhang et al., §2.4 y Prince, §7.2. La convención del libro de Deisenroth para la derivada de una función escalar es un vector fila; adoptaremos el gradiente columna, con $Df=\nabla f^T$. No hay contradicción matemática: cambia únicamente la representación. Los ejemplos de mecánica, electromagnetismo, propagación de incertidumbre y pruebas numéricas son desarrollos didácticos propios. Consulta las [referencias](referencias.md).

## 1. Funciones y sensibilidad física

Sea $f:D\subseteq\mathbb R^n\to\mathbb R^m$. La entrada es $x=(x_1,\dots,x_n)^T$ y la salida tiene $m$ componentes. Si $n=m=1$, tenemos una función escalar de una variable. Si $m=1$ y $n>1$, se trata de un campo escalar; si $m>1$, hablamos de función vectorial y, cuando el dominio y codominio son espacios físicos apropiados, de campo vectorial. Por ejemplo, la temperatura $T(x,y,z)$ asigna un número a cada posición, mientras que la velocidad de un fluido $v(x,y,z)$ asigna tres componentes.

Una cuestión experimental es la sensibilidad: si la medición $x$ cambia ligeramente, ¿cuánto cambia $f(x)$? No basta conocer $f(x)$ en un único punto. Necesitamos comparar la salida en puntos cercanos. Considera un sensor de presión con calibración $p(V)=aV+bV^2$. Una perturbación de tensión $\Delta V$ produce exactamente

$$\Delta p=(a+2bV)\Delta V+b(\Delta V)^2.$$

El coeficiente $a+2bV$ depende del punto de operación. El término cuadrático es despreciable solo en un régimen que depende de $b$ y del tamaño de la perturbación. Si $a+2bV=0$, el término de primer orden desaparece y el cuadrático pasa a ser dominante. Esta observación explica por qué un gradiente nulo no implica que una función sea constante.

Las derivadas tienen unidades. Si $p$ se mide en Pa y $V$ en voltios, $dp/dV$ tiene unidades Pa/V. En Machine Learning a menudo las variables son adimensionales después de un escalamiento; las derivadas respecto a esas variables escaladas no deben confundirse con las sensibilidades físicas originales.

## 2. Límites y continuidad

Definimos $\lim_{x\to a}f(x)=L$ si para todo $\epsilon>0$ existe $\delta>0$ tal que $0<\|x-a\|<\delta$ (con $x$ en el dominio) implica $\|f(x)-L\|<\epsilon$. No estamos imponiendo que el valor $f(a)$ exista. La función es continua en $a$ si $f(a)$ está definida y el límite coincide con ese valor. La definición es local; la continuidad en un punto no implica continuidad en todos los demás.

**Ejemplo resuelto 1.** Demostremos que $f(x)=x^2$ es continua en $a=3$. Observamos $|x^2-9|=|x-3||x+3|$. Si $|x-3|<1$, entonces $2<x<4$ y $|x+3|<7$. Para cualquier tolerancia $\epsilon>0$, elegimos $\delta=\min(1,\epsilon/7)$. Si $0<|x-3|<\delta$, se sigue $|x^2-9|<7\delta\le\epsilon$. Es una demostración: hemos construido una distancia de entrada que garantiza cualquier precisión de salida solicitada.

En varias dimensiones el límite debe ser el mismo por todos los caminos. Por ejemplo, $g(x,y)=xy/(x^2+y^2)$, definido fuera del origen, vale cero sobre los ejes pero vale $1/2$ a lo largo de $y=x$. Por tanto no existe el límite en $(0,0)$. Comprobar diez trayectorias que coinciden no demuestra existencia; encontrar dos que difieren sí demuestra inexistencia. Para demostrar existencia se necesitan cotas uniformes, por ejemplo $|xy|\le(x^2+y^2)/2$ por $(|x|-|y|)^2\ge0$.

Las discontinuidades aparecen en modelos físicos idealizados: un escalón de voltaje instantáneo, un choque o un cambio abrupto de régimen. El modelo puede ser útil lejos del salto, pero la derivada ordinaria en ese punto no existe. No debemos forzar una expresión suave sin explicar qué fenómeno estamos aproximando.

## 3. Derivada escalar y recta tangente

La derivada de $f$ en $a$, punto interior del dominio, es

$$f'(a)=\lim_{h\to0}\frac{f(a+h)-f(a)}h.$$

El cociente es la pendiente secante; el límite bilateral, si existe finito, es la pendiente tangente. En un extremo del dominio puede definirse una derivada unilateral, pero no confundirla con la derivada bilateral. La notación $dy/dx$ representa esa tasa; no es una fracción arbitraria de números infinitesimales.

**Ejemplo resuelto 2.** Derivemos $s(t)=s_0+v_0t+\frac12at^2$. Restamos:

$$s(t+h)-s(t)=v_0h+\tfrac12a(2th+h^2).$$

Al dividir por $h\ne0$ resulta $v_0+at+ah/2$. Haciendo tender $h$ a cero, $v(t)=v_0+at$. Derivando nuevamente obtenemos la aceleración $a$. Si $v_0=2\,\mathrm{m/s}$, $a=3\,\mathrm{m/s^2}$ y $t=4\,\mathrm s$, la pendiente instantánea es $14\,\mathrm{m/s}$. La velocidad media en los siguientes $0.2\,\mathrm s$ será $14.3\,\mathrm{m/s}$. No son iguales, aunque convergen cuando el intervalo tiende a cero.

Para una función diferenciable escalar existe una aproximación $f(a+h)=f(a)+f'(a)h+r(h)$, donde $r(h)/h\to0$. Esta formulación expresa con precisión la idea de tangente. De ella se deduce que diferenciabilidad implica continuidad: los términos $f'(a)h$ y $r(h)$ tienden a cero. La recíproca es falsa; $|x|$ es continua en cero y sus cocientes derecho e izquierdo valen $1$ y $-1$. En redes neuronales aparece la misma situación para ReLU en cero; cualquier convención de un programa en ese punto no hace existir la derivada clásica.

## 4. Reglas de derivación y teorema del valor medio

Para funciones diferenciables se cumplen linealidad, producto, cociente (cuando el denominador no es cero) y composición. Por ejemplo, escribiendo $f(a+h)=f(a)+f'(a)h+o(h)$ y $g(a+h)=g(a)+g'(a)h+o(h)$, al multiplicar las dos expresiones, el término de orden uno es $[f'(a)g(a)+f(a)g'(a)]h$; los productos de dos incrementos son de orden superior. Por tanto $(fg)'=f'g+fg'$. La regla del cociente se obtiene derivando la identidad $(f/g)g=f$. Para $x^n$ con entero positivo, el binomio da $(x+h)^n-x^n=nx^{n-1}h+O(h^2)$, lo que demuestra $(x^n)'=nx^{n-1}$.

| Función | Derivada | Dominio relevante |
|---|---|---|
| $x^p$ | $px^{p-1}$ | $x>0$ para exponente real general |
| $e^x$ | $e^x$ | $\mathbb R$ |
| $\log x$ | $1/x$ | $x>0$ |
| $\sin x$ | $\cos x$ | ángulo en radianes |
| $\cos x$ | $-\sin x$ | ángulo en radianes |
| $1/x$ | $-1/x^2$ | $x\ne0$ |

El teorema del valor medio establece que si $f$ es continua en $[a,b]$ y diferenciable en $(a,b)$, existe $c\in(a,b)$ con $f'(c)=(f(b)-f(a))/(b-a)$. Para justificarlo, restamos la recta secante a $f$: la nueva función tiene valores iguales en los extremos. Por continuidad alcanza máximos y mínimos; si no es constante, alguno de esos extremos es interior y allí su derivada es cero (por los cocientes laterales). Si es constante, cualquier punto interior sirve. Esto prueba Rolle y, al añadir nuevamente la recta, el valor medio. Una consecuencia es que si $|f'|\le M$ en un intervalo, entonces $|f(b)-f(a)|\le M|b-a|$. Es una cota cuantitativa de sensibilidad. No puede deducirse esa cota mirando solo la derivada en uno de los extremos.

**Ejemplo resuelto 3.** Sea $V(t)=V_0e^{-t/\tau}$, con $\tau=RC>0$. Su derivada es $-V_0e^{-t/\tau}/\tau$, de modo que $\tau V'+V=0$. Para $V_0=5\,\mathrm V$ y $\tau=2\,\mathrm s$, a $t=2\,\mathrm s$ tenemos $V=5/e\approx1.8394\,\mathrm V$ y $V'=-5/(2e)\approx-0.9197\,\mathrm{V/s}$. El signo negativo indica descarga, no voltaje negativo. Un tiempo constante es el intervalo necesario para reducir el valor inicial a $1/e$, no para alcanzar exactamente cero.

## 5. Derivadas numéricas: truncamiento y redondeo

Una computadora evalúa funciones con precisión finita. Podemos estimar la derivada hacia adelante $D_h^+f=[f(x+h)-f(x)]/h$ o centralmente $D_h^0f=[f(x+h)-f(x-h)]/(2h)$. Si las derivadas requeridas son continuas cerca del punto, Taylor da

$$D_h^+f=f'(x)+\tfrac12hf''(x)+O(h^2),\qquad D_h^0f=f'(x)+\tfrac16h^2f'''(x)+O(h^4)$$

para suficiente suavidad (hasta orden tres y cinco, respectivamente, para los restos escritos). La cancelación de términos pares mejora el orden central. Pero si cada evaluación lleva error de redondeo de magnitud aproximada $\varepsilon_{mach}S$, al restar y dividir se genera un término de orden $\varepsilon_{mach}S/h$. Reducir $h$ indefinidamente no mejora la precisión; puede empeorarla. Para un modelo de error $Ch^p+D\varepsilon_{mach}/h$ con $C,D>0$, al derivar respecto a $h$ e igualar a cero se obtiene $h_*=(D\varepsilon_{mach}/pC)^{1/(p+1)}$. Las escalas físicas y los coeficientes importan: $\varepsilon^{1/3}$ es una orientación para el método central, no un paso universal.

**Ejemplo resuelto 4.** Para $f(x)=e^x$ en $x=1$, $f'(1)=e$. El cociente hacia adelante es $e(e^h-1)/h$ y el central es $e\sinh(h)/h$. Expandiendo las exponenciales, los errores principales son $eh/2$ y $eh^2/6$. Para $h=10^{-2}$ son aproximadamente $0.01359$ y $4.53\times10^{-5}$. Si reducimos $h$ diez veces, el primero se reduce aproximadamente diez veces y el segundo cien, hasta que domina el redondeo. El laboratorio A comprueba ambas pendientes en escala logarítmica.

Para datos medidos $y_i=f(x_i)+\epsilon_i$ con ruido independiente de varianza $\sigma^2$, la diferencia central del ruido tiene varianza $(\sigma^2+\sigma^2)/(4h^2)=\sigma^2/(2h^2)$. Así, derivar mediciones puede amplificar el ruido aunque la máquina tenga precisión perfecta. No confundas error de discretización con error de medición. El procedimiento apropiado depende del muestreo, suavidad, ruido y objetivo; recuerda los filtros de la Clase 04.

## 6. Derivadas parciales y derivadas direccionales

Para $f:\mathbb R^n\to\mathbb R$ y el vector canónico $e_i$, definimos $\partial_i f(a)=\lim_{h\to0}[f(a+he_i)-f(a)]/h$. Variamos una coordenada manteniendo fijas las restantes. En termodinámica hay que especificar qué se mantiene fijo: $\partial P/\partial V$ a temperatura constante no es lo mismo que a entropía constante. En un modelo $P=nRT/V$, con $n$ fijo, se obtiene $\partial P/\partial V|_T=-nRT/V^2$ y $\partial P/\partial T|_V=nR/V$.

Para una dirección $u$ unitaria, $D_uf(a)=\lim_{h\to0}[f(a+hu)-f(a)]/h$. Si $u$ no es unitaria, el resultado representa la tasa por unidad de parámetro $h$, no por unidad de distancia. La distinción importa cuando una variable es tiempo y otra es longitud: no tiene sentido comparar sus tamaños sin una escala o métrica explícita.

**Ejemplo resuelto 5.** Sea $T(x,y)=20+2x^2+xy-y^2$, en coordenadas expresadas numéricamente en metros y temperatura en grados Celsius. Los coeficientes cuadráticos tienen unidades compatibles de grados por metro cuadrado. En $(1,2)$, $T_x=4x+y=6$ y $T_y=x-2y=-3$. En la dirección $u=(3,4)^T/5$, parametrizamos $x=1+3h/5$, $y=2+4h/5$. Sustituir y expandir da $T(a+hu)-T(a)=(18/5-12/5)h+O(h^2)$, de donde $D_uT=1.2\,\mathrm{°C/m}$. El signo de la tasa puede cambiar si invertimos la dirección; la temperatura no tiene por qué subir al moverse hacia coordenadas positivas.

## 7. Diferenciabilidad total: la aproximación lineal correcta

Para $F:\mathbb R^n\to\mathbb R^m$, decimos que es diferenciable en $a$ si existe una aplicación lineal $L$ tal que

$$F(a+h)=F(a)+Lh+r(h),\qquad \lim_{h\to0}\frac{\|r(h)\|}{\|h\|}=0.$$

La convergencia debe ser uniforme en el sentido de todos los incrementos, no únicamente sobre rectas. Unicidad: si $L_1,L_2$ cumplen la condición, $(L_1-L_2)h=o(\|h\|)$. Tomando $h=tu$ para cualquier $u$ fijo y dividiendo por $|t|$, se obtiene $(L_1-L_2)u=0$; luego $L_1=L_2$. Además, evaluando $h=te_i$ vemos que cada columna de $L$ es una derivada parcial de $F$. Por tanto, cuando existe, la derivada total es el Jacobiano. Diferenciabilidad implica continuidad por la misma descomposición.

La existencia de parciales no garantiza diferenciabilidad. Define $f(x,y)=xy/(x^2+y^2)$ fuera del origen y $f(0,0)=0$. Ambas parciales en cero son nulas, porque sobre los ejes la función vale cero. Sin embargo no es continua en cero. Un contraejemplo más fuerte es $g(x,y)=x^2y/(x^2+y^2)$ fuera de cero y cero en el origen. Es continua, pues $|g|\le |y|$, pero sus parciales en cero son nulas. Para $h=(t,t)$, $g(t,t)=t/2$ y $|g|/\|h\|=1/(2\sqrt2)$, que no tiende a cero. Existe incluso la derivada direccional para toda dirección, pero no es lineal como función de la dirección. No hay derivada total.

**Criterio suficiente.** Si todas las parciales de $F$ existen en un entorno abierto de $a$ y son continuas en $a$, $F$ es diferenciable en $a$. Basta demostrarlo componente a componente: descomponemos $f(a+h)-f(a)$ en $n$ diferencias telescópicas, cambiando una coordenada cada vez. Por el valor medio cada diferencia vale $h_i\partial_i f(\xi_i)$, con $\xi_i$ situado entre los dos puntos correspondientes y $\xi_i\to a$. Restamos $\sum_i h_i\partial_i f(a)$. El valor absoluto del resto es como máximo $\sum_i |h_i|\max_i|\partial_i f(\xi_i)-\partial_i f(a)|\le\sqrt n\|h\|\,o(1)$. Al dividir por $\|h\|$ tiende a cero. Esta es la razón de que exigir $C^1$ sea una condición suficiente y cómoda.

## 8. Gradiente y geometría de los niveles

Adoptamos $\nabla f=(\partial_1 f,\dots,\partial_n f)^T$. Si $f$ es diferenciable, $df=\nabla f^Tdx$ y $D_uf=\nabla f^Tu$. Para $\|u\|_2=1$, por Cauchy–Schwarz de la Clase 06, $|\nabla f^Tu|\le\|\nabla f\|_2$. Si el gradiente no es cero, el máximo se alcanza para $u=\nabla f/\|\nabla f\|$, y el mínimo para su negativo. Por tanto el gradiente señala el ascenso local más rápido en la métrica euclidiana; no es una garantía de ascenso para desplazamientos finitos grandes. Si $\nabla f=0$, todas las derivadas direccionales son cero y debemos estudiar términos superiores.

Si una curva diferenciable $\gamma(t)$ está contenida en una superficie de nivel $f(\gamma(t))=c$, la regla de la cadena implica $\nabla f(\gamma(t))^T\gamma'(t)=0$. En un punto regular (gradiente no nulo), el gradiente es normal a la superficie. El dibujo de líneas de nivel en dos dimensiones permite entender por qué una partícula que cae en un potencial cambia de dirección según la pendiente local. Si la métrica es $G$ SPD, la dirección de mayor incremento por unidad de norma $G$ es proporcional a $G^{-1}\nabla f$. Esto se prueba con $\nabla f^Tu=(G^{-1/2}\nabla f)^T(G^{1/2}u)$ y Cauchy–Schwarz. La geometría depende de la métrica, no solamente de las derivadas parciales.

**Ejemplo resuelto 6.** En el campo de temperatura de la sección 6, el ascenso máximo local en $(1,2)$ es $\sqrt{45}=3\sqrt5\approx6.7082\,\mathrm{°C/m}$, en la dirección $(2,-1)/\sqrt5$. Una dirección tangente a la isoterma es $(1,2)/\sqrt5$, pues $6-6=0$. Si el medio tiene conductividad isotrópica $\kappa=0.5\,\mathrm{W/(m\,K)}$, la ley de Fourier da $q=-\kappa\nabla T=(-3,1.5)\,\mathrm{W/m^2}$. El flujo apunta al descenso de temperatura; no confundirlo con el gradiente. Para un material anisótropo, la conductividad es una matriz SPD y el flujo puede no ser paralelo a $-\nabla T$.

## 9. Jacobiano y cambio de coordenadas

Sea $F=(F_1,\ldots,F_m)^T$. Definimos $J_F\in\mathbb R^{m\times n}$ por $(J_F)_{ij}=\partial F_i/\partial x_j$. Una fila corresponde a una salida; una columna a la sensibilidad frente a una entrada. Para un incremento pequeño $\delta x$, $\delta F\approx J_F\delta x$. La dimensión del resultado es $m$. Si $F(x)=Ax+b$, la derivada es exactamente $A$ en todo punto. El Jacobiano no requiere que la aplicación sea lineal globalmente.

**Ejemplo resuelto 7.** Para coordenadas polares $F(r,\theta)=(r\cos\theta,r\sin\theta)^T$,

$$J_F=\begin{pmatrix}\cos\theta&-r\sin\theta\\\sin\theta&r\cos\theta\end{pmatrix},\qquad \det J_F=r.$$

En $r=2,\theta=\pi/3$, $J_F=\begin{pmatrix}1/2&-\sqrt3\\\sqrt3/2&1\end{pmatrix}$. Si $dr=0.01\,\mathrm m$, $d\theta=0.02\,\mathrm{rad}$, resulta $dx\approx0.005-0.02\sqrt3=-0.029641\,\mathrm m$, $dy\approx0.005\sqrt3+0.02=0.028660\,\mathrm m$. La columna angular tiene unidades longitud por radián. En el origen la columna angular desaparece: el ángulo deja de estar determinado. El determinante mide el factor orientado de área local y explica $dA=r\,dr\,d\theta$ para $r>0$. En una región donde se elige una rama angular continua y $r>0$, la transformación es localmente invertible; no es globalmente inyectiva por la periodicidad de $\theta$.

El teorema de la función inversa afirma que si $F:\mathbb R^n\to\mathbb R^n$ es $C^1$ en un entorno y $\det J_F(a)\ne0$, existe una inversa diferenciable local con $J_{F^{-1}}(F(a))=J_F(a)^{-1}$. No lo demostraremos aquí; su demostración requiere herramientas de análisis más avanzadas. La fórmula de la derivada se deduce inmediatamente de diferenciar $F^{-1}\circ F=I$. Un Jacobiano singular no prueba ausencia de inversa continua: $x^3$ es invertible pero su inversa no es diferenciable en cero.

## 10. Regla de la cadena multivariable

Sean $F:\mathbb R^n\to\mathbb R^m$ diferenciable en $a$ y $G:\mathbb R^m\to\mathbb R^p$ diferenciable en $F(a)$. Entonces

$$J_{G\circ F}(a)=J_G(F(a))J_F(a).$$

**Demostración.** Escribimos $F(a+h)=F(a)+Ah+r_F(h)$ con $\|r_F(h)\|=o(\|h\|)$. Sea $k=Ah+r_F(h)$, que satisface $\|k\|=O(\|h\|)$ y tiende a cero. Como $G(F(a)+k)=G(F(a))+Bk+r_G(k)$, obtenemos $G(F(a+h))-G(F(a))=BAh+Br_F(h)+r_G(k)$. El segundo término es $o(\|h\|)$ porque $B$ es una aplicación lineal acotada. El último también, ya que $r_G(k)=o(\|k\|)$ y $\|k\|=O(\|h\|)$ (si $k=0$, el resto es cero). Por unicidad la derivada total es $BA$. Las dimensiones son $(p\times m)(m\times n)=p\times n$.

Si $G$ es escalar, al transponer encontramos $\nabla_x(G\circ F)=J_F^T\nabla_z G$. Esta fórmula será esencial en retropropagación. Para una trayectoria $x(t)$, $d f(x(t))/dt=\nabla f^T\dot x$. Si $f$ depende además explícitamente del tiempo, la derivada total es $\partial_t f+\nabla_x f^T\dot x$. En un fluido esto se denomina derivada material para un observador que sigue la partícula.

**Ejemplo resuelto 8.** Una partícula se mueve por $x(t)=2t$, $y(t)=t^2$. Si $T(x,y,t)=10+x^2+3y-4t$, entonces $T(t)=10+7t^2-4t$, $dT/dt=14t-4$. Por cadena, $\nabla T=(2x,3)^T$, $\dot r=(2,2t)^T$ y $\partial_tT=-4$. Así $dT/dt=4x+6t-4=14t-4$. En $t=1$, la tasa es $10$ unidades de temperatura por segundo. Ignorar la dependencia temporal explícita habría producido $14$; la derivada parcial temporal por sí sola habría producido $-4$. Los tres números responden preguntas diferentes.

## 11. Derivadas superiores y Hessiano

El Hessiano de una función escalar $f:\mathbb R^n\to\mathbb R$ es el Jacobiano de su gradiente columna:

$$H_f(x)_{ij}=\frac{\partial}{\partial x_j}\left(\frac{\partial f}{\partial x_i}\right).$$

Es una matriz $n\times n$. Si $f$ es $C^2$ cerca de $x$, las parciales mixtas coinciden (teorema de Schwarz) y $H_f$ es simétrico. Para justificar la simetría, considera en dos coordenadas el incremento rectangular $\Delta=f(a+h,b+k)-f(a+h,b)-f(a,b+k)+f(a,b)$. Aplicando dos veces el teorema fundamental del cálculo, $\Delta=\int_0^h\int_0^k f_{xy}(a+s,b+t)\,dt\,ds$. Invirtiendo el orden de las diferencias aparece la misma expresión con $f_{yx}$. Dividiendo por $hk$ y tomando $h,k\to0$ por continuidad de las segundas derivadas, ambas medias tienden a sus valores en $(a,b)$. Por tanto coinciden. La existencia aislada de las segundas parciales no basta para esa conclusión.

Para una función vectorial hay un Hessiano por componente, no una única matriz cuadrada. Podemos almacenarlos como arreglo de forma $(m,n,n)$. La divergencia y el Laplaciano, que veremos después, son trazas de ciertas matrices derivadas y no contienen toda su información.

**Ejemplo resuelto 9.** Sea $U(x,y)=2x^2+xy+3y^2$ (unidades de energía con coeficientes apropiados). Tenemos $\nabla U=(4x+y,x+6y)^T$, y

$$H_U=\begin{pmatrix}4&1\\1&6\end{pmatrix}.$$

Las derivadas de primer orden son proporcionales al desplazamiento; las de segundo orden son constantes. Los autovalores de $H$ satisfacen $(4-\lambda)(6-\lambda)-1=\lambda^2-10\lambda+23=0$, de donde $\lambda_{\pm}=5\pm\sqrt2$. Ambos son positivos. En la dirección unitaria $u=(1,0)$ la curvatura es 4, y en $(1,1)/\sqrt2$ es $(4+2+6)/2=6$. La curvatura máxima y mínima coinciden con los autovalores extremos, como demostramos en la Clase 07. El término cruzado $xy$ acopla las dos coordenadas; no debemos interpretar 4 y 6 como las curvaturas principales sin diagonalizar.

## 12. Taylor de una variable: aproximación y resto

Si $f$ tiene $p+1$ derivadas continuas en un intervalo que contiene a $a$ y $a+h$, entonces

$$f(a+h)=\sum_{j=0}^p\frac{f^{(j)}(a)}{j!}h^j+R_p,\qquad R_p=\frac1{p!}\int_0^h(h-t)^p f^{(p+1)}(a+t)\,dt.$$

La identidad se obtiene integrando $f'$ y aplicando repetidamente integración por partes; por ejemplo para $p=1$, $\int_0^h(h-t)f''(a+t)dt=-hf'(a)+f(a+h)-f(a)$. Para $h$ negativo se usa la integral orientada. Si $|f^{(p+1)}|\le M$, se deduce $|R_p|\le M|h|^{p+1}/(p+1)!$. No es necesario asumir que una serie infinita converge; un polinomio finito con resto controlado ya es útil. Una función infinitamente diferenciable puede no coincidir con su serie de Taylor: $f(x)=e^{-1/x^2}$ para $x\ne0$ y cero en cero tiene todas sus derivadas en cero nulas, aunque $f(x)>0$ fuera de cero.

**Ejemplo resuelto 10.** Para un péndulo ideal, $\sin\theta\approx\theta$ en radianes. Por Taylor hasta grado dos, el resto cumple $|\sin\theta-\theta|\le|\theta|^3/6$. En $\theta=0.2$ rad la cota es $0.001333$; el valor exacto $\sin(0.2)\approx0.198669$ difiere en $0.001331$. Para $\theta=1$ la diferencia ya es $0.15853$, de modo que el modelo lineal pierde exactitud. La aproximación cúbica $\theta-\theta^3/6$ mejora el error a orden cinco. Si $\ell=1\,\mathrm m$, $g=9.81\,\mathrm{m/s^2}$, el modelo de ángulo pequeño da $\ddot\theta+(g/\ell)\theta=0$ y periodo $2\pi\sqrt{\ell/g}\approx2.0061\,\mathrm s$. El periodo del péndulo no lineal depende de su amplitud. Esta deducción no es un teorema de validez a cualquier amplitud.

## 13. Taylor multivariable y clasificación local

Para $f$ de clase $C^2$ y $h$ pequeño, definamos $\phi(t)=f(a+th)$, $0\le t\le1$. Por cadena, $\phi'(t)=\nabla f(a+th)^Th$ y $\phi''(t)=h^TH_f(a+th)h$. Aplicando Taylor de una variable,

$$f(a+h)=f(a)+\nabla f(a)^Th+\frac12h^TH_f(a)h+o(\|h\|^2).$$

El resto puede justificarse integrando $\int_0^1(1-t)h^T[H_f(a+th)-H_f(a)]h\,dt$. Su norma es a lo sumo $\tfrac12\|h\|^2\sup_{0\le t\le1}\|H_f(a+th)-H_f(a)\|_2=o(\|h\|^2)$. Si las terceras derivadas son continuas cerca de $a$, tenemos una cota de orden $O(\|h\|^3)$ en una bola pequeña. Observa el factor $1/2$: cada término mixto aparece dos veces cuando expandimos $h^THh$.

En un punto estacionario interior ($\nabla f(a)=0$), si $H_f(a)$ es SPD, por la Clase 07 $h^THh\ge\lambda_{\min}\|h\|^2$. Para $h$ suficientemente pequeño el resto tiene magnitud menor que $\lambda_{\min}\|h\|^2/4$, por lo cual $f(a+h)>f(a)$ para $h\ne0$: mínimo local estricto. Si $H$ es definida negativa obtenemos máximo local estricto. Si es indefinida, existen direcciones con incrementos cuadráticos de ambos signos y por tanto punto de silla. Si es semidefinida o nula, la prueba no decide. Por ejemplo $x^4+y^4$ y $-x^4-y^4$ tienen Hessiano cero en el origen pero mínimo y máximo respectivamente; $x^4-y^4$ tiene silla. No confundir mínimo local con global.

**Ejemplo resuelto 11.** Sea $f(x,y)=e^x\cos y$ en el origen. $f(0,0)=1$, $\nabla f=(e^x\cos y,-e^x\sin y)^T=(1,0)^T$ allí, $H(0,0)=\operatorname{diag}(1,-1)$. El polinomio de Taylor de grado dos es $1+x+(x^2-y^2)/2$. Para $(x,y)=(0.1,0.2)$ resulta $1.085$, mientras que el valor exacto es aproximadamente $1.08314$. Aunque el Hessiano es indefinido, el origen no es un punto de silla estacionario: el gradiente no se anula. En el laboratorio D observaremos la disminución del resto de primer y segundo orden al reducir el desplazamiento.

## 14. De la energía potencial a las fuerzas y a la estabilidad

En un sistema conservativo con coordenadas cartesianas $q$, $F=-\nabla U(q)$. El trabajo diferencial es $F^Tdq=-dU$. Si $M$ es una matriz de masa constante SPD y $M\ddot q=-\nabla U$, la energía total $E=\tfrac12\dot q^TM\dot q+U(q)$ cumple

$$\frac{dE}{dt}=\dot q^TM\ddot q+\nabla U^T\dot q=0.$$

No se necesita resolver la ecuación de movimiento para demostrar la conservación. Si hay fuerzas no conservativas o dependencia temporal explícita de $U$, aparece potencia adicional. En coordenadas generalizadas, $-\partial U/\partial q_i$ es una fuerza generalizada (puede ser un torque); no siempre tiene unidades de newtons.

En un equilibrio $q_*$, $\nabla U(q_*)=0$. Sea $\xi=q-q_*$. Entonces $\nabla U(q_*+\xi)=H_U(q_*)\xi+o(\|\xi\|)$ y la ecuación linealizada es $M\ddot\xi+H_U(q_*)\xi=0$. El Hessiano se convierte en matriz de rigidez. Al resolver $H_Uv=\omega^2Mv$ aparecen los modos normales de la Clase 07. Para $H_U$ SPD todos los $\omega^2>0$ y las soluciones lineales son oscilatorias; si hay un autovalor negativo surge crecimiento exponencial. Una dirección nula exige examinar términos de orden superior. Un mínimo estricto de energía potencial con masa positiva proporciona una barrera energética local, pero no garantiza amortiguamiento ni convergencia al equilibrio en un sistema conservativo.

**Ejemplo resuelto 12.** Dos coordenadas con $M=I$ (masas de 1 kg) tienen $U(x,y)=2x^2+xy+3y^2+\beta x^4$, con $\beta\ge0$ en unidades compatibles. La fuerza es $(-4x-y-4\beta x^3,-x-6y)$. En el origen el Hessiano es el de la sección 11, y las frecuencias linealizadas son $\sqrt{5-\sqrt2}\approx1.8936$ y $\sqrt{5+\sqrt2}\approx2.5326\,\mathrm{rad/s}$. El término cúbico de fuerza es pequeño frente al lineal si $\beta x^2$ es mucho menor que el coeficiente cuadrático correspondiente. Con $\beta$ positivo y amplitud creciente la aproximación lineal empeora. En el laboratorio D comparamos trayectorias y comprobamos energía para el modelo completo, no solo para su aproximación.

## 15. Operadores de campos: divergencia, rotacional y Laplaciano

Esta sección conecta la geometría diferencial con cursos de electromagnetismo y fluidos. Para un campo $v:\mathbb R^3\to\mathbb R^3$ diferenciable, la divergencia es $\nabla\cdot v=\operatorname{tr}J_v=\partial_xv_x+\partial_yv_y+\partial_zv_z$. Representa la expansión volumétrica local: una deformación infinitesimal $x\mapsto x+\Delta t\,v(x)$ tiene Jacobiano $I+\Delta t J_v$. Expandiendo el determinante por multilinealidad, el término lineal es $\Delta t\operatorname{tr}J_v$, pues elegir una sola columna del incremento y las restantes de identidad selecciona la entrada diagonal de esa columna. Así el volumen relativo cambia como $1+\Delta t\nabla\cdot v+O(\Delta t^2)$.

El rotacional en coordenadas cartesianas es

$$\nabla\times v=(\partial_yv_z-\partial_zv_y,\ \partial_zv_x-\partial_xv_z,\ \partial_xv_y-\partial_yv_x)^T.$$

Para rotación rígida $v=(-\Omega y,\Omega x,0)$, $\nabla\cdot v=0$ y $\nabla\times v=(0,0,2\Omega)^T$. Un flujo puede ser incompresible y tener rotación. El Laplaciano de un escalar $f$ es $\Delta f=\nabla\cdot\nabla f=\operatorname{tr}H_f$. Si $f\in C^2$, $\nabla\times\nabla f=0$ por igualdad de parciales mixtas. Si $v\in C^2$, $\nabla\cdot(\nabla\times v)=0$ porque los seis términos se cancelan por pares. Estas fórmulas se escriben en coordenadas cartesianas; en polares o esféricas aparecen factores geométricos. El recíproco de la primera identidad exige hipótesis topológicas para una representación global como gradiente.

En conducción térmica con difusividad constante $\alpha$, $\partial_t T=\alpha\Delta T$. En el campo $T=20+2x^2+xy-y^2$, $\Delta T=4-2=2$ en unidades K/m². Si $\alpha=10^{-5}\,\mathrm{m^2/s}$, la tasa local predicha es $2\times10^{-5}\,\mathrm{K/s}$ sin fuentes. El signo depende de la suma de curvaturas, no del valor absoluto de la temperatura. La ecuación completa requiere condiciones iniciales y de frontera; aquí solo evaluamos un operador local. La resolución de PDE se estudiará en Scientific ML.

## 16. Propagación de incertidumbre mediante el Jacobiano

Consideremos mediciones $x=a+\epsilon$, con $\mathbb E\epsilon=0$ y covarianza $C_x=\mathbb E[\epsilon\epsilon^T]$. Si las perturbaciones son pequeñas y $F$ es diferenciable, $F(x)\approx F(a)+J\epsilon$. Entonces la covarianza de la aproximación lineal es exactamente

$$C_y=\mathbb E[(J\epsilon)(J\epsilon)^T]=JC_xJ^T.$$

Para la función no lineal original es una aproximación de primer orden, válida si los restos son pequeños en el régimen de ruido; no una identidad general. El segundo orden predice para una salida escalar un sesgo $\mathbb E[f(a+\epsilon)]-f(a)\approx\tfrac12\operatorname{tr}(H_fC_x)$, usando $\epsilon^TH\epsilon=\operatorname{tr}(H\epsilon\epsilon^T)$. Esto supone que el resto tiene esperanza despreciable y que existen los momentos necesarios. Para una variable aleatoria gaussiana con varianza pequeña, funciones polinómicas permiten comprobar explícitamente el orden de esos restos.

**Ejemplo resuelto 13.** En el cambio polar de la sección 9, suponemos $r=2$, $\theta=\pi/3$, desviaciones independientes $\sigma_r=0.01\,\mathrm m$, $\sigma_\theta=0.02\,\mathrm{rad}$. Las columnas del Jacobiano son $e_r=(1/2,\sqrt3/2)$ y $2e_\theta=(-\sqrt3,1)$. Entonces $C_{xy}=0.0001e_re_r^T+0.0016e_\theta e_\theta^T$; sus elementos son $C_{xx}=0.001225$, $C_{yy}=0.000475$, $C_{xy}=-(0.0015)\sqrt3/4\approx-0.00064952$ en m². Aunque las mediciones originales sean independientes, sus coordenadas cartesianas están correlacionadas. Las desviaciones son $0.035$ m y $\sqrt{0.000475}\approx0.02179$ m. La elipse de covarianza tiene direcciones radial y tangencial; la variación angular domina debido al factor $r$. El laboratorio E compara este cálculo con Monte Carlo y repite el experimento con ruido mayor para apreciar la pérdida de exactitud.

## 17. Gradiente de funciones de pérdida

Recuperemos el modelo de las primeras clases: datos $X\in\mathbb R^{N\times d}$, parámetros $w\in\mathbb R^d$, observaciones $y\in\mathbb R^N$. La pérdida de mínimos cuadrados será $L(w)=\|Xw-y\|^2/(2N)$. El factor $1/2$ es una convención que simplifica derivadas; no se debe confundir con MSE, que vale $2L$. Sea $r=Xw-y$. Al perturbar $w$ por $h$,

$$L(w+h)-L(w)=\frac1{2N}(2r^TXh+h^TX^TXh).$$

Por unicidad de la derivada, $\nabla L=X^Tr/N$, $H_L=X^TX/N$. Esta última matriz es PSD porque $h^THh=\|Xh\|^2/N\ge0$. Es SPD si y solo si las columnas de $X$ son independientes. Si hay direcciones en el núcleo, la pérdida no cambia al desplazar parámetros por esas direcciones: la información experimental no identifica todos los parámetros. No hay optimizador que solucione esa falta de información sin hipótesis adicionales. La SVD de la Clase 08 revela esas direcciones. Si $X$ tiene valores singulares positivos $\sigma_i$, los autovalores positivos de $H$ son $\sigma_i^2/N$.

**Ejemplo resuelto 14.** Sea $X=\begin{pmatrix}1&0\\1&1\\1&2\end{pmatrix}$, $y=(1,3,5)^T$. En $w=(0,0)^T$, $r=-y$, por tanto $\nabla L=(-9,-13)^T/3=(-3,-13/3)^T$. El Hessiano es $\frac13\begin{pmatrix}3&3\\3&5\end{pmatrix}$. Para $w_*=(1,2)$ el residuo se anula; $H$ es SPD por independencia de columnas, así que es el único mínimo global. En la dirección $h=(0,0.01)^T$, la predicción cambia por $Xh=(0,0.01,0.02)^T$. El valor $\nabla L^Th$ predice la variación de pérdida a primer orden; la corrección cuadrática exacta es $\tfrac12 h^THh=5(0.01)^2/6$. La derivada respecto a una pendiente tiene unidades de pérdida dividida por unidades de pendiente, diferentes de las del intercepto. El escalamiento de columnas afecta la geometría del problema aunque no altere el espacio de predicciones si es invertible.

## 18. Modelo no lineal, residuos y curvatura

Supongamos que el modelo $F(\theta)$ predice $N$ mediciones y definimos $r(\theta)=F(\theta)-y$, $L=\|r\|^2/(2N)$. La regla de la cadena da $\nabla L=J_r^Tr/N$. Derivando por componentes,

$$H_L=\frac1N\left(J_r^TJ_r+\sum_{i=1}^N r_i H_{r_i}\right).$$

La primera parte es PSD, pero la segunda puede ser indefinida. La aproximación de Gauss–Newton conserva solo $J^TJ/N$; está justificada cuando la contribución de los residuos ponderados por las segundas derivadas es pequeña. No es idéntica al Hessiano salvo en modelos lineales, residuos exactamente nulos u otras cancelaciones. En problemas no lineales, la identificación local se relaciona con los valores singulares del Jacobiano. Rango completo de $J$ sugiere sensibilidad de las salidas a perturbaciones pequeñas de todos los parámetros; no garantiza identificación global. Un valor singular muy pequeño anuncia una dirección poco informativa.

Para el enfriamiento $F_i=T_a+A e^{-kt_i}$ con $A$ conocida, $\partial_kF_i=-At_ie^{-kt_i}$ y $\partial_k^2F_i=At_i^2e^{-kt_i}$. Si $t_i=0$ no hay sensibilidad a $k$; a tiempos muy grandes la señal se aproxima a $T_a$ y la derivada también se acerca a cero. Con ruido de varianza constante, la magnitud $t e^{-kt}$ alcanza su máximo en $t=1/k$: su derivada es $e^{-kt}(1-kt)$. Un diseño experimental debe distribuir mediciones considerando sensibilidad, identificación de otros parámetros, ruido y tiempo disponible; no es suficiente tomar muchos datos en un único instante. El laboratorio F estudia el modelo con amplitud y constante desconocidas, y contrasta los Hessianos exacto y aproximado.

## 19. Regla de la cadena en un modelo de dos capas

Considera $z=Wx+b$, $h=\tanh(z)$ componente a componente, $s=v^Th+c$, y $\ell=\tfrac12(s-y)^2$. Las dimensiones son $x\in\mathbb R^d$, $W\in\mathbb R^{k\times d}$, $z,h,b,v\in\mathbb R^k$, $s,c,y\in\mathbb R$. El gradiente respecto a $x$ es

$$\nabla_x\ell=W^T\operatorname{diag}(1-h_i^2)v(s-y).$$

Se deduce siguiendo la composición desde la salida: $d\ell=(s-y)ds$, $ds=v^Tdh$, $dh=\operatorname{diag}(1-h_i^2)dz$, $dz=Wdx$ si parámetros fijos. Para un peso $W_{ij}$, $\partial z_l/\partial W_{ij}=\delta_{li}x_j$, por lo que $\partial\ell/\partial W_{ij}=(s-y)v_i(1-h_i^2)x_j$. No necesitamos calcular una matriz jacobiana gigantesca para cada peso: primero propagamos la sensibilidad de la salida a $z$ y después multiplicamos por $x_j$. En la Clase 10 formalizaremos derivadas matriciales y diferenciación automática. Este ejemplo es una motivación, no una sustitución de la futura clase.

**Ejemplo resuelto 15.** Para una única neurona $s=v\tanh(wx+b)$ con $x=2,w=0.5,b=0,v=3,y=1$, tenemos $z=1$, $h\approx0.761594$, $s\approx2.284782$. La derivada $\partial\ell/\partial w=(s-y)v(1-h^2)x\approx3.2374$. Al aumentar levemente $w$, la pérdida aumenta. Para $z$ grande en valor absoluto, $1-\tanh^2 z$ puede ser muy pequeño: el gradiente propagado se atenúa. Eso explica una dificultad de entrenamiento con activaciones saturadas. No implica que toda red con tanh sea inentrenable, pues importan escalas, inicialización y arquitectura.

## 20. Verificación de derivadas con Python

Un cálculo simbólico produce expresiones exactas si se especifica correctamente el modelo. Una diferencia finita usa evaluaciones y aproxima una derivada, y la diferenciación automática aplica la regla de la cadena a las operaciones ejecutadas. Son técnicas distintas; la última se desarrolla en la Clase 10. En esta clase utilizamos funciones centrales con NumPy y expresiones simbólicas con SymPy. El laboratorio define un gradiente central que perturba una coordenada por vez, un Jacobiano central que apila las diferencias vectoriales como columnas, y un Hessiano central obtenido derivando numéricamente el gradiente analítico. Una alternativa de segundo orden usa $[f(x+he_i)-2f(x)+f(x-he_i)]/h^2$ para la diagonal y la combinación de cuatro esquinas para términos mixtos. En segundas derivadas la división por $h^2$ amplifica más el redondeo.

Una prueba de gradiente útil compara $D_h=[f(x+hu)-f(x-hu)]/(2h)$ con $\nabla f(x)^Tu$ para una dirección aleatoria unitaria, y repite en varios puntos y pasos. Para dimensiones grandes cuesta dos evaluaciones por dirección, no dos por parámetro. Una prueba exitosa no es demostración de corrección global. Usa tolerancias absolutas y relativas, porque un error relativo carece de sentido cuando el valor de referencia está cerca de cero. Si la función tiene operaciones no diferenciables o ruido aleatorio, verifica que las evaluaciones comparen el mismo estado y que no crucen puntos singulares sin advertirlo. La semilla aleatoria fija ayuda a reproducir, pero no convierte en determinista un experimento real.

## 21. Laboratorios, proyecto y criterios científicos

El [laboratorio](laboratorio.ipynb) contiene seis prácticas: A, precisión de diferencias finitas; B, campo térmico y gradiente; C, Jacobiano y derivada compuesta; D, Taylor, Hessiano y oscilaciones acopladas; E, incertidumbre de coordenadas polares; F, sensibilidad y pérdidas de enfriamiento. Todos usan datos sintéticos y verificaciones numéricas. No atribuyas los resultados a un experimento real. Ejecuta las celdas en orden y lee las preguntas de interpretación. Las figuras guardadas ayudan a estudiar desde el sitio web, pero debes reproducirlas y modificar parámetros. Las versiones de bibliotecas pueden producir diferencias pequeñas de redondeo, de integradores y de tiempos. No se evalúa la coincidencia bit a bit, sino el cumplimiento de las tolerancias y relaciones matemáticas.

Proyecto: diseñar un experimento de calibración no lineal de un sensor (por ejemplo resistencia en función de temperatura o amplitud de una señal en función de distancia). Define variables, unidades, dominio de validez, modelo y distribución de ruido. Simula observaciones con una semilla fija, conserva una parte para comprobación independiente y justifica la elección de puntos experimentales mediante sensibilidades. Deriva el Jacobiano y el gradiente de la pérdida antes de programarlos; contrasta con diferencias centrales. Describe qué cambia si se reduce el rango experimental, sin usar las mediciones de prueba para elegir el modelo. Presenta un análisis de Taylor, un gráfico de residuos y limitaciones. No necesitas todavía un optimizador avanzado: puedes usar una pequeña malla de parámetros o evaluar alrededor de una solución conocida. Separa los parámetros utilizados para generar los datos de aquellos que se pretenden inferir.

Resuelve los [ejercicios](ejercicios.ipynb) sin mirar el cuaderno de [soluciones](soluciones.ipynb). Después comprueba tanto las expresiones como sus unidades y dimensiones. La [evaluación](evaluacion.md) vale 20 puntos y contiene rúbrica y criterios de corrección. Registra tus resultados de manera privada en el registro del curso; la disponibilidad del material no significa que hayas aprobado la clase.

## 22. Formulario y errores frecuentes

| Concepto | Fórmula / condición |
|---|---|
| Diferenciabilidad total | $F(a+h)=F(a)+Jh+o(\|h\|)$ |
| Gradiente columna | $\nabla f=J_f^T$ |
| Derivada direccional | $D_uf=\nabla f^Tu$, $\|u\|=1$ |
| Composición | $J_{G\circ F}=J_GJ_F$ |
| Hessiano | $H_f=J_{\nabla f}$, simétrico si $C^2$ |
| Taylor de grado dos | $f(a+h)\approx f(a)+\nabla f^Th+h^THh/2$ |
| Fuerza conservativa | $F=-\nabla U$ |
| Rigidez linealizada | $K=H_U(q_*)$ |
| Divergencia y Laplaciano | $\nabla\cdot v=\operatorname{tr}J_v$, $\Delta f=\operatorname{tr}H_f$ |
| Incertidumbre linealizada | $C_y\approx JC_xJ^T$ |
| Pérdida de mínimos cuadrados | $\nabla L=J_r^Tr/N$ |
| Hessiano de pérdida | $(J_r^TJ_r+\sum_i r_iH_{r_i})/N$ |

Errores a evitar: confundir derivada parcial con total; probar continuidad solamente por ejes; asumir que todas las derivadas direccionales garantizan diferenciabilidad; transponer Jacobianos sin revisar dimensiones; olvidar el factor $1/2$ de Taylor; clasificar un punto que no es estacionario mediante Hessiano; declarar mínimo cuando el Hessiano es semidefinido; creer que un paso numérico arbitrariamente pequeño es exacto; usar grados en fórmulas trigonométricas que requieren radianes; comparar sensibilidades de parámetros con unidades distintas sin normalización; confundir un residuo pequeño con recuperación física fiable; utilizar ruido de prueba para seleccionar hiperparámetros.

## 23. Glosario y lectura posterior

| Inglés | Español y significado |
|---|---|
| Difference quotient | Cociente incremental, tasa promedio |
| Differentiability | Diferenciabilidad, existencia de aproximación lineal |
| Gradient | Gradiente, representación de la derivada escalar |
| Jacobian | Jacobiano, matriz de la aplicación derivada |
| Hessian | Hessiano, derivada del gradiente |
| Chain rule | Regla de la cadena, composición de derivadas |
| Taylor remainder | Resto de Taylor, error de aproximación |
| Directional derivative | Derivada direccional |
| Critical point | Punto crítico; aquí estacionario interior si gradiente nulo |
| Saddle point | Punto de silla |
| Sensitivity | Sensibilidad a perturbaciones |
| Finite differences | Diferencias finitas |
| Automatic differentiation | Diferenciación automática, tema siguiente |

Al terminar, explica sin apuntes por qué una derivada es una transformación lineal local, por qué el gradiente es perpendicular a niveles y cómo el Hessiano determina las frecuencias linealizadas de un sistema conservativo. Si puedes derivar la pérdida de mínimos cuadrados, sus dimensiones y su curvatura, ya dispones de los prerrequisitos para la Clase 10: diferenciación matricial, regla de la cadena y diferenciación automática. Consulta las [referencias](referencias.md) para organizar la lectura adicional.
