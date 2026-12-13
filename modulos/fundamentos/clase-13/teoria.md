# Clase 13. Fundamentos de probabilidad y teorema de Bayes

**IRBIS ML · Módulo I · Unidad 5 · Edición universitaria extendida**

## 0. Ruta de aprendizaje

En las clases anteriores ajustamos modelos físicos minimizando una función de pérdida. Ahora estudiaremos cómo describir la incertidumbre que afecta a las observaciones, parámetros y predicciones. La probabilidad no sustituye las leyes físicas: especifica un modelo para aquello que desconocemos o que varía entre realizaciones. El objetivo de esta clase es aprender a construir dicho modelo y razonar correctamente a partir de observaciones parciales.

Dedica 3 horas a las secciones 1–7, 3 horas a las secciones 8–14, 2 horas a las aplicaciones 15–19, 3 horas al laboratorio y 1–2 horas a ejercicios y evaluación. Es recomendable realizar los ejemplos primero a mano y después comprobarlos en Python. Prerrequisitos: conjuntos, sumatorias, productos, funciones, arreglos NumPy y razonamiento algebraico. Las distribuciones específicas, momentos y resultados asintóticos se estudiarán en las clases siguientes.

Al terminar deberás poder definir un espacio de probabilidad, distinguir resultado y evento, demostrar propiedades de una medida, contar resultados equiprobables, construir distribuciones conjuntas discretas, calcular probabilidades condicionales, reconocer independencia y aplicar Bayes en sistemas de detección. Deberás justificar los supuestos de cada cálculo y distinguir un posterior de una frecuencia de aciertos.

Lectura principal: Deisenroth, Faisal y Ong, §§6.1–6.3; Casella y Berger, §§1.1–1.3; Ahn, capítulo 2. Las aplicaciones a detectores, inferencia secuencial, decisiones y simulaciones son elaboraciones didácticas propias. Véanse las [referencias](referencias.md) para localizar las lecturas.

## 1. Del fenómeno físico a la incertidumbre

Considera la medición de un voltaje constante. Si el modelo ideal afirma que el voltaje es $V_0$, dos observaciones pueden diferir por ruido electrónico, resolución del instrumento, deriva térmica o variaciones de alimentación. Una descripción posible es $V=V_0+\epsilon$. Aquí $V_0$ es el valor del modelo y $\epsilon$ es una cantidad aleatoria cuyo comportamiento debemos especificar. No significa que toda diferencia sea ruido independiente ni que una distribución gaussiana sea automáticamente correcta.

En otros fenómenos, incluso si las condiciones macroscópicas son idénticas, no se predice cada resultado individual con certeza. Por ejemplo, podemos describir el número de pulsos que registra un detector en un intervalo fijo, sin predecir el instante de cada pulso. La probabilidad representa regularidades del conjunto de posibles observaciones.

Dos interpretaciones útiles son la frecuentista, que relaciona probabilidades con frecuencias relativas en repeticiones comparables, y la bayesiana, que utiliza probabilidades para representar incertidumbre condicionada a la información disponible. Ambas usan el mismo cálculo axiomático; difieren en la interpretación y en cómo se construyen los modelos. En estadística frecuentista un parámetro fijo desconocido no se vuelve aleatorio por el hecho de ser desconocido. En un modelo bayesiano se le asigna una distribución previa como representación explícita de incertidumbre.

No confundas variabilidad aleatoria con incertidumbre sobre el modelo. Un instrumento puede tener fluctuaciones inevitables a su resolución actual, mientras que su calibración desconocida puede reducirse con nuevas mediciones. A veces se usan los nombres aleatoria y epistémica para estas dos clases de incertidumbre, pero la separación depende del modelo y de qué información se considera disponible.

**Ejemplo resuelto 1.** Un contador registra 100 ventanas y encuentra pulsos en 23. La frecuencia observada es $23/100=0.23$. Esta es una estadística del experimento, no una demostración de que la probabilidad poblacional sea exactamente 0.23. Si cambió la temperatura durante la adquisición, puede que las ventanas no sean comparables. Si se superponen temporalmente, pueden compartir pulsos. Antes de calcular una incertidumbre de muestreo se necesita justificar un modelo de dependencia y estabilidad. En la clase 16 se formalizará la conexión con la ley de los grandes números.

## 2. Resultados, eventos y álgebra de conjuntos

Un experimento aleatorio es un procedimiento con resultados posibles especificados. El espacio muestral $\Omega$ contiene todos sus resultados elementales $\omega$. Un evento $A$ es un subconjunto medible de $\Omega$. En un espacio finito puede escogerse como espacio de eventos el conjunto potencia $2^\Omega$. La distinción es esencial: $\omega\in A$ expresa que un resultado pertenece a un evento; $A\subseteq\Omega$ expresa que todos los resultados del evento pertenecen al espacio muestral.

Por ejemplo, para dos ventanas de un detector binario, $\Omega=\{00,01,10,11\}$. El evento «exactamente una alarma» es $A=\{01,10\}$ y «alarma en la primera» es $B=\{10,11\}$. Entonces $A\cap B=\{10\}$, $A\cup B=\{01,10,11\}$ y $A^c=\{00,11\}$. La unión es inclusiva: permite que ocurran ambos eventos. La intersección exige ambos. La diferencia $A\setminus B=A\cap B^c$ exige el primero pero no el segundo.

Dos eventos son disjuntos si su intersección es vacía. Una familia $B_1,\ldots,B_m$ constituye una partición si sus elementos son disjuntos dos a dos y su unión es $\Omega$. Clasificar el estado de una muestra como normal, degradado o fallado puede ser una partición, siempre que las categorías sean exhaustivas y no se solapen. Las alarmas de dos instrumentos no suelen ser una partición: pueden activarse simultáneamente o no activarse.

Las leyes de De Morgan se prueban usando pertenencia. Un resultado pertenece a $(A\cup B)^c$ si no pertenece a $A\cup B$, es decir, no pertenece a $A$ ni a $B$. Esto equivale a pertenecer a $A^c\cap B^c$. Análogamente, $(A\cap B)^c=A^c\cup B^c$. Son herramientas para transformar «al menos uno» en «ninguno» y simplificar cálculos.

**Ejemplo resuelto 2.** Tres canales binarios generan ocho cadenas ordenadas. Si $A$ significa alarma en canal 1 y $B$ alarma en canal 2, $A\cap B=\{110,111\}$. El evento «ninguno de los dos primeros canales se activa» es $\{000,001\}$. Todavía no hemos asignado probabilidades. Contar dos elementos no permite afirmar probabilidad $2/8$ sin equiprobabilidad. Si los canales tienen sensibilidades distintas, esas ocho cadenas pueden tener masas muy diferentes.

## 3. Espacios de probabilidad y axiomas

La formulación moderna usa la terna $(\Omega,\mathcal F,P)$. La colección $\mathcal F$ es una sigma-álgebra: contiene $\Omega$, es cerrada bajo complementos y bajo uniones numerables. Por De Morgan también es cerrada bajo intersecciones numerables. En espacios no numerables esta condición evita tener que asignar probabilidades a subconjuntos arbitrarios para los que no existe una medida adecuada. Aquí nos concentraremos en espacios finitos y en eventos medibles; la teoría de la medida completa queda fuera del alcance.

La función $P:\mathcal F\to[0,1]$ cumple:

1. No negatividad: $P(A)\geq0$.
2. Normalización: $P(\Omega)=1$.
3. Aditividad numerable: si los $A_i$ son disjuntos dos a dos, $P(\bigcup_i A_i)=\sum_i P(A_i)$.

En un espacio finito basta especificar una masa $p_\omega\geq0$ por resultado con $\sum_\omega p_\omega=1$. Definimos $P(A)=\sum_{\omega\in A}p_\omega$. La no negatividad y normalización se siguen directamente; para eventos disjuntos cada resultado de su unión se cuenta exactamente una vez, de modo que se cumple aditividad. Esto construye una medida de probabilidad, no solamente una tabla de números.

**Ejemplo resuelto 3.** En el detector de dos ventanas supón las masas de $00,01,10,11$ iguales a $0.70,0.10,0.15,0.05$. Suman uno y no son negativas. La probabilidad de alarma en la primera ventana es $0.15+0.05=0.20$; en la segunda, $0.10+0.05=0.15$; al menos una, $0.30$. En un modelo independiente, la masa de $11$ debería ser $0.20(0.15)=0.03$, distinta de 0.05. La tabla especifica una dependencia positiva entre ambas alarmas.

## 4. Consecuencias de los axiomas: demostraciones

Primero, $P(\varnothing)=0$: como $\Omega$ y $\varnothing$ son disjuntos, $1=P(\Omega\cup\varnothing)=1+P(\varnothing)$. Segundo, dado que $A\cup A^c=\Omega$ y $A\cap A^c=\varnothing$, se tiene $P(A^c)=1-P(A)$. Tercero, si $A\subseteq B$, entonces $B=A\cup(B\setminus A)$ es unión disjunta. Por lo tanto $P(B)=P(A)+P(B\setminus A)\geq P(A)$, propiedad llamada monotonía. En particular $0\leq P(A)\leq1$.

Para deducir inclusión–exclusión escribe $A\cup B=A\cup(B\setminus A)$ y $B=(A\cap B)\cup(B\setminus A)$, ambas descomposiciones disjuntas. Sustituyendo:

$$
P(A\cup B)=P(A)+P(B)-P(A\cap B).
$$

Para tres eventos se aplica la fórmula a $A\cup B$ y $C$, y después a $(A\cap C)\cup(B\cap C)$, obteniendo

$$
P(A\cup B\cup C)=P(A)+P(B)+P(C)-P(A\cap B)-P(A\cap C)-P(B\cap C)+P(A\cap B\cap C).
$$

Como la intersección tiene probabilidad no negativa, $P(A\cup B)\leq P(A)+P(B)$. Por inducción se deduce la cota de la unión para un número finito de eventos. Para una familia numerable disjuntizamos mediante $D_i=A_i\setminus\bigcup_{j<i}A_j$, de modo que los $D_i$ son disjuntos, tienen la misma unión y $P(D_i)\leq P(A_i)$. Así $P(\bigcup_i A_i)\leq\sum_iP(A_i)$. Esta cota no exige independencia.

De la fórmula de unión y su cota superior 1 se deducen las cotas de Fréchet:

$$
\max(0,P(A)+P(B)-1)\leq P(A\cap B)\leq\min(P(A),P(B)).
$$

La cota superior es monotonía. El límite inferior permite estudiar qué coincidencias son posibles cuando conocemos solo las probabilidades marginales. No hay una única probabilidad conjunta determinada por las marginales.

**Ejemplo resuelto 4.** Si dos alarmas tienen probabilidades 0.2 y 0.3, su coincidencia está entre 0 y 0.2. La hipótesis independiente da 0.06, pero no es consecuencia de las marginales. La probabilidad de al menos una está entre 0.3 y 0.5. Si se exige que el sistema tenga una probabilidad total de falsa alarma inferior a 0.01, una manera conservadora es asignar cotas individuales cuya suma no supere 0.01. Esto es útil cuando desconocemos la dependencia y no queremos inventarla.

## 5. Conteo: cuándo se puede dividir casos favorables entre posibles

Si $\Omega$ es finito y todos sus $n$ resultados tienen igual masa, cada resultado pesa $1/n$, por lo que $P(A)=|A|/n$. La uniformidad es una hipótesis física o de diseño; no se deduce del hecho de que haya $n$ resultados. Para construir el modelo de conteo, el principio multiplicativo afirma que si una elección admite $m$ posibilidades y cada una de ellas admite $n$ continuaciones, existen $mn$ pares ordenados. Se generaliza a más etapas.

El factorial $n!=n(n-1)\cdots1$ cuenta ordenamientos de $n$ objetos distinguibles, y $0!=1$. Si seleccionamos $k$ distintos de $n$ con orden, tenemos $n(n-1)\cdots(n-k+1)=n!/(n-k)!$. Si el orden no importa, cada conjunto fue contado $k!$ veces, y por tanto

$$
\binom nk=\frac{n!}{k!(n-k)!}.
$$

La identidad de Pascal $\binom nk=\binom{n-1}{k-1}+\binom{n-1}{k}$ se prueba separando los grupos que contienen un objeto distinguido de los que no lo contienen. Con reemplazo y orden existen $n^k$ cadenas, pues en cada etapa se tienen nuevamente $n$ opciones. Sin reemplazo las elecciones posteriores dependen de las anteriores. El conteo es exacto; usar flotantes para factoriales grandes es innecesario. Python dispone de `math.comb` para enteros.

**Ejemplo resuelto 5.** De 12 sensores, 3 tienen defecto. Se eligen 4 sin reemplazo, de forma uniforme entre todos los subconjuntos de tamaño 4. La cantidad total es $\binom{12}{4}=495$. Para exactamente un defectuoso hay $\binom31\binom93=3(84)=252$ grupos. La probabilidad es $252/495=28/55\approx0.50909$. Para ninguno hay $\binom94=126$; para al menos uno, $1-126/495=41/55\approx0.74545$. Esta última vía evita sumar varios casos. La clase 14 estudiará la distribución hipergeométrica como generalización de este razonamiento.

En física estadística el mismo conteo aparece al distribuir partículas distinguibles entre dos estados. No debe trasladarse automáticamente a partículas indistinguibles: allí cambian las reglas de conteo de microestados y las hipótesis físicas.

## 6. Variables aleatorias y distribuciones discretas

Una variable aleatoria $X$ es una función medible $X:\Omega\to\mathbb R$. El azar está en el resultado $\omega$; la función asigna un valor determinado a cada resultado. La ley de $X$ se obtiene trasladando la probabilidad del espacio muestral al conjunto de valores: $P_X(C)=P(\{\omega:X(\omega)\in C\})$. Para un espacio discreto se usa la función de masa $p_X(x)=P(X=x)$, que es no negativa y suma uno.

Retomando el ejemplo 3, si $X$ es el número de alarmas en dos ventanas, $p_X(0)=0.70$, $p_X(1)=0.25$ y $p_X(2)=0.05$. Los resultados 01 y 10 son distintos aunque ambos produzcan $X=1$. Al sumar sus masas perdemos información sobre el orden: la variable es un resumen del resultado experimental. En un sistema de ML elegir las características significa decidir qué información conservar y qué descartar. El resumen es apropiado solamente si es suficiente para la pregunta científica que se quiere responder (la suficiencia estadística formal se estudiará más adelante).

En un modelo continuo no se debe tratar una densidad como una probabilidad puntual. Si una variable tiene densidad $f$, la probabilidad de un intervalo se calcula integrando $f$ sobre dicho intervalo. Puede ocurrir que $P(X=x)=0$ para cada valor individual aunque $P(X\in\mathbb R)=1$: la aditividad axiomática es numerable, no una suma arbitraria sobre un conjunto no numerable. Las densidades pueden superar 1 y tienen unidades inversas a las de la variable. Estos conceptos se desarrollarán rigurosamente en la siguiente clase.

## 7. Distribución conjunta, marginal y condicional

Sean $X$ e $Y$ discretas. La distribución conjunta $p_{XY}(x,y)$ asigna una masa a cada par. Su normalización es $\sum_x\sum_y p_{XY}(x,y)=1$. La marginal $p_X(x)=\sum_y p_{XY}(x,y)$ se deduce descomponiendo el evento $\{X=x\}$ como unión disjunta de $\{X=x,Y=y\}$. Marginalizar significa eliminar una coordenada sumando sobre ella, no fijarla en su valor más probable.

Supón que una muestra puede estar en estado normal $N$ o alterado $D$ y su alarma puede estar apagada $-$ o encendida $+$. La tabla conjunta siguiente es un modelo sintético:

| Estado | Alarma + | Alarma - | Marginal |
|---|---:|---:|---:|
| $N$ | 0.049 | 0.931 | 0.98 |
| $D$ | 0.018 | 0.002 | 0.02 |
| Marginal | 0.067 | 0.933 | 1 |

La probabilidad de $D$ y alarma positiva es 0.018. La de alarma positiva, sin saber el estado, es 0.067. Si se conoce el estado $D$, debe dividirse 0.018 por la masa total de esa fila, 0.02. Si se conoce la alarma positiva, debe dividirse por 0.067. La misma celda conduce a dos probabilidades condicionales diferentes.

## 8. Probabilidad condicional: una nueva medida

Para $P(B)>0$, se define

$$
P(A\mid B)=\frac{P(A\cap B)}{P(B)}.
$$

La información $B$ elimina los resultados fuera de $B$ y renormaliza la masa restante. Prueba de que $Q(A)=P(A\mid B)$ es una probabilidad: $Q(A)\geq0$ por no negatividad de $P$; $Q(\Omega)=P(B)/P(B)=1$; para $A_i$ disjuntos, los $A_i\cap B$ también son disjuntos. Luego $Q(\bigcup A_i)=\sum Q(A_i)$. Podemos aplicar a $Q$ todos los resultados de las secciones anteriores. En particular $P(A^c\mid B)=1-P(A\mid B)$.

No existe un valor determinado por esta fórmula si $P(B)=0$. En modelos continuos pueden definirse distribuciones condicionales mediante densidades o construcciones más generales, pero no dividiendo dos ceros. Para nuestros experimentos discretos solo condicionaremos sobre eventos de probabilidad positiva.

**Ejemplo resuelto 6.** Con la tabla anterior, $P(+\mid D)=0.018/0.02=0.9$. En cambio $P(D\mid+)=0.018/0.067=18/67\approx0.26866$. Una sensibilidad de 90% no significa que una alarma positiva tenga una probabilidad de 90% de corresponder al estado alterado. Las falsas alarmas son frecuentes en valor absoluto debido a que el estado normal es muy común. Este fenómeno de tasa base será central en la sección 12.

## 9. Regla del producto y cadenas de eventos

Reordenando la definición, $P(A\cap B)=P(A\mid B)P(B)=P(B\mid A)P(A)$ cuando las probabilidades condicionantes son positivas. Esta identidad permite pasar de probabilidades condicionales modeladas a una conjunta. Generalizando por inducción:

$$
P(A_1\cap\cdots\cap A_n)=P(A_1)\prod_{j=2}^n P(A_j\mid A_1\cap\cdots\cap A_{j-1}).
$$

Para la prueba, toma $B=A_1\cap\cdots\cap A_{n-1}$ y aplica la regla a $A_n\cap B$; luego usa el resultado de $n-1$ eventos. Se requiere que los eventos de condicionamiento de la cadena tengan probabilidad positiva. Si alguno tiene masa cero, la probabilidad de la intersección final es cero por monotonía, aunque alguna condicional no se defina.

**Ejemplo resuelto 7.** Una muestra contiene 3 piezas alteradas y 7 normales. Se extraen tres sin reemplazo. La probabilidad de obtener las tres alteradas es $(3/10)(2/9)(1/8)=1/120$. Si se repusiera cada pieza, sería $(3/10)^3=0.027$. Las dos fórmulas representan experimentos distintos. Para exactamente dos alteradas sin reemplazo se cuentan $\binom32\binom71/\binom{10}3=21/120=0.175$. La probabilidad de una secuencia particular como alterada, alterada, normal es $0.3(2/9)(7/8)=7/120$. Las tres permutaciones tienen la misma probabilidad por simetría de la selección uniforme, no por independencia.

## 10. Teorema de la probabilidad total

Sea $B_1,\ldots,B_m$ una partición de $\Omega$ con masas positivas. Para cualquier $A$, $A=\bigcup_j(A\cap B_j)$. Los términos de la unión son disjuntos; por aditividad y regla del producto:

$$
P(A)=\sum_{j=1}^mP(A\mid B_j)P(B_j).
$$

El resultado expresa que la probabilidad marginal de observar algo es un promedio ponderado de las probabilidades condicionales según el mecanismo latente. Si una categoría tiene masa cero, su intersección con $A$ también tiene masa cero; no hace falta definir la condicional correspondiente para sumar las otras categorías.

**Ejemplo resuelto 8.** Tres bancos de detectores aportan 50%, 30% y 20% de las mediciones. Las probabilidades de saturación por banco son 0.01, 0.04 y 0.10. Por probabilidad total, $P(S)=0.5(0.01)+0.3(0.04)+0.2(0.10)=0.037$. Cada contribución, 0.005, 0.012 y 0.020, representa una intersección. El banco tercero aporta más de la mitad de las saturaciones pese a aportar solo un quinto de las mediciones. Este razonamiento es también la base de los modelos de mezcla, en los que observamos una población sin conocer el mecanismo que produjo cada dato.

## 11. Teorema de Bayes: deducción y significado

Por simetría de la intersección, $P(A\mid B)P(B)=P(B\mid A)P(A)$. Si ambas masas son positivas, dividimos por $P(B)$ para obtener la identidad

$$
\boxed{P(A\mid B)=\frac{P(B\mid A)P(A)}{P(B)}}.
$$

Para una partición de hipótesis $H_1,\ldots,H_m$ y evidencia $E$ con probabilidad positiva, aplicamos el teorema total al denominador:

$$
P(H_i\mid E)=\frac{P(E\mid H_i)P(H_i)}{\sum_j P(E\mid H_j)P(H_j)}.
$$

La masa previa o prior $P(H_i)$ describe el conocimiento antes de incorporar $E$. La verosimilitud $P(E\mid H_i)$ especifica el comportamiento del sensor bajo cada hipótesis. La evidencia marginal $P(E)$ normaliza; el posterior $P(H_i\mid E)$ es la distribución actualizada. En una formulación con parámetros continuos la verosimilitud es una función del parámetro para los datos fijos, no necesariamente una densidad normalizada respecto al parámetro. Esta distinción será decisiva al estudiar máxima verosimilitud y MAP.

La suma de los posteriores es uno porque la suma de los numeradores es exactamente el denominador. Si todas las verosimilitudes son iguales y positivas, el posterior coincide con el prior: el dato no discrimina. Si una verosimilitud es cero, su hipótesis recibe posterior cero ante esa evidencia. Si se asignó prior cero, ningún dato con evidencia marginal positiva puede elevarlo; conviene evitar ceros dogmáticos cuando la hipótesis realmente es posible.

**Ejemplo resuelto 9.** Retomemos los tres bancos del ejemplo 8. Si se observa saturación, la probabilidad de que provenga del tercero es $0.020/0.037=20/37\approx0.54054$. Las probabilidades de los otros bancos son $5/37$ y $12/37$. Suman uno. El prior del tercero era 0.20 y ha aumentado porque la saturación es más probable en ese banco. Observar saturación no identifica con certeza el origen; la decisión todavía debe considerar los demás posteriores.

## 12. Tasa base, sensibilidad y falsos positivos

Sea $D$ el estado alterado, $N=D^c$, $\pi=P(D)$, $s=P(+\mid D)$ (sensibilidad) y $f=P(+\mid N)$ (tasa de falsos positivos). La especificidad es $1-f$. La probabilidad de una alarma positiva es $s\pi+f(1-\pi)$. De Bayes:

$$
P(D\mid+)=\frac{s\pi}{s\pi+f(1-\pi)},\qquad P(D\mid-)=\frac{(1-s)\pi}{(1-s)\pi+(1-f)(1-\pi)}.
$$

El primero es el valor predictivo positivo. El valor predictivo negativo es $P(N\mid-)=1-P(D\mid-)$. Estos valores dependen de la prevalencia, a diferencia de sensibilidad y especificidad si las distribuciones condicionales permanecen estables. Un cambio de población puede alterar también las condicionales; por ello no se debe extrapolar sin comprobar el comportamiento del sensor.

**Ejemplo resuelto 10.** En 10 000 muestras representativas de un proceso con $\pi=0.02$, $s=0.9$ y $f=0.05$, se esperan 200 estados alterados: 180 verdaderos positivos y 20 falsos negativos. Entre 9800 normales se esperan 490 falsos positivos y 9310 verdaderos negativos. De las 670 alarmas, 180 son verdaderas: $180/670=0.26866$. El valor predictivo negativo es $9310/9330=0.997856$. Son cantidades esperadas bajo el modelo, no conteos observados obligatorios. La exactitud global esperada es $(180+9310)/10000=0.949$, inferior a la de un clasificador que siempre diga normal (0.98). El clasificador trivial no detecta ningún estado alterado; la exactitud sola es insuficiente.

Para lograr un valor predictivo positivo al menos $q$ con sensibilidad y prevalencia dadas, resolvemos $s\pi\geq q[s\pi+f(1-\pi)]$. Si $0<q<1$ y $0<\pi<1$, se necesita

$$
f\leq \frac{s\pi(1-q)}{q(1-\pi)}.
$$

Con $q=0.8$ y los parámetros anteriores, $f\leq0.00459184$, es decir, especificidad al menos 99.5408%. No significa que se pueda reducir $f$ sin modificar $s$: al cambiar el umbral ambos suelen variar. El diseño debe basarse en datos de calibración independientes y una curva de desempeño, no en ajustar el umbral usando el conjunto de prueba.

## 13. Independencia de eventos

La definición simétrica es $P(A\cap B)=P(A)P(B)$. Cuando $P(B)>0$, equivale a $P(A\mid B)=P(A)$, como se ve dividiendo ambos lados por $P(B)$. Esta definición funciona incluso con eventos de probabilidad cero. Si $P(A)>0$, también equivale a $P(B\mid A)=P(B)$.

Demostremos que la independencia de $A$ y $B$ implica la de $A$ y $B^c$. Se tiene $P(A\cap B^c)=P(A)-P(A\cap B)=P(A)[1-P(B)]=P(A)P(B^c)$. Intercambiando los papeles se deduce independencia de complementos en ambos eventos. No debe confundirse independencia con disjunción: si $A$ y $B$ son disjuntos y ambos tienen probabilidad positiva, su intersección vale cero mientras su producto es positivo; por tanto son dependientes.

Para una familia de $n$ eventos, independencia mutua significa que para todo subconjunto no vacío de índices, la probabilidad de la intersección es el producto de sus masas. Basta exigirlo para subconjuntos con al menos dos índices, pues para uno es una identidad. Exigir solamente todas las intersecciones de dos elementos define independencia por pares, que es más débil.

**Ejemplo resuelto 11.** Sean dos bits independientes y uniformes $U,V$. Define $A=\{U=1\}$, $B=\{V=1\}$ y $C=\{U\ne V\}$. Cada evento tiene masa 1/2. Cada intersección de dos tiene masa 1/4 (enumerar 00,01,10,11). Pero $A\cap B\cap C=\varnothing$ y $P(A)P(B)P(C)=1/8$. La familia es independiente por pares pero no mutuamente. En un circuito digital la salida XOR produce exactamente esta dependencia estructural. Las correlaciones por pares no describen toda la estructura probabilística de un sistema.

## 14. Independencia condicional y causas comunes

Dados $P(H)>0$, decimos que $A$ y $B$ son independientes condicionados a $H$ si $P(A\cap B\mid H)=P(A\mid H)P(B\mid H)$. No se deduce independencia marginal ni al revés. Si $H$ es una variable categórica, se exige la igualdad en cada estado de masa positiva. Al marginalizar sobre $H$, la conjunta se convierte en una mezcla de productos y no generalmente en un producto de mezclas.

**Ejemplo resuelto 12.** Dos ventanas de medición comparten un estado de ruido ambiental $Z$, que es tranquilo con probabilidad 0.9 y ruidoso con probabilidad 0.1. Condicionado al ambiente, las alarmas falsas son independientes, cada una con probabilidad 0.01 en el ambiente tranquilo y 0.4 en el ruidoso. Cada ventana tiene probabilidad marginal $f=0.9(0.01)+0.1(0.4)=0.049$. La probabilidad de dos falsas alarmas es $0.9(0.01)^2+0.1(0.4)^2=0.01609$. Si multiplicáramos las marginales obtendríamos $0.049^2=0.002401$, una subestimación de unas 6.70 veces.

En general, cuando las probabilidades condicionadas son iguales a un valor $f_Z$ para ambas ventanas, la diferencia $P(A\cap B)-P(A)P(B)=E(f_Z^2)-[E(f_Z)]^2$ es la varianza de $f_Z$, no negativa. La identidad se obtiene expandiendo las sumas de probabilidad total; no requiere que el detector tenga una dependencia directa entre ventanas. La causa común es suficiente. En la clase 15 formalizaremos la esperanza y covarianza. En ML, ignorar la agrupación por sensor o sesión produce fuga de información y evaluaciones artificialmente optimistas.

Una dependencia también puede aparecer al seleccionar datos según un efecto común. Por ejemplo, sean $U,V$ bits independientes equiprobables y retengamos solo casos con $U\lor V=1$. Los casos 01,10,11 quedan equiprobables. Condicionado a la selección, $P(U=1)=P(V=1)=2/3$ y $P(U=1,V=1)=1/3\ne4/9$. Seleccionar datos por una alarma conjunta modifica el modelo. Esta observación conecta con los grafos probabilísticos que estudiaremos en unidades posteriores; no autoriza inferencias causales solo a partir de una tabla.

## 15. Actualización secuencial, odds y razones de verosimilitud

La forma de odds para una hipótesis binaria se obtiene dividiendo los posteriores de $D$ y $N$:

$$
O(D\mid E)=\frac{P(D\mid E)}{P(N\mid E)}=\underbrace{\frac{P(E\mid D)}{P(E\mid N)}}_{LR(E)}\frac{P(D)}{P(N)}.
$$

La razón de verosimilitud $LR$ indica cuánto multiplica el dato las odds previas. Si $LR>1$ favorece $D$; si $LR<1$ favorece $N$. No es una probabilidad y puede superar 1. Con evidencias $E_1,\ldots,E_n$, la regla de la cadena da una razón conjunta como producto de razones condicionadas a los datos previos. Solo bajo independencia condicional mutua dado cada estado podemos utilizar el producto de razones marginales condicionadas al estado.

**Ejemplo resuelto 13.** Si $\pi=0.02$, $s=0.9$ y $f=0.05$, las odds previas son $1/49$. Una alarma positiva tiene $LR=18$, y las odds posteriores son $18/49$. Se recupera la probabilidad dividiendo odds entre uno más odds: $18/67$. Dos alarmas independientes dado el estado dan odds $324/49$ y posterior $324/373\approx0.86863$. Una positiva y una negativa dan $LR=18(0.1/0.95)$ y odds $36/931$, posterior $36/967\approx0.03723$. El orden de las observaciones no cambia el producto en este modelo, pero la dependencia exige condicionar cada nuevo factor al historial.

En experimentos largos los productos de probabilidades pueden desbordar hacia cero en coma flotante. Si todas son positivas se acumulan log-odds: $\ell=\log O$, $\ell_{nuevo}=\ell_{viejo}+\log LR$. La probabilidad se obtiene mediante $p=1/(1+e^{-\ell})$. Para evitar desbordamiento cuando $\ell<0$, usa la forma equivalente $e^\ell/(1+e^\ell)$ o `scipy.special.expit`. Para varias hipótesis, calcula $a_i=\log P(H_i)+\log P(E\mid H_i)$ y normaliza con $e^{a_i-m}/\sum_j e^{a_j-m}$, donde $m=\max a_j$. Si todos son $-\infty$, la evidencia es imposible bajo el modelo y se debe detectar el error, no devolver una distribución arbitraria.

## 16. Aplicación a detección acústica: hipótesis y evidencia

Consideremos un problema de investigación de física experimental: determinar si una señal acústica de una planta es compatible con dos condiciones hídricas. El estado $D$ representa déficit hídrico y $N$ representa riego normal. Definimos una alarma por una característica de la señal (por ejemplo, energía en una ventana). El umbral y sus unidades deben fijarse con datos de calibración; aquí la salida ya es binaria y todas las probabilidades son sintéticas. No se afirma que una señal acústica identifique por sí sola el estado hídrico de una planta real.

Un protocolo ilustrativo: calibrar con plantas de estado conocido, separar por planta y sesión para prevenir dependencia entre entrenamiento y prueba, definir el procesamiento de la señal sin mirar las etiquetas de prueba, estimar sensibilidad y tasa de falsas alarmas, y especificar la prevalencia de la población objetivo. Los estados reales pueden ser continuos y los rótulos de riego no equivaler exactamente al estado hídrico interno; el modelo binario es solo una primera aproximación. Harían falta controles sobre ruido, contacto del sensor, temperatura, especie, etapa de desarrollo, tamaño muestral y una medida independiente del estado hídrico antes de defender una conclusión experimental.

Supongamos $P(D)=0.1$, $P(+\mid D)=0.8$, $P(+\mid N)=0.1$. Con una alarma, el posterior es $0.08/(0.08+0.09)=8/17\approx0.47059$. Si dos ventanas fuesen condicionalmente independientes dado el estado, el posterior ante dos alarmas sería $0.064/(0.064+0.009)=64/73\approx0.87671$. Pero si existe ruido común, la conjunta de falsas alarmas puede superar $0.1^2$ y el posterior correcto será menor. El laboratorio E explora precisamente esta discrepancia mediante un ambiente latente.

Una advertencia sobre diseño experimental: si el investigador impone 50% de plantas con déficit y 50% con riego normal, ese prior describe el diseño, no necesariamente la frecuencia de déficit en un entorno agrícola. Se puede estimar el comportamiento condicionado al estado en el experimento, pero el posterior operativo requiere un prior apropiado al uso final. Esto no es un argumento para escoger un prior a conveniencia; debe explicarse y analizar su sensibilidad.

## 17. Decisión bajo incertidumbre: posterior y costo

La probabilidad posterior no es una decisión. Sea $p=P(D\mid E)$. Si declaramos $D$ cuando en realidad ocurre $N$, sufrimos costo $C_{FP}>0$; si declaramos $N$ cuando ocurre $D$, costo $C_{FN}>0$. Tomando costo cero para aciertos, el riesgo condicional de declarar $D$ es $C_{FP}(1-p)$ y el de declarar $N$ es $C_{FN}p$. Elegir el menor implica declarar $D$ si

$$
p>\frac{C_{FP}}{C_{FP}+C_{FN}}.
$$

En igualdad ambos riesgos coinciden. Para costos iguales el umbral es 1/2. Si omitir un evento físico tiene costo alto, el umbral disminuye. La deducción usa costos constantes y dos acciones; no incluye costos de adquirir otra medición ni errores de estimación del posterior. Si se permite la acción «repetir medición», debe incorporarse su riesgo y el valor informativo esperado, tema de teoría de decisión.

**Ejemplo resuelto 14.** Con posterior $8/17$, costo de falsa alarma 1 y de omisión 4, el umbral es $1/5=0.2$. Los riesgos son $9/17\approx0.5294$ y $32/17\approx1.8824$. En este modelo se elige investigar la alarma. Con costos iguales se elegiría normal. Ninguna de las dos decisiones altera el posterior: cambió el objetivo de decisión. El laboratorio F compara estas políticas en datos sintéticos de prueba, no utiliza el conjunto de prueba para elegir el umbral.

## 18. Simulación Monte Carlo y estimación empírica

Para verificar un modelo discreto, se generan resultados según sus masas. Para un evento $A$, la frecuencia simulada $\hat P(A)=n_A/n$ estima $P(A)$ bajo repeticiones independientes del modelo. Un estimador de una condicional es $n_{A\cap B}/n_B$ cuando $n_B>0$. Si ningún resultado satisface $B$, la estimación no está definida. No debe sustituirse por cero: eso confunde falta de información con ausencia del evento.

En una simulación generativa de un detector primero se genera $H$ con su prior, después la observación con su distribución condicionada a $H$. Para dos ventanas con ambiente compartido, se genera $Z$ una sola vez por par de ventanas, no dos veces. Escribir el generador de esta manera hace visibles las hipótesis y permite comprobar la conjunta frente a las predicciones teóricas. El laboratorio usa `np.random.default_rng` con semillas explícitas y comprobaciones numéricas con tolerancias. Cambiar la semilla cambia las frecuencias, no la fórmula matemática.

Si un evento tiene probabilidad $p=10^{-5}$, en 10 000 simulaciones independientes la probabilidad de observarlo al menos una vez es $1-(1-p)^{10000}\approx0.09516$. Es muy probable no observarlo, aunque sea posible. La simulación ingenua de eventos raros exige muestras grandes o técnicas de varianza reducida (se estudiarán más adelante). Para calcular esta expresión de forma estable se usa `-expm1(n*log1p(-p))`, que evita restar números casi iguales.

## 19. Conexión con ML: clasificación generativa y calibración

Un clasificador generativo representa $p(x\mid H_i)$ y $P(H_i)$, y calcula el posterior con Bayes. En Naive Bayes se aproxima la verosimilitud por un producto de términos por característica bajo independencia condicional. Esta hipótesis simplifica el cálculo, pero puede exagerar la información cuando las características comparten ruido o se derivan de una misma señal. En cambio, un clasificador discriminativo modela directamente la frontera o el posterior, como se verá con regresión logística. Ambos requieren evaluación independiente.

Una predicción de probabilidad bien calibrada significa que, entre casos con predicción similar a $p$, la proporción observada de positivos se aproxima a $p$, bajo condiciones de muestreo apropiadas. Esta propiedad es distinta de la exactitud o capacidad de ordenar ejemplos. Un modelo puede clasificar muy bien y dar probabilidades demasiado extremas. La pérdida cuadrática para una predicción probabilística binaria (Brier) es $(p-y)^2$. Si el verdadero posterior es $q$, su riesgo condicional es $q(1-p)^2+(1-q)p^2=(p-q)^2+q(1-q)$. El único mínimo se obtiene en $p=q$, lo que justifica evaluar probabilidades y no solo decisiones. La log-pérdida y entropía se desarrollarán en la clase 20.

## 20. Laboratorios, proyecto y estrategia de verificación

Realiza el [laboratorio](laboratorio.ipynb) en orden. A verifica axiomas mediante enumeración y grafica masas de conteo. B construye una tabla conjunta y reproduce Bayes por simulación; C estudia tasa base y métricas; D analiza actualización secuencial estable; E compara dependencia marginal con independencia condicional en un detector acústico sintético; F evalúa decisiones y calibración. Cada práctica contiene un objetivo, una predicción analítica, código y una comprobación. No confundas el resultado de Monte Carlo con un dato experimental real.

Proyecto: diseña un protocolo simulado de detección física con tres estados del objeto y dos sensores. Define un espacio finito y una tabla de verosimilitudes conjunta por estado, verifica normalización, construye el modelo generativo y calcula los posteriores para las cuatro observaciones posibles. Incluye un caso independiente condicionado al estado y otro con dependencia. Simula al menos 50 000 observaciones, compara frecuencias y posteriores analíticos, y presenta una decisión bajo costos especificados. Añade un análisis de sensibilidad al prior y explica qué se necesitaría para estimar las probabilidades en un experimento real. No interpretes tus resultados como validación de un instrumento.

## 21. Formulario matemático y errores frecuentes

| Concepto | Fórmula o condición |
|---|---|
| Complemento | $P(A^c)=1-P(A)$ |
| Unión | $P(A\cup B)=P(A)+P(B)-P(A\cap B)$ |
| Condicional | $P(A\mid B)=P(A\cap B)/P(B)$, $P(B)>0$ |
| Total | $P(E)=\sum_iP(E\mid H_i)P(H_i)$ |
| Bayes | $P(H_i\mid E)=P(E\mid H_i)P(H_i)/P(E)$ |
| Independencia | $P(A\cap B)=P(A)P(B)$ |
| Odds | $O_{post}=LR\,O_{prior}$ |
| Decisión binaria | $p>C_{FP}/(C_{FP}+C_{FN})$ |

Errores que debes detectar: dividir por cero al condicionar; asumir equiprobabilidad por contar resultados; confundir evento disjunto con independiente; confundir $P(D\mid+)$ con $P(+\mid D)$; multiplicar probabilidades sin justificar independencia; confundir masa y densidad; convertir una frecuencia de entrenamiento en prior universal; usar datos de prueba para ajustar umbrales; interpretar una simulación como evidencia experimental. En cada caso vuelve a la definición del espacio, las hipótesis y el mecanismo de observación.

## 22. Glosario y evaluación

| Inglés | Español |
|---|---|
| Sample space | Espacio muestral |
| Event | Evento o suceso |
| Probability measure | Medida de probabilidad |
| Random variable | Variable aleatoria |
| Joint / marginal | Conjunta / marginal |
| Conditional independence | Independencia condicional |
| Prior / likelihood / posterior | Previa / verosimilitud / posterior |
| Evidence | Evidencia marginal |
| Base rate | Tasa base |
| Odds / likelihood ratio | Odds o razón de probabilidades / razón de verosimilitud |
| False positive rate | Tasa de falsos positivos |
| Calibration | Calibración |

Resuelve los [ejercicios](ejercicios.ipynb) sin mirar las [soluciones](soluciones.ipynb). Realiza después la [evaluación](evaluacion.md), sobre 20 puntos. La publicación de esta clase no implica que la hayas aprobado: registra tus resultados reales en el progreso privado. En la Clase 14 formalizaremos las funciones de masa y densidad, distribución acumulada, transformaciones simples y distribuciones discretas y continuas habituales.
