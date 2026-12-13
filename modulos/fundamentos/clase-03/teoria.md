# Clase 03 · Computación científica con NumPy

**IRBIS ML · Módulo I · Unidad 2 · Nivel universitario (Física).** Duración sugerida: 10 h (3 h teoría, 2 h ejercicios, 3 h laboratorio, 1 h proyecto, 1 h evaluación). Edición universitaria extendida. Prerrequisitos: [Clase 02](../clase-02/teoria.md), funciones, bucles y listas de Python. No se requiere GPU.

## 0. Objetivos y ruta de estudio

Al finalizar podrás construir arreglos con dimensiones y tipos explícitos, seleccionar datos por índices y máscaras, transformar ejes, aplicar broadcasting y reducciones, distinguir productos elemento a elemento y matriciales, interpretar normas y generar datos sintéticos reproducibles. Aplicaremos estas herramientas a un ensamble de osciladores, a la energía de partículas y a la estimación de gravedad de la clase 01.

La organización sigue Zhang et al., *Dive into Deep Learning*, §§2.1 y 2.3; las operaciones matriciales y normas se apoyan en Deisenroth et al., §§2.2, 3.1–3.3, y la interpretación geométrica en Ananthaswamy, cap. 2. Zhang utiliza PyTorch en los pasajes consultados; las implementaciones NumPy y los experimentos físicos son adaptaciones propias. Consulta [referencias](referencias.md).

### Cómo estudiar esta clase

El objetivo no es memorizar funciones de una biblioteca, sino traducir un problema matemático a una representación computacional inequívoca. En cada cálculo identifica qué significa un elemento, cuáles son sus unidades, qué cantidad representa cada eje, cuál es el resultado esperado y cómo lo comprobarás. Una matriz que contiene números correctos pero tiene los ejes intercambiados puede producir resultados erróneos sin que Python muestre una excepción. Es un tipo de error más peligroso que un error de sintaxis porque el código se ejecuta y las gráficas pueden parecer razonables.

Distribuye las diez horas sugeridas así: tres horas de teoría y deducciones, dos horas de problemas a mano, tres horas de laboratorios, una hora de proyecto y una hora de evaluación. Antes de ejecutar un ejemplo, escribe sus dimensiones y predice al menos un elemento de salida. Luego utiliza `assert`, `np.testing.assert_allclose` o una comparación con una solución conocida. Finalmente explica la interpretación física. Puedes trabajar en varias sesiones; los notebooks se ejecutan con el entorno ya instalado en la Clase 02.

## 1. Del modelo escalar al cálculo con arreglos

En caída libre desde el reposo, tomando positivo hacia abajo y suponiendo g constante y ausencia de rozamiento,

$$y(t)=\frac12gt^2.$$

Si hay N instantes, el modelo genera un vector de N predicciones. La operación cuadrado es componente a componente; no es un producto escalar.

```python
import numpy as np

g = 9.81  # m/s²
t = np.linspace(0, 2, 5)  # s
posicion = 0.5*g*t**2
print(t, posicion)
```

Para t = [0, 0.5, 1, 1.5, 2] s, se obtiene y = [0, 1.22625, 4.905, 11.03625, 19.62] m. Una lista Python almacena referencias a objetos; `ndarray` es un arreglo N-dimensional de elementos de tipo homogéneo (salvo tipos como object o estructuras especializadas). La forma y el tipo numérico permiten que NumPy procese grandes colecciones sin un bucle explícito de Python.

### 1.1. De las leyes a las operaciones elemento a elemento

Considera una partícula que empieza en reposo, con aceleración constante a lo largo de una recta. Por definición, $a=dv/dt$. Integramos entre cero y t: $v(t)-v(0)=gt$. Como $v(0)=0$, obtenemos $v=gt$. Una segunda integración de $v=dy/dt$ da $y(t)-y(0)=gt^2/2$. Tomamos $y(0)=0$. La fórmula representa una familia continua de estados; el ordenador solo guarda una cantidad finita de muestras. No debemos confundir el paso temporal de muestreo con una aproximación de integración: aquí evaluamos la solución exacta en puntos discretos, no integramos una ecuación diferencial por pasos.

Para una entrada $\mathbf t=(t_0,\ldots,t_{N-1})$, escribimos el cuadrado componente a componente como $\mathbf t\odot\mathbf t$. Entonces $\mathbf y=(g/2)(\mathbf t\odot\mathbf t)$. Un producto escalar de t consigo mismo produciría un solo número y destruiría la información temporal. La diferencia entre una operación que conserva la forma y una reducción que la cambia será recurrente en el curso. También debemos distinguir el índice entero i, que no tiene unidades, del tiempo físico $t_i=i\Delta t$ en segundos.

**Ejemplo resuelto 1.** Para tres tiempos 0, 0.5 y 1 s, y una aceleración de 10 m/s², calcula posición y velocidad. La rapidez es (0,5,10) m/s; el desplazamiento es (0,1.25,5) m. La suma de las posiciones, 6.25 m, no representa una posición final ni un desplazamiento recorrido. En cambio, para una partícula que se mueve siempre hacia abajo, la distancia recorrida entre inicio y final es $y_2-y_0=5$ m. El significado del eje determina qué operación tiene sentido.

```python
import numpy as np
t = np.array([0., .5, 1.])
g = 10.
v = g*t
y = g*t*t/2
assert y.shape == v.shape == t.shape
assert np.allclose(y, [0., 1.25, 5.])
```

Esta estrategia se traslada al aprendizaje supervisado: si cada fila de X es una observación, el modelo puede generar una salida por fila. La función de pérdida requiere luego una reducción, normalmente un promedio. Conserva primero las predicciones individuales para poder investigar los errores, antes de comprimirlas a una métrica global.

## 2. Escalares, vectores, matrices y arreglos de orden superior

Un escalar es un número; un vector real de d componentes puede describirse por sus coordenadas; una matriz de m por n elementos posee dos índices. En ML es frecuente disponer una muestra por fila, pero la convención debe documentarse.

$$\mathbf x=(x_1,\ldots,x_d)^\top\in\mathbb R^d,\qquad X\in\mathbb R^{N\times d}.$$

Un arreglo de orden tres permite, por ejemplo, guardar posición en tres coordenadas de P partículas durante T instantes: forma `(T,P,3)`. En aprendizaje profundo se suele llamar tensor a un arreglo multidimensional; en física, un tensor geométrico tiene además propiedades de transformación de componentes bajo cambios de base. No cualquier arreglo es un tensor físico.

| Cantidad | Ejemplo NumPy | shape | ndim | size |
|---|---|---|---:|---:|
| Escalar | `np.array(9.81)` | `()` | 0 | 1 |
| Vector | `np.array([3.,4.])` | `(2,)` | 1 | 2 |
| Matriz | `np.zeros((3,2))` | `(3,2)` | 2 | 6 |
| Serie de partículas | `np.zeros((100,4,3))` | `(100,4,3)` | 3 | 1200 |

`shape` da las longitudes de los ejes, `ndim` su número, `size` el total de elementos. El rango matricial (máximo número de columnas linealmente independientes) no es `ndim`.

### 2.1. Componentes y significado de un eje

En una simulación con dos instantes y tres partículas definimos $R_{ipj}$ como la coordenada j de la partícula p en el instante i. Si las coordenadas son cartesianas y se expresan en metros, todas las entradas tienen unidades compatibles. El triple de índices pertenece a tres conjuntos distintos: tiempo, identificador de partícula y coordenada espacial. Que cada uno pueda indexarse con un entero no permite intercambiar su significado. Una red neuronal que recibe imágenes puede disponer ejes de lote, canal, altura y anchura. La estructura del conjunto de datos es parte del contrato entre el modelo y el algoritmo.

La representación de un vector depende de la base. Si cambiamos la orientación de los ejes cartesianos, sus componentes cambian pero la entidad geométrica y, para bases ortonormales, su magnitud física permanecen. Una matriz de mediciones puede guardar magnitudes heterogéneas y no representar ninguna transformación geométrica. Por ello, hablar de tensores de datos en aprendizaje profundo es una convención computacional, no la afirmación de que cualquier tabla cumple las leyes de transformación tensorial de la física. Estudiaremos esas leyes cuando avancemos en álgebra lineal; por ahora debemos respetar índices y dimensiones.

**Ejemplo resuelto 2.** Supón que se registran las tres componentes de la velocidad de 12 partículas en 501 tiempos. Se necesita un arreglo `(501,12,3)`, con 18 036 elementos. Para `float64` el contenido ocupa 144 288 bytes. Si se añade una segunda magnitud, la posición, podemos guardar otro arreglo de la misma forma. No conviene colocar velocidad y posición juntas y reducir indiscriminadamente todas las componentes: son magnitudes con unidades distintas. Para la rapidez instantánea de cada partícula calculamos $s_{ip}=\sqrt{\sum_j V_{ipj}^2}$, de forma `(501,12)`. La reducción elimina el eje de coordenadas pero conserva el tiempo y la partícula. Para la rapidez media temporal de cada partícula usamos después `s.mean(axis=0)`, de forma `(12,)`. En general, la rapidez media no es la norma de la velocidad media. Una partícula que va y vuelve puede tener desplazamiento neto cero y rapidez media positiva.

## 3. Creación de arreglos y precisión numérica

| Función | Uso |
|---|---|
| `np.array(datos, dtype=float)` | Convertir datos a arreglo |
| `np.zeros((m,n))`, `np.ones((m,n))` | Inicializar |
| `np.full((m,n), c)` | Llenar con c |
| `np.eye(n)` | Identidad |
| `np.arange(0,10,2)` | Inicio incluido, fin excluido (pasos enteros) |
| `np.linspace(0,1,5)` | Cinco puntos con extremos incluidos por defecto |
| `np.empty(shape)` | Reservar memoria sin inicializar sus valores |

Para discretizaciones con paso real conviene fijar número de puntos mediante linspace. Ejemplo: 101 muestras de 0 a 1 s tienen paso 0.01 s. No confundir número de muestras con número de intervalos.

Tipos frecuentes: `int32`, `int64`, `float32`, `float64`, `complex128`, `bool`. Usa `dtype` para inspeccionarlos y `astype` para convertir. El tamaño del contenido de un arreglo denso es `size*itemsize` (atributo `nbytes`); no incluye todos los gastos de administración del objeto. Un millón de float64 ocupa 8 000 000 bytes de datos (aprox. 7.63 MiB). Un millón de float32 ocupa la mitad; la precisión también disminuye. Los enteros de ancho fijo pueden desbordarse. Los flotantes no representan todos los reales exactamente.

```python
x = np.array([0.1, 0.2, 0.3], dtype=np.float64)
print(x.dtype, x.itemsize, x.nbytes)
print(np.finfo(np.float64).eps)
print(np.isclose(0.1+0.2, 0.3))
```

La tolerancia debe elegirse según escala, unidades y propósito. `np.allclose` compara elementos con tolerancias absoluta y relativa; no valida un modelo físico ni equivale a incertidumbre experimental. En cantidades del orden de 10⁻¹⁹, una tolerancia absoluta de 10⁻⁸ sería inaceptablemente grande.

### 3.1. Discretización y errores numéricos

Para una malla uniforme cerrada de N puntos en el intervalo $[a,b]$, hay N−1 intervalos. Si N es mayor que uno, el paso es $h=(b-a)/(N-1)$ y la muestra i es $a+ih$. Para una señal periódica que vamos a representar en un único periodo, suele convenir `endpoint=False`, porque el último punto coincide físicamente con el primero. Entonces $h=(b-a)/N$. Si mezclamos las fórmulas, las frecuencias, las derivadas discretas o las integrales pueden resultar incorrectas. Al calcular una derivada numérica hay que conocer el paso real de la malla; el mero número de muestras no basta.

En memoria un flotante de doble precisión tiene una mantisa de 53 bits de precisión efectiva, incluido el bit implícito de los números normales. El espaciado entre 1 y el siguiente número representable es $2^{-52}$, aproximadamente $2.22\times10^{-16}$. Para precisión simple el espaciado es $2^{-23}\approx1.19\times10^{-7}$. El espaciado depende de la magnitud: epsilon no es un límite absoluto de error para cualquier operación. En torno a $10^8$, el espaciado en `float32` es 8. Así, sumar uno a cien millones puede no modificar el número almacenado. La unidad de redondeo tampoco mide los errores de calibración ni los del modelo físico.

**Ejemplo resuelto 3.** Supón que dos posiciones se han guardado como 100 000 000 m y 100 000 001 m. Su diferencia matemática es 1 m. En simple precisión pueden almacenarse como el mismo número y dar cero. En doble precisión estos enteros son representables exactamente. Si el sensor hubiese redondeado ambas lecturas antes de almacenarlas, convertir después a `float64` no recuperaría la información perdida. La estrategia debe comenzar en el diseño de adquisición, no solo en la conversión final del arreglo.

```python
a = np.array([1e8, 1e8+1], dtype=np.float32)
b = np.array([1e8, 1e8+1], dtype=np.float64)
print(np.diff(a), np.diff(b), np.spacing(a[0]))
assert np.diff(a)[0] == 0 and np.diff(b)[0] == 1
```

En cálculos con números cercanos podemos sufrir cancelación. Para x positivo muy pequeño, el cálculo directo de $\sqrt{1+x}-1$ pierde cifras significativas. Multiplicando por el conjugado algebraico se obtiene

$$\sqrt{1+x}-1=\frac{x}{\sqrt{1+x}+1}.$$

La segunda forma evita la resta de cantidades casi iguales. Con $x=10^{-16}$ en doble precisión, `1+x` redondea a uno y la primera expresión da cero, mientras que la segunda da aproximadamente $5\times10^{-17}$. Esta reformulación no cambia el modelo matemático; cambia su estabilidad numérica. Una mala implementación puede introducir un error que luego un algoritmo de ML interpretaría como señal real. Para una prueba de magnitudes muy pequeñas utiliza tolerancias ajustadas: `np.isclose(a,b,rtol=1e-10,atol=0)` es útil si b no es cero; cerca de cero escoge una tolerancia absoluta basada en la escala esperada.

## 4. Indexación, slicing y selección booleana

```python
X = np.arange(12).reshape(3,4)
# [[0,1,2,3], [4,5,6,7], [8,9,10,11]]
print(X[1,2])      # 6
print(X[:,1])      # [1,5,9] (shape 3,)
print(X[:,1:2])    # shape (3,1)
print(X[1:,:2])    # [[4,5],[8,9]]
print(X[X > 7])    # [8,9,10,11]
```

Un índice entero elimina ese eje, mientras que un slice conserva el eje. Los índices comienzan en cero y el extremo superior de un slice se excluye. Una máscara booleana del mismo shape selecciona los elementos que cumplen una condición; se obtiene un arreglo unidimensional en el ejemplo anterior. Para condiciones vectoriales usa `&`, `|`, `~` con paréntesis, no `and`/`or`.

Aplicación: descartar lecturas no finitas de un sensor y detectar temperaturas fuera del intervalo de calibración. Filtrar es una decisión metodológica; no borres mediciones sin conservar el original ni justificar criterios.

```python
T = np.array([22.1, np.nan, 27.0, 101.0, 23.2])
validas = np.isfinite(T) & (T >= 0) & (T <= 100)
print(T[validas])  # [22.1,27.,23.2]
```

En la Clase 04 estudiaremos el tratamiento de datos faltantes con más profundidad.

### 4.1. Selección de un experimento completo

Considera una tabla de cuatro mediciones y tres canales. Queremos seleccionar filas 0 y 2, y columnas 0 y 1. `X[[0,2],[0,1]]` selecciona pares de índices, no el subbloque rectangular. Para obtener todas las combinaciones utiliza `X[np.ix_([0,2],[0,1])]`. Una selección errónea puede parecer un conjunto pequeño de datos válido; comprueba la forma y los elementos.

```python
X = np.arange(12).reshape(4,3)
print(X[[0,2],[0,1]])           # [0,7]
print(X[np.ix_([0,2],[0,1])])  # [[0,1],[6,7]]
```

El criterio para eliminar observaciones debe aplicarse a las filas alineadas de todos los arreglos. Supón que disponemos de tiempos t, posiciones y, y un indicador de calidad q. Si una posición falta, construimos una máscara de forma `(N,)` e indexamos t e y con la misma máscara. Si filtramos únicamente y, las posiciones dejarán de corresponder a los tiempos. Los datos deben quedar trazables mediante los índices originales. También hay que distinguir una lectura inválida de una observación extrema pero físicamente posible: la segunda puede ser precisamente la más importante del experimento. En la Clase 04 ampliaremos esta auditoría con tablas etiquetadas, tratamiento de ausencias y prevención de fuga de datos.

## 5. Forma, ejes y memoria

`reshape` reorganiza elementos sin cambiar su número; por defecto lee el orden lógico C (el último índice cambia más rápido). `-1` permite inferir un único tamaño. Una transposición permuta ejes: para una matriz `A.T` intercambia filas y columnas; para un arreglo de orden superior `.T` invierte el orden de los ejes. `transpose(1,0,2)` permite elegirlo. `ravel` devuelve un arreglo plano, como vista cuando es posible; `flatten` siempre copia. `np.newaxis` o `None` inserta un eje de tamaño uno.

```python
A = np.arange(24).reshape(2,3,4)
print(A.transpose(1,0,2).shape)  # (3,2,4)
print(A.reshape(6,4).shape)     # (6,4)
a = np.array([3.,4.])
print(a.T.shape)                # (2,), no cambia
print(a[:,None].shape)          # (2,1)
print(a[None,:].shape)          # (1,2)
```

Una vista comparte memoria; una copia es independiente. El slicing básico normalmente devuelve vistas; selección por máscara o índices avanzados produce copias. `reshape` puede devolver una vista o una copia dependiendo de la disposición de memoria; compruébalo, no lo supongas.

```python
a = np.arange(6)
v = a[1:4]
c = v.copy()
v[0] = 99
assert a[1] == 99 and c[0] == 1
print(np.shares_memory(a,v), np.shares_memory(a,c))
```

En una investigación conserva el arreglo original de mediciones y trabaja sobre una copia cuando necesites modificarlo.

### 5.1. Strides, contigüidad y reorganización

Los strides describen el desplazamiento en bytes necesario para avanzar una unidad en cada índice. En una matriz C-contigua de dos filas y tres columnas con elementos `float64`, el índice de fila avanza 24 bytes y el índice de columna 8. Si b es la dirección inicial de memoria, la ubicación lógica del elemento (i,j) es $b+24i+8j$. Al transponer podemos describir los mismos bytes con forma `(3,2)` y strides `(8,24)`. No se necesita trasladar físicamente todos los datos. En un slice con paso 2 el stride se multiplica por 2, y un slice invertido puede tener un stride negativo. Este modelo explica por qué una vista no es necesariamente contigua.

```python
A = np.arange(6, dtype=np.float64).reshape(2,3)
print(A.shape, A.strides, A.flags.c_contiguous)
print(A.T.shape, A.T.strides, A.T.flags.c_contiguous)
print(np.shares_memory(A, A.T))
```

**Ejemplo resuelto 4.** Para `A=[[0,1,2],[3,4,5]]`, `A.reshape(3,2)` da `[[0,1],[2,3],[4,5]]`, mientras que `A.T` da `[[0,3],[1,4],[2,5]]`. Ambas salidas tienen forma `(3,2)` y seis elementos, pero no tienen el mismo significado. Supón que A guarda dos instantes y tres coordenadas. La transposición permite observar cada coordenada en los dos instantes; el reshape mezcla las componentes de los instantes. Por eso no se utiliza reshape para permutar dimensiones. Si una biblioteca requiere datos contiguos, `np.ascontiguousarray` puede crear una copia; no siempre es necesario copiar. Para matrices grandes, las copias repetidas consumen tiempo y memoria, y pueden aumentar el uso de RAM hasta superar la capacidad disponible.

### 5.2. Concatenación, apilamiento y particiones

`np.concatenate([A,B], axis=0)` une dos arreglos sobre un eje existente; todas las demás dimensiones deben coincidir. `np.stack([A,B], axis=0)` crea un eje adicional y exige formas iguales. Si cada arreglo representa una trayectoria `(T,3)`, `stack` crea una colección `(P,T,3)` de P trayectorias, preservando la identidad de cada partícula. `concatenate` sobre el tiempo produciría `(P*T,3)`, una secuencia larga que perdería la separación entre trayectorias. Para dividir datos `np.split` exige divisiones exactas, mientras `np.array_split` permite tamaños desiguales. No uses la división por bloques como partición experimental automáticamente: hay que considerar la dependencia entre mediciones.

## 6. Broadcasting: compatibilidad dimensional

Zhang §2.1.4 introduce el mecanismo que permite operar arreglos de formas compatibles. En NumPy se comparan las dimensiones desde el extremo derecho: cada par debe ser igual o uno de ellos debe valer 1; los ejes ausentes se tratan como 1. El resultado tiene el tamaño compatible de cada eje. Si ambos tamaños son distintos y ninguno vale 1, la operación falla.

| Forma A | Forma B | Resultado |
|---|---|---|
| `(4,3)` | `(3,)` | `(4,3)` |
| `(4,1)` | `(1,3)` | `(4,3)` |
| `(100,5,3)` | `(5,3)` | `(100,5,3)` |
| `(4,3)` | `(4,)` | Incompatible |

Ejemplo manual: a=(1,2,3) como columna y b=(10,20) como fila.

$$a+b=\begin{pmatrix}1\\2\\3\end{pmatrix}+\begin{pmatrix}10&20\end{pmatrix}\ \,\leadsto\,\begin{pmatrix}11&21\\12&22\\13&23\end{pmatrix}.$$

```python
a = np.array([1,2,3])[:,None]
b = np.array([10,20])[None,:]
print(a+b)
```

No se necesita construir manualmente copias repetidas de a y b. El resultado sí puede requerir mucha memoria. Para un conjunto de N velocidades y P masas, no debe confundirse una energía para cada partícula con todas las combinaciones de masas y velocidades. En ML, restar un objetivo de forma `(N,1)` de una predicción `(N,)` produce accidentalmente `(N,N)`. Comprueba que las formas son idénticas antes de calcular una pérdida por muestra.

### 6.1. Derivación del broadcasting para un sistema físico

Supón P masas y T instantes. Para hallar el momento lineal en tres dimensiones disponemos de $V_{ipj}$ y $m_p$. Deseamos $P_{ipj}=m_p V_{ipj}$. La forma de V es `(T,P,3)`. La forma natural de m es `(P,)`. Si multiplicamos directamente, NumPy alineará P con 3, no con el eje de partículas. Para P distinto de 3 aparecerá un error; para P igual a 3, obtendremos un resultado silenciosamente equivocado. Debemos usar `m[None,:,None]`, de forma `(1,P,1)`. Al alinear ejes queda `(T,P,3)` por `(1,P,1)`. Los ejes de tamaño uno se expanden lógicamente sin generar todas las copias de entrada.

**Ejemplo resuelto 5.** En un instante, dos partículas tienen masas 2 y 3 kg y velocidades (1,2,0) y (0,−1,4) m/s. El producto correcto es (2,4,0) y (0,−3,12) kg m/s. Si agregamos un tiempo adicional con velocidades dobles, los momentos se duplican. El cálculo vectorizado debe replicar masa por componente y por instante, no por coordenada de la velocidad. La suma total de momentos en cada instante tiene forma `(T,3)` y representa una propiedad vectorial del sistema. Para sumar energías usaremos otro patrón de reducción: primero sumamos las velocidades al cuadrado sobre el eje espacial, luego multiplicamos por las masas, y finalmente sumamos sobre las partículas.

```python
V = np.array([[[1.,2.,0.],[0.,-1.,4.]],[[2.,4.,0.],[0.,-2.,8.]]])
m = np.array([2.,3.])
P = V*m[None,:,None]
assert P.shape == (2,2,3)
assert np.allclose(P[0], [[2.,4.,0.],[0.,-3.,12.]])
print(P.sum(axis=1))
```

El mismo principio se aplica al preprocesamiento de características. Si X tiene N filas y d columnas, queremos restar una media por columna. La media tiene forma `(d,)` y se alinea automáticamente. Si queremos restar una media por fila, la forma debe ser `(N,1)`. Incluso cuando N=d, las dos operaciones representan problemas diferentes. Cuando haya dudas escribe una tabla de formas y etiqueta explícitamente cada eje antes de programar.

## 7. Reducciones por ejes

Para una matriz de mediciones X con N observaciones y d canales, `axis=0` reduce las observaciones y devuelve un dato por canal; `axis=1` reduce los canales y devuelve un dato por observación. `axis=None` reduce todos los elementos. Con `keepdims=True` se retiene el eje de tamaño uno.

$$\mu_j=\frac1N\sum_{i=1}^N X_{ij},\qquad \mathbf s_i=\sum_{j=1}^d X_{ij}.$$

```python
X = np.array([[1.,2.,3.],[4.,5.,6.]])
print(X.sum(axis=0)) # [5,7,9]
print(X.sum(axis=1)) # [6,15]
print(X.mean(axis=0, keepdims=True).shape) # (1,3)
centrado = X - X.mean(axis=0, keepdims=True)
assert np.allclose(centrado.mean(axis=0),0)
```

Otras reducciones: `min`, `max`, `std`, `argmin`, `argmax`, `any`, `all`. `std(ddof=1)` usa N−1, como en clase 02, si hay al menos dos observaciones. Al sumar coordenadas físicas verifica unidades: una columna en kelvin y otra en pascales no se suman como si fueran una única magnitud. Para estandarizar características, ajusta media y dispersión exclusivamente con datos de entrenamiento; estudiaremos esa técnica en la próxima clase.

### 7.1. Momentos estadísticos como reducciones

Para cada sensor j, con N observaciones, la varianza muestral es

$$s_j^2=\frac{1}{N-1}\sum_i(X_{ij}-\mu_j)^2,\qquad \mu_j=\frac1N\sum_i X_{ij}.$$

El proceso tiene tres etapas: reducir el eje de observaciones para obtener d medias; restar por broadcasting para obtener una matriz centrada de N por d; elevar al cuadrado y reducir nuevamente. El factor N−1 aparece al estimar la varianza poblacional de observaciones independientes e idénticamente distribuidas con media desconocida. No es una corrección universal para cualquier conjunto correlacionado; estudiaremos los supuestos estadísticos en Unidad 5. Las unidades de la varianza son las unidades originales al cuadrado. La desviación estándar vuelve a las unidades de la medición.

**Ejemplo resuelto 6.** Tres mediciones de dos sensores de temperatura son (20,30), (22,31), (24,35) °C. Las medias por canal son 22 y 32 °C. La matriz centrada tiene filas (−2,−2), (0,−1), (2,3). Las sumas cuadráticas son 8 y 14 °C². Al dividir por dos, las varianzas muestrales son 4 y 7 °C², con desviaciones 2 y $\sqrt7\approx2.646$ °C. Si calculamos la media sobre el eje incorrecto, obtendremos tres medias de observación, no las medias de cada sensor. Si queremos una temperatura media entre sensores, debemos justificar que ambos miden el mismo sistema físico.

```python
X = np.array([[20.,30.],[22.,31.],[24.,35.]])
mu = X.mean(axis=0, keepdims=True)
D = X-mu
s2 = (D**2).sum(axis=0)/(X.shape[0]-1)
assert np.allclose(mu, [[22,32]]) and np.allclose(s2, [4,7])
assert np.allclose(s2, X.var(axis=0,ddof=1))
```

## 8. Operaciones vectoriales y matriciales

### 8.1. Suma, producto de Hadamard y escalar

Para matrices de igual forma, la suma y producto de Hadamard se calculan elemento a elemento: $(A\odot B)_{ij}=A_{ij}B_{ij}$. En NumPy: `A+B` y `A*B`. El producto escalar de vectores reales es

$$\mathbf a^\top\mathbf b=\sum_{j=1}^d a_jb_j=\|\mathbf a\|_2\|\mathbf b\|_2\cos\theta.$$

Aplicación: trabajo de una fuerza constante F=(3,4,2) N durante desplazamiento d=(2,1,5) m: 6+4+10=20 J. El producto no tiene por qué ser positivo; si los vectores son ortogonales es cero. La proyección de b sobre una dirección unitaria u es $(\mathbf b\cdot\mathbf u)\mathbf u$. Para complejos, el producto interno hermítico usa conjugación del primer argumento (`np.vdot` en vectores), a diferencia de `np.dot`.

### 8.2. Producto matriz–vector y matriz–matriz

Para A de m×n y B de n×p, el producto C de m×p tiene componentes

$$C_{ij}=\sum_{k=1}^n A_{ik}B_{kj}.$$

```python
A = np.array([[1,2],[3,4]])
B = np.array([[2,0],[1,2]])
print(A*B) # [[2,0],[3,8]]
print(A@B) # [[4,4],[10,8]]
```

La primera entrada de AB es 1×2+2×1=4. En general AB no es BA, incluso cuando ambos están definidos. Para ML, las predicciones de un modelo lineal con sesgo b y vector de pesos w son

$$\hat{\mathbf y}=X\mathbf w+b\mathbf 1_N,\quad X\in\mathbb R^{N\times d},\quad \mathbf w\in\mathbb R^d.$$

Un ejemplo físico: posición y velocidad iniciales para movimiento uniforme. Cada fila de X es (1,t); w=(x₀,v₀) produce posiciones. Si las columnas poseen unidades diferentes, cada coeficiente debe llevar unidades que hagan dimensionalmente consistente la suma. En el laboratorio calcularemos simultáneamente varias hipótesis para g.

### 8.3. Normas

Una norma cumple no negatividad, anulación solo en el vector cero, homogeneidad absoluta y desigualdad triangular. Normas usuales de vectores reales:

$$\|x\|_1=\sum_i|x_i|,\qquad \|x\|_2=\sqrt{\sum_i x_i^2},\qquad \|x\|_\infty=\max_i|x_i|.$$

Para x=(3,−4), las normas L1, L2 y L∞ son 7, 5 y 4. La norma de Frobenius de una matriz es la raíz de la suma de los cuadrados de sus entradas. `np.linalg.norm(A)` usa Frobenius por defecto para matrices 2D; `ord=2` para matrices es la norma espectral, no la suma de cuadrados.

Ejemplo: para dos vectores de velocidades de igual dimensión, la distancia euclídea mide discrepancia en m/s. No representa una distancia geométrica física válida si mezclamos magnitudes de distintas unidades sin escalarlas.

### 8.4. Geometría del producto escalar y proyección

Deisenroth formaliza normas y productos internos; Ananthaswamy proporciona una intuición geométrica conectada al perceptrón. En una base ortonormal, $\mathbf a=\sum_i a_i\mathbf e_i$ y $\mathbf b=\sum_j b_j\mathbf e_j$. Usando bilinealidad obtenemos

$$\mathbf a\cdot\mathbf b=\sum_{ij}a_i b_j(\mathbf e_i\cdot\mathbf e_j)=\sum_i a_i b_i,$$

porque $\mathbf e_i\cdot\mathbf e_j=\delta_{ij}$. En una base no ortonormal, no basta con multiplicar componentes y sumarlas: se necesita la matriz de Gram. La relación geométrica se deduce del cuadrado de la distancia entre a y b. Por expansión, $\|a-b\|^2=\|a\|^2+\|b\|^2-2a\cdot b$. Por la ley de cosenos la última cantidad también es $\|a\|^2+\|b\|^2-2\|a\|\|b\|\cos\theta$. Igualando obtenemos el producto escalar geométrico. Para vectores no nulos, el coseno se obtiene dividiendo por las normas.

La proyección sobre una dirección no necesariamente unitaria v se obtiene buscando un número c tal que el residuo $a-cv$ sea perpendicular a v. La condición es $v\cdot(a-cv)=0$. Despejando,

$$c=\frac{v\cdot a}{v\cdot v},\qquad \operatorname{proj}_{v} a=\frac{v^\top a}{v^\top v}v.$$

**Ejemplo resuelto 7.** Proyecta la velocidad a=(3,4) m/s sobre la dirección v=(1,1). Tenemos $v\cdot a=7$, $v\cdot v=2$, c=3.5 m/s. La proyección es (3.5,3.5) m/s. El residuo es (−0.5,0.5) m/s y su producto escalar con v es cero. Verificamos además Pitágoras: $\|a\|^2=25$, $\|\operatorname{proj}a\|^2=24.5$, $\|a-\operatorname{proj}a\|^2=0.5$. Esta descomposición anticipa mínimos cuadrados: buscar la aproximación más cercana a los datos dentro del espacio permitido por el modelo. En la Unidad 3 estudiaremos la demostración formal en subespacios generales.

```python
a = np.array([3.,4.]); v = np.array([1.,1.])
p = (v@a)/(v@v)*v
r = a-p
assert np.isclose(v@r,0) and np.isclose(a@a,p@p+r@r)
```

### 8.5. De una muestra a un lote de modelos

Una neurona lineal con d entradas produce $s=\sum_j w_j x_j+b$. Para N observaciones se usa $Xw+b$. Si hay q salidas, cada una tiene sus propios pesos y sesgo. Definimos W de forma `(d,q)` y b de forma `(q,)`. Así, $Y_{ik}=\sum_j X_{ij}W_{jk}+b_k$, de forma `(N,q)`. Esto ya es la transformación afín que encontraremos en redes neuronales densas; por ahora no hay activación ni entrenamiento. Una función no lineal aplicada después a cada elemento permite construir composiciones más expresivas. La elección de forma de W es una convención: algunas bibliotecas almacenan los pesos transpuestos. Siempre inspecciona las dimensiones antes de implementar la fórmula.

**Ejemplo resuelto 8.** Para X con filas (1,2) y (3,4), W con columnas (2,1) y (−1,3), y b=(0.5,−0.5), la primera fila antes de sumar sesgo es (4,5) y la segunda (10,9). Al añadir b queda `[[4.5,4.5],[10.5,8.5]]`. `X*W` produce cuatro productos de elementos y no realiza las sumatorias requeridas. Un modelo puede coincidir en dimensión de salida por casualidad y aun así estar mal implementado. En casos con lote de matrices, `@` aplica el producto sobre los dos últimos ejes y permite broadcasting de los ejes anteriores. `np.dot` tiene reglas diferentes para arreglos de orden mayor que dos; para multiplicación matricial por lotes preferimos `@` o `np.matmul`.

La norma de un vector residual permite cuantificar un error. Para N observaciones escalares de igual unidad, $\mathrm{MSE}=\|r\|_2^2/N$ y $\mathrm{RMSE}=\|r\|_2/\sqrt N$. La MAE es $\|r\|_1/N$. El MSE penaliza cuadráticamente errores grandes, mientras la MAE los penaliza linealmente. Si duplicamos todas las observaciones, las normas crecen, pero las métricas promedio no cambian. En datos multidimensionales debe especificarse si se promedian todas las entradas o los errores de cada variable por separado; no combines unidades incompatibles sin una justificación física o un escalamiento apropiado.

## 9. Vectorización y coste computacional

Compararemos bucle y arreglo. Ambos evalúan N cuadrados y tienen trabajo de orden O(N); vectorizar reduce la sobrecarga de las iteraciones de Python al trasladar operaciones a código compilado. El beneficio depende de tamaño, asignaciones, tipo, hardware y biblioteca. `np.vectorize` proporciona comodidad sintáctica, no garantiza aceleración.

```python
from timeit import repeat
t = np.linspace(0,2,100_000)
def bucle():
    return np.array([0.5*9.81*ti**2 for ti in t])
def arreglo():
    return 0.5*9.81*t**2
assert np.allclose(bucle(),arreglo())
for f in (bucle,arreglo):
    print(f.__name__, min(repeat(f,number=1,repeat=5)))
```

No universalices el cociente de tiempos. Al comparar implementaciones, conserva la misma operación, tipo y salida, registra tamaños y repite la medición. Un arreglo de forma (10000,10000) float64 requiere 800 MB de datos; vectorizar sin controlar dimensiones puede agotar memoria. Para grandes problemas, procesa por bloques.

### 9.1. Operaciones universales y reducción de memoria

Las funciones universales como `np.add`, `np.multiply`, `np.sqrt` y `np.exp` operan sobre elementos y admiten broadcasting. En algunos casos aceptan `out`, que permite reutilizar un arreglo de salida. Si calculamos y=2x² y x tiene N elementos, una expresión ordinaria puede reservar arreglos temporales. Podemos calcular primero el cuadrado en un buffer de tipo adecuado y multiplicarlo por dos en el mismo buffer. No modifiques x si contiene mediciones crudas. Un algoritmo que reduce el número de temporales puede ser más rápido al disminuir transferencias de memoria, aunque no hay garantía para toda máquina y operación.

```python
x = np.linspace(0,1,1000)
y = np.empty_like(x)
np.square(x,out=y)
np.multiply(y,2,out=y)
assert np.allclose(y,2*x**2)
```

Al formar una matriz de pérdidas para N datos y K candidatos necesitamos NK valores, y la resta y el cuadrado pueden introducir arreglos temporales adicionales. Para N=100 000 y K=1 000, solo una matriz float64 requiere 800 millones de bytes. Podemos evaluar 50 candidatos por bloque y conservar únicamente K pérdidas. El trabajo de cálculo continúa siendo O(NK), pero la memoria de trabajo se reduce a O(NB) con B el tamaño del bloque. En el caso de un único parámetro lineal existe además una expresión que evita construir la matriz, mediante el desarrollo de la suma de cuadrados. La estudiaremos en el laboratorio F. No siempre vectorizar todo el problema a la vez es la mejor decisión; la mejor implementación depende de la estructura matemática.

## 10. Aleatoriedad reproducible y mediciones sintéticas

Un generador pseudoaleatorio produce secuencias determinadas por su estado. `np.random.default_rng(2026)` crea un generador con semilla inicial. `normal(loc, scale, size)` simula una normal con media loc, desviación estándar scale; `uniform` genera valores uniformes. La semilla permite reproducir experimentos en el mismo entorno; no prueba calidad estadística ni garantiza identidad entre todas las versiones o algoritmos. No reinicialices el generador en cada iteración si buscas muestras distintas.

Modelo de medición de caída libre:

$$y_i=\tfrac12gt_i^2+\varepsilon_i,\qquad \varepsilon_i\sim\mathcal N(0,\sigma^2),$$

suponiendo errores independientes de media cero y varianza constante. No son datos reales: en un experimento la incertidumbre puede depender del tiempo o contener sesgos.

### 10.1. Distribución, ruido e incertidumbre

En la simulación, fijar una semilla permite repetir la misma secuencia de realizaciones dentro del entorno usado. Una distribución normal con desviación estándar $\sigma$ describe dispersión del error de una medición hipotética, no el error del estimador final. Para distinguir ambos conceptos podemos repetir el experimento muchas veces. Si conocemos el diseño temporal y suponemos errores independientes de igual varianza, el ajuste de gravedad es $\hat g=(z^\top y)/(z^\top z)$. Sustituyendo $y=gz+\varepsilon$ resulta

$$\hat g=g+\frac{z^\top\varepsilon}{z^\top z}.$$

Como $\mathbb E[\varepsilon_i]=0$, la esperanza de $\hat g$ es g. La varianza de una combinación lineal de errores independientes es la suma de los cuadrados de sus coeficientes multiplicados por sus varianzas. Entonces

$$\operatorname{Var}(\hat g)=\frac{\sigma^2\sum_i z_i^2}{(\sum_i z_i^2)^2}=\frac{\sigma^2}{z^\top z}.$$

En unidades SI z tiene dimensión s², así que la varianza de g tiene unidades m²/s⁴. La desviación estándar teórica del estimador es $\sigma/\sqrt{z^\top z}$, en m/s². No es un intervalo de confianza por sí sola. Si hay rozamiento, errores correlacionados, desfase temporal, incertidumbre importante en t o sesgo instrumental, este resultado no describe adecuadamente la incertidumbre real. Es una ampliación didáctica que anticipa probabilidad e inferencia de la Unidad 5. En el laboratorio E simularemos muchas realizaciones y contrastaremos la dispersión observada con esta predicción, sin confundir verificación de un modelo sintético con validación experimental.

## 11. Aplicaciones físicas y Machine Learning

### Laboratorio A: partículas y energía

Cada fila de V representa la velocidad 3D de una partícula, con masa $m_i$ en kg. La energía cinética no relativista es

$$E_i=\frac{m_i}{2}\sum_{j=1}^{3}V_{ij}^2.$$

Para V=[[3,4,0],[0,0,2],[1,2,2]] m/s y m=[2,1,3] kg, las energías son [25,2,13.5] J y el total 40.5 J. Usa `axis=1`; una reducción sobre axis=0 sumaría componentes entre partículas y sería incorrecta para esta pregunta.

### Laboratorio B: ensamble de osciladores

Consideramos P osciladores armónicos independientes sin disipación. Cada uno tiene masa $m_j>0$, constante $k_j>0$, amplitud A y fase inicial nula. Newton da $m_j\ddot x_j=-k_jx_j$, por lo que $\omega_j=\sqrt{k_j/m_j}$ y

$$x_{ij}=A_j\cos(t_i\omega_j),\quad v_{ij}=-A_j\omega_j\sin(t_i\omega_j).$$

Usamos `t[:,None]` (T,1) y `omega[None,:]` (1,P) para producir (T,P). La energía por oscilador debe mantenerse igual a $k_j A_j^2/2$, salvo redondeo. Esto valida la evaluación de la solución analítica, no un integrador numérico. La energía total del ensamble es la suma sobre las partículas, no sobre los tiempos.

### Laboratorio C: estimar g mediante broadcasting

Sean t e y de N observaciones. Definimos z=t²/2. Para K candidatos $g_k$, la matriz de predicciones tiene forma (N,K):

$$Y_{ik}=z_i g_k,\qquad L_k=\frac1N\sum_i(y_i-Y_{ik})^2.$$

El mejor candidato discreto minimiza L. En un ajuste continuo, diferenciando el MSE:

$$\frac{dL}{dg}=-\frac2N\sum_i z_i(y_i-z_i g)=0,\qquad \hat g=\frac{z^\top y}{z^\top z}.$$

La segunda derivada es $2z^\top z/N>0$ si existe un instante no nulo, luego el mínimo es único. El modelo impone la ley de caída libre; no descubre la ley desde cero. Separa un conjunto de prueba antes de ajustar. No utilices ese conjunto para elegir el candidato. La predicción puede evaluarse con MSE y RMSE (m² y m, respectivamente).

### Laboratorio D: campo de velocidades y centro de masa

El centro de masa de P partículas es $\mathbf r_{CM}=\sum_p m_p\mathbf r_p/M$, con $M=\sum_p m_p$. La velocidad del centro de masa se obtiene de la misma combinación si las masas son constantes. Considera dos masas 2 y 3 kg en posiciones iniciales (0,0,0) y (2,0,0) m. Sus velocidades constantes son (1,0,0) y (−1,1,0) m/s. El centro inicial es (1.2,0,0) m, su velocidad es (−0.2,0.6,0) m/s y la posición en t=2 s es (0.8,1.2,0) m. El momento total es $M\mathbf v_{CM}=(-1,3,0)$ kg m/s. Al representar las trayectorias, las velocidades se difunden por el eje temporal. La identidad de momento ofrece una prueba independiente del cálculo.

También se verifica una descomposición de energía útil en mecánica. Escribimos $\mathbf v_p=\mathbf v_{CM}+\mathbf u_p$, donde $\sum_p m_p\mathbf u_p=0$. Entonces

$$\sum_p\tfrac12m_p\|\mathbf v_p\|^2=\tfrac12M\|\mathbf v_{CM}\|^2+\sum_p\tfrac12m_p\|\mathbf u_p\|^2,$$

porque el término cruzado es $\mathbf v_{CM}\cdot\sum_p m_p\mathbf u_p=0$. Esta igualdad constituye otra prueba física de consistencia de ejes y broadcasting. No implica que las partículas se muevan ligadas entre sí; vale para el sistema en cualquier instante con masas constantes positivas.

### Laboratorio E: Monte Carlo para un estimador

En lugar de una sola realización de ruido, construimos una matriz con R filas (experimentos simulados) y N columnas (tiempos). La misma gravedad verdadera genera una señal determinista; cada fila suma errores independientes. El estimador de cada fila se obtiene con el producto `Y @ z / (z @ z)`, que produce R estimaciones. La media de esas estimaciones debe aproximarse a g y su desviación estándar a $\sigma/\sqrt{z^\top z}$, dentro de la variabilidad Monte Carlo. No exigimos igualdad exacta: una simulación finita produce fluctuaciones. Dibujamos el histograma de estimaciones y comparamos con la densidad normal teórica, obtenida bajo los supuestos del modelo gaussiano. Cambia R para ver cómo varía la estabilidad de los momentos estimados; cambia $\sigma$ para examinar la dispersión de cada ajuste.

### Laboratorio F: cálculo de pérdidas por bloques y forma cuadrática

Desarrollando la pérdida del laboratorio C,

$$L(g)=\frac{y^\top y-2g z^\top y+g^2 z^\top z}{N}.$$

Los tres productos escalares se computan una vez. Evaluar K valores de g después requiere O(K) operaciones y O(K) memoria adicional. En conjunto el trabajo es O(N+K), mejor que O(NK) para el modelo de un parámetro lineal. Esta ventaja proviene de la matemática, no solo de NumPy. Sin embargo, cerca del mínimo, restar términos grandes casi iguales puede perder precisión. Una forma estable es completar el cuadrado: $L(g)=L(\hat g)+(z^\top z/N)(g-\hat g)^2$, calculando $L(\hat g)$ directamente a partir de los residuos. Compara las tres implementaciones (matriz completa, bloques y forma centrada). Para modelos no lineales generales no necesariamente existe una reducción algebraica similar. Esta es una introducción al diseño de algoritmos científicos escalables.

## 12. Ejercicios resueltos adicionales

**1. Dimensiones.** Un arreglo de forma (100,4,3) guarda cuatro partículas con tres coordenadas en cien tiempos. `R[:,2,:]` tiene forma (100,3); `R.mean(axis=1)` tiene forma (100,3) y representa la media geométrica de posiciones por tiempo (no el centro de masa si las masas difieren). Para centro de masa usa masas positivas y suma ponderada sobre el eje de partículas.

**2. Modelo lineal.** Sea X=[[1,0],[1,2],[1,4]] y w=[1,3]. Calcula X@w: [1,7,13]. Con observaciones [1.2,6.9,13.1], residuos [0.2,−0.1,0.1] m; MSE = (0.04+0.01+0.01)/3=0.02 m². RMSE≈0.1414 m. No se han ajustado los pesos; se evalúa un modelo dado.

**3. Forma peligrosa.** Si y.shape=(3,1) y p.shape=(3,), el residuo tiene forma (3,3) por broadcasting. Para un objetivo escalar por muestra, transforma y con `y.reshape(-1)` y verifica `y.shape == p.shape` antes de restar. Para múltiples objetivos no aplanes sin preservar su significado.

### Ejemplo resuelto 9. Escalamiento y error de predicción

Se miden cuatro fuerzas (1,3,5,7) N en desplazamientos (0.05,0.15,0.25,0.35) m. Para un resorte ideal con k=20 N/m, las predicciones coinciden. Supón que un segundo modelo utiliza k=18 N/m. Sus predicciones son (0.9,2.7,4.5,6.3) N y los residuos son (0.1,0.3,0.5,0.7) N. La suma de cuadrados es 0.01+0.09+0.25+0.49=0.84 N²; MSE=0.21 N² y RMSE≈0.4583 N. La MAE=(0.1+0.3+0.5+0.7)/4=0.4 N. A partir de un solo vector de residuos, calculamos tres métricas distintas. Si las fuerzas se expresaran en mN, el MSE numérico se multiplicaría por un millón y la RMSE por mil. No sería un cambio de precisión física. Esta es una razón adicional para especificar unidades al comunicar métricas.

### Ejemplo resuelto 10. Superposición y ondas discretas

Supón dos oscilaciones de igual frecuencia angular $\omega=2$ rad/s, con amplitudes A₁=1 m y A₂=0.5 m, y fases 0 y $\pi/2$. Para cada tiempo, $x(t)=\cos(2t)+0.5\cos(2t+\pi/2)=\cos(2t)-0.5\sin(2t)$. Puede escribirse $x=C\cos(2t+\delta)$, con $C=\sqrt{1^2+0.5^2}=\sqrt{1.25}$ m, y $\cos\delta=1/C$, $\sin\delta=0.5/C$, luego $\delta=\arctan(0.5)$. Para T tiempos, las fases se guardan en una matriz `(T,2)` y la señal total se obtiene con una suma sobre el eje de ondas. Esta representación se generaliza a una combinación lineal de funciones base, que conecta con aproximación de funciones y con modelos lineales de características. La superposición de desplazamientos requiere que ambas contribuciones se refieran a la misma cantidad física; no equivale a sumar las energías de dos osciladores independientes sin considerar términos cruzados.

### Errores frecuentes y control científico

| Error | Consecuencia | Comprobación |
|---|---|---|
| Usar reshape en vez de transpose | Mezclar ejes semánticos | Comparar un elemento conocido antes y después |
| Restar predicción `(N,)` de objetivo `(N,1)` | Matriz de residuos falsa | Afirmar igualdad de shapes |
| Usar `*` en vez de `@` | No realizar las contracciones | Calcular una entrada manualmente |
| Reutilizar una vista para modificar datos crudos | Perder trazabilidad | Copiar explícitamente y verificar memoria |
| Reducir con `axis` incorrecto | Mezclar partículas, tiempos o canales | Describir la forma de salida |
| Usar `allclose` con tolerancia inadecuada | Aceptar errores de orden físico relevante | Elegir atol y rtol con unidades y escala |
| Medir un único tiempo de ejecución | Resultado poco reproducible | Repetir, registrar entorno y tamaño |
| Ajustar con el conjunto de prueba | Evaluación optimista | Separar datos antes del ajuste |

**Proyecto integrador.** Simula un conjunto de al menos cinco partículas con masas distintas y velocidades constantes, sin interacciones ni fuerzas externas, durante dos segundos. Usa coordenadas cartesianas, tiempos uniformes y una semilla documentada. Obtén posiciones, momentos individuales y totales, rapidez, energía y centro de masa. Comprueba conservación del momento y energía y la relación entre momento total y velocidad del centro de masa. Dibuja trayectorias en un plano, energía por partícula y posición del centro de masa. Añade ruido sintético a una sola coordenada de posición y describe cómo afecta una estimación de velocidad por diferencias finitas. No atribuyas variaciones numéricas o ruido de medición a fuerzas reales. Entrega un notebook con supuestos, derivación, formas, código, figuras con unidades y conclusiones. Puedes usar la Clase 04 para mejorar el análisis de datos; la evaluación principal se concentra en NumPy.

## 13. Formulario y trabajo autónomo

| Concepto | Sintaxis |
|---|---|
| Forma y número de ejes | `X.shape`, `X.ndim` |
| Crear vector/matriz | `np.array`, `np.zeros`, `np.linspace` |
| Selección | `X[i,j]`, `X[:,j]`, `X[mask]` |
| Eje adicional | `x[:,None]` |
| Transformar ejes | `reshape`, `transpose` |
| Copia y memoria | `copy`, `shares_memory`, `nbytes` |
| Reducir | `sum(axis=...)`, `mean(axis=...)` |
| Producto | `*` (Hadamard), `@` (matricial) |
| Norma | `np.linalg.norm(x,ord=2)` |
| Aleatoriedad | `np.random.default_rng(seed)` |

Glosario: axis = eje; shape = forma; dtype = tipo de elemento; view = vista; slice = segmento; broadcasting = expansión compatible; reduction = reducción; dot product = producto escalar; seed = semilla; random generator = generador aleatorio.

**Secuencia:** [laboratorio](laboratorio.ipynb) → [ejercicios](ejercicios.ipynb) → [evaluación](evaluacion.md) → [soluciones](soluciones.ipynb). Entrega el notebook con gráficas, cálculos, unidades y una interpretación física. Meta sugerida 14/20; no consultes soluciones antes de intentar los ejercicios.

La próxima clase continuará la Unidad 2 con tratamiento de datos científicos, Pandas, SciPy y visualización. Los fundamentos formales de álgebra lineal se profundizarán en la Unidad 3.
