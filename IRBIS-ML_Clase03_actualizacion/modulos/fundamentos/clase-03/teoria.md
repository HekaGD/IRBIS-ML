# Clase 03 · Computación científica con NumPy

**IRBIS ML · Módulo I · Unidad 2 · Nivel universitario (Física).** Duración sugerida: 6 h (2 h teoría, 1 h ejercicios, 2 h laboratorio, 1 h evaluación). Prerrequisitos: [Clase 02](../clase-02/teoria.md), funciones, bucles y listas de Python. No se requiere GPU.

## 0. Objetivos y ruta de estudio

Al finalizar podrás construir arreglos con dimensiones y tipos explícitos, seleccionar datos por índices y máscaras, transformar ejes, aplicar broadcasting y reducciones, distinguir productos elemento a elemento y matriciales, interpretar normas y generar datos sintéticos reproducibles. Aplicaremos estas herramientas a un ensamble de osciladores, a la energía de partículas y a la estimación de gravedad de la clase 01.

La organización sigue Zhang et al., *Dive into Deep Learning*, §§2.1 y 2.3; las operaciones matriciales y normas se apoyan en Deisenroth et al., §§2.2, 3.1–3.3, y la interpretación geométrica en Ananthaswamy, cap. 2. Zhang utiliza PyTorch en los pasajes consultados; las implementaciones NumPy y los experimentos físicos son adaptaciones propias. Consulta [referencias](referencias.md).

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

`shape` da las longitudes de los ejes, `ndim` su número, `size` el total de elementos. El rango matricial (número de columnas linealmente independientes) no es `ndim`.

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

En el próximo bloque estudiaremos el tratamiento de datos faltantes con más profundidad.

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

## 10. Aleatoriedad reproducible y mediciones sintéticas

Un generador pseudoaleatorio produce secuencias determinadas por su estado. `np.random.default_rng(2026)` crea un generador con semilla inicial. `normal(loc, scale, size)` simula una normal con media loc, desviación estándar scale; `uniform` genera valores uniformes. La semilla permite reproducir experimentos en el mismo entorno; no prueba calidad estadística ni garantiza identidad entre todas las versiones o algoritmos. No reinicialices el generador en cada iteración si buscas muestras distintas.

Modelo de medición de caída libre:

$$y_i=\tfrac12gt_i^2+\varepsilon_i,\qquad \varepsilon_i\sim\mathcal N(0,\sigma^2),$$

suponiendo errores independientes de media cero y varianza constante. No son datos reales: en un experimento la incertidumbre puede depender del tiempo o contener sesgos.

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

## 12. Ejercicios resueltos adicionales

**1. Dimensiones.** Un arreglo de forma (100,4,3) guarda cuatro partículas con tres coordenadas en cien tiempos. `R[:,2,:]` tiene forma (100,3); `R.mean(axis=1)` tiene forma (100,3) y representa la media geométrica de posiciones por tiempo (no el centro de masa si las masas difieren). Para centro de masa usa masas positivas y suma ponderada sobre el eje de partículas.

**2. Modelo lineal.** Sea X=[[1,0],[1,2],[1,4]] y w=[1,3]. Calcula X@w: [1,7,13]. Con observaciones [1.2,6.9,13.1], residuos [0.2,−0.1,0.1] m; MSE = (0.04+0.01+0.01)/3=0.02 m². RMSE≈0.1414 m. No se han ajustado los pesos; se evalúa un modelo dado.

**3. Forma peligrosa.** Si y.shape=(3,1) y p.shape=(3,), el residuo tiene forma (3,3) por broadcasting. Para un objetivo escalar por muestra, transforma y con `y.reshape(-1)` y verifica `y.shape == p.shape` antes de restar. Para múltiples objetivos no aplanes sin preservar su significado.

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
