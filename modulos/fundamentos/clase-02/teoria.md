# Clase 02. Fundamentos de Python para física y Machine Learning

**Módulo I · Unidad 1 · Edición universitaria extendida · 10 horas sugeridas.**

La primera clase nos enseñó a distinguir un fenómeno, sus observaciones, un modelo y el método que estima sus parámetros. Hoy construiremos el puente computacional entre ellos. El objetivo no es memorizar comandos, sino aprender a traducir una ecuación en un programa correcto, verificar sus resultados y reutilizarlo para resolver otros problemas físicos.

## 0. Ruta de estudio y objetivos

| Bloque | Tiempo | Resultado esperado |
|---|---:|---|
| Entorno, sintaxis, tipos y operadores | 2 h | Ejecutar y explicar programas simples |
| Estructuras de datos y control de flujo | 2 h | Procesar mediciones con Python estándar |
| Funciones, pruebas y objetos | 1.5 h | Construir código reutilizable y validado |
| NumPy y Matplotlib introductorios | 1 h | Pasar de un cálculo escalar a uno vectorial |
| Cinco laboratorios y análisis | 2.5 h | Simular y estimar parámetros físicos |
| Evaluación y reflexión | 1 h | Justificar código, unidades y resultados |

Texto principal: Bhatia, capítulo 2 (pp. impresas 53–124). Sigue las secciones 2.1–2.20. Las nociones numéricas se complementan con Zhang et al., §§2.1, 2.3 y 2.4.2; Deisenroth et al., caps. 1–2; Ahn, cap. 1 §§2–3; y Ananthaswamy, cap. 2. Consulta las [referencias](referencias.md) para localizar las lecturas. La configuración del proyecto, las deducciones físicas, los problemas, las pruebas, la introducción a objetos y las prácticas con bibliotecas son ampliaciones didácticas originales. No sustituyen la lectura de los libros.

Al terminar, podrás explicar la asignación, los tipos, las colecciones y el alcance de una variable; construir algoritmos con condiciones y bucles; escribir funciones con entradas físicamente válidas; manipular arreglos y representar datos; y diseñar un procedimiento sencillo de aprendizaje supervisado. No es necesario conocer cálculo numérico avanzado. Las ecuaciones diferenciales de los laboratorios se resuelven aquí analíticamente; más adelante aprenderemos a integrarlas numéricamente.

## 1. Del problema físico a un algoritmo

### 1.1. ¿Por qué programar en física?

Supongamos que queremos conocer la energía cinética de una partícula. En el régimen clásico, para masa constante y velocidades pequeñas respecto de la velocidad de la luz, el trabajo neto necesario para pasar del reposo a una rapidez $v$ es

$$W=\int_{x_0}^{x}F\,dx=\int_{x_0}^{x}ma\,dx.$$

Si el movimiento es unidimensional, $a=dv/dt$ y $dx=v\,dt$. Sustituimos y cambiamos la variable de integración:

$$W=m\int_0^v u\,du=\frac12 mv^2.$$

Identificamos este trabajo con el cambio de energía cinética, tomando energía cero en reposo. La expresión puede evaluarse para una sola partícula o para millones de observaciones. En Python:

```python
m = 2.0  # kg
v = 5.0  # m/s
Ec = 0.5 * m * v**2
print(f"Energia cinetica: {Ec:.2f} J")
```

El programa devuelve 25.00 J. Comprueba las dimensiones: $[m v^2]=\mathrm{kg\,m^2\,s^{-2}}=\mathrm J$. No hay magia computacional: el código expresa el mismo producto que la ecuación. Sin embargo, Python no sabe que `m` está en kilogramos. Si escribimos 2000 pensando en gramos, el programa arrojará 25000 sin advertirnos. La coherencia dimensional es una obligación del investigador.

El proceso científico-computacional consta de seis decisiones: delimitar el sistema y sus supuestos; formular el modelo matemático; elegir un algoritmo; traducirlo a código; ejecutar y registrar; validar contra casos conocidos o mediciones. Un programa sintácticamente válido no garantiza un resultado científicamente válido. La programación hace explícitos los supuestos y permite repetir experimentos con distintos parámetros.

### 1.2. Lenguaje, intérprete, biblioteca y entorno

Bhatia presenta Python como un lenguaje de alto nivel, interactivo, portable y orientado a objetos (§§2.1–2.2). Su ecosistema permite escribir programas legibles y utilizar bibliotecas especializadas. En CPython, el código fuente se traduce a bytecode ejecutado por una máquina virtual; no es necesario realizar una compilación manual previa como en muchos flujos de C. Las bibliotecas numéricas pueden utilizar componentes compilados, por lo que el lenguaje de la interfaz y el mecanismo de cálculo interno no son necesariamente el mismo.

Distingue el lenguaje (reglas sintácticas y semánticas), el intérprete (programa que ejecuta Python), la biblioteca (funciones y objetos reutilizables), el IDE o editor (herramienta de trabajo) y el kernel (proceso que ejecuta las celdas de un notebook). Es posible escribir código en VS Code y ejecutarlo con un intérprete distinto al que utiliza un cuaderno. Esta distinción explica muchos errores de instalación. No confundas Python con NumPy ni Jupyter con un lenguaje.

## 2. Entorno reproducible de IRBIS ML

Bhatia, §§2.3–2.4, describe la instalación y los modos interactivo, script e IDE. Para nuestro proyecto se conserva la configuración Windows ya adoptada: Python 3.12, VS Code, Jupyter y un entorno virtual `.venv`. Si la plataforma ya funciona, **no reinstales ni cambies las versiones por este capítulo**. La [guía de instalación](../../../guia.md) contiene las instrucciones generales y de publicación.

Desde PowerShell, en la raíz del repositorio (no dentro de una clase):

```powershell
cd D:\IRBIS-ML\IRBIS-ML
py -3.12 --version
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip --version
```

Si todavía no existe el entorno virtual, créalo e instala las dependencias del repositorio:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Un entorno virtual aísla las dependencias por proyecto; no es una máquina virtual ni una medida de aislamiento de seguridad. Invocar `python -m pip` con el ejecutable exacto reduce el riesgo de instalar en otro intérprete. En VS Code, instala las extensiones Python y Jupyter de Microsoft si faltan, selecciona `Python: Select Interpreter` y elige `.venv\Scripts\python.exe`. En el notebook, usa `Select Kernel` para elegir ese mismo entorno. No se requiere GPU para estos ejercicios.

Ejecuta una celda de diagnóstico:

```python
import sys
import numpy as np
import matplotlib
print(sys.executable)
print(sys.version)
print(np.__version__, matplotlib.__version__)
```

La ruta de `sys.executable` debe corresponder al entorno elegido. Si falla `import numpy`, comprueba primero la ruta del kernel, antes de instalar paquetes de nuevo. Para conocer las versiones instaladas sin modificar nada, usa `python -m pip freeze` con el ejecutable del entorno. Conserva las versiones junto con el código para reproducir resultados, pero no sobrescribas automáticamente `requirements.txt` del curso.

### 2.1. Script frente a notebook

Un script `.py` ejecutado con `python archivo.py` sigue el flujo del programa desde el comienzo. Un cuaderno `.ipynb` combina Markdown, ecuaciones, código y salidas. Al presionar Shift+Enter ejecutas una celda y avanzas. Las variables quedan en memoria incluso si cambias el texto de una celda anterior sin ejecutarla; de ahí que puedas obtener resultados aparentemente inconsistentes. Al acabar un experimento utiliza reinicio del kernel y ejecución de todas las celdas en orden. El notebook debe producir los resultados sin depender de variables de una sesión previa.

La web Jupyter Book presenta código y resultados guardados, pero no ejecuta Python directamente por el solo hecho de mostrar una celda. Abre el [laboratorio](laboratorio.ipynb) en JupyterLab o VS Code y experimenta allí. Las soluciones están separadas para que puedas estudiar activamente.

## 3. Sintaxis, identificadores e indentación

Bhatia §§2.5–2.8 distingue identificadores, palabras reservadas, indentación y comentarios. Un identificador nombra una entidad del programa; `masa_kg`, `temperatura_K` y `energia_cinetica` son descriptivos. No puede empezar por un dígito; no puede ser una palabra reservada como `class`. Python diferencia `m` de `M`. Evita reutilizar nombres incorporados como `sum`, `list`, `max` o `print`, porque dejarían de referirse a sus funciones habituales.

```python
import keyword
print(keyword.kwlist)
# m y M son nombres distintos
m = 2.0
M = 5.0
print(m, M)
```

Los comentarios con `#` documentan decisiones, no son instrucciones ejecutables. Es preferible explicar por qué se fija la gravedad y en qué unidad se mide a escribir comentarios que repitan literalmente una operación. Los nombres `t_s` y `masa_kg` hacen visibles las unidades. Adoptaremos cuatro espacios por nivel de indentación. El carácter `:` introduce un bloque en las sentencias de control y las definiciones de funciones.

```python
q = -1.602176634e-19  # C
if q < 0:
    print("Carga negativa")
else:
    print("Carga no negativa")
```

La línea dentro de `if` se ejecuta solamente si la condición es verdadera. El siguiente bloque pertenece a `else`. Una línea mal indentada puede generar un error o cambiar silenciosamente qué instrucciones se ejecutan. Antes de correr un algoritmo identifica qué líneas deben ejecutarse una vez y cuáles deben repetirse. Un buen ejercicio mental es seguir manualmente el estado de las variables.

## 4. Variables, asignación y referencias

Según Bhatia §2.9, Python permite asociar valores a variables sin declarar previamente un tipo fijo. Una variable de Python es un nombre vinculado a un objeto. La expresión `x = x + 1` evalúa el lado derecho con el valor actual y vuelve a vincular `x` con el resultado. No es la igualdad imposible $x=x+1$ de los números reales.

```python
x = 5
x = x + 1
print(x)  # 6
x += 2
print(x)  # 8
```

En aprendizaje automático actualizaremos parámetros según expresiones como

$$w_{n+1}=w_n-\eta\,\frac{d\mathcal L}{dw}(w_n).$$

La notación de índices nos recuerda que el valor nuevo y el anterior no son iguales. En un programa, ambos estados pueden compartir el nombre `w` en momentos distintos. Aún no entrenaremos por descenso de gradiente; el ejemplo solo explica la asignación iterativa.

El tipado dinámico tampoco significa que todos los tipos sean compatibles. `2 + "3"` produce `TypeError`, porque sumar un entero y una cadena no tiene una semántica numérica implícita. Una conversión explícita como `2 + int("3")` sí produce 5. A continuación distinguiremos identidad de objeto, valor y mutabilidad. Si dos nombres apuntan a una misma lista, modificarla a través de uno afecta al otro. Los enteros son inmutables; reasignar uno de sus nombres no modifica el objeto previo. Esta diferencia será crucial cuando manejemos conjuntos de entrenamiento y arreglos NumPy.

## 5. Tipos de datos, notación científica y números complejos

Bhatia §§2.10–2.12 presenta los tipos numéricos y las cadenas. La siguiente tabla amplía la selección para nuestro curso.

| Tipo | Ejemplo | Interpretación física |
|---|---|---|
| `int` | `1000` | Conteo de partículas |
| `float` | `298.15` | Temperatura absoluta |
| `complex` | `3+4j` | Amplitud compleja |
| `bool` | `True` | Condición satisfecha |
| `str` | `"Silicio"` | Etiqueta de material |
| `NoneType` | `None` | Medición no disponible |

```python
N = 1000
T = 298.15
psi = 3 + 4j
for valor in (N, T, psi, True, "Silicio", None):
    print(valor, type(valor).__name__)
```

Los enteros de Python admiten magnitudes arbitrarias limitadas por memoria; los `float` habituales tienen precisión finita. La notación `6.62607015e-34` significa $6.62607015\times10^{-34}$. Define las constantes del SI en unidades coherentes: `h=6.62607015e-34` J·s, `c=299792458` m/s y `q_e=1.602176634e-19` C (magnitud de carga elemental). La conversión `float("9.81")` sirve al leer datos textuales; `int(3.9)` trunca hacia cero, igual que `int(-3.9)=-3`. `round` no equivale a esa conversión; tampoco debe usarse para reducir prematuramente la precisión de los cálculos.

### 5.1. Ejemplo resuelto 1: energía de un fotón

La relación de Planck es $E=h\nu$ y en el vacío $c=\lambda\nu$. Eliminamos la frecuencia:

$$E=\frac{hc}{\lambda}.$$

Si la longitud de onda es 500 nm, $\lambda=500\times10^{-9}$ m. Sustituyendo obtenemos $E\approx3.97289\times10^{-19}$ J. Para expresar el resultado en eV dividimos por $1.602176634\times10^{-19}$ J/eV. Resultado: $E\approx2.47968$ eV. Un nanómetro no es un micrómetro; convertir antes de evaluar evita errores por órdenes de magnitud.

```python
h = 6.62607015e-34
c = 299792458
q_e = 1.602176634e-19
lam_m = 500 * 1e-9
E_J = h*c/lam_m
print(f"{E_J:.6e} J; {E_J/q_e:.6f} eV")
```

### 5.2. Ejemplo resuelto 2: amplitud y fase

Un complejo $z=a+ib$ tiene conjugado $z^*=a-ib$. El producto es

$$zz^*=(a+ib)(a-ib)=a^2+b^2,$$

por lo cual $|z|=\sqrt{a^2+b^2}$. Para $z=3+4i$, el módulo es 5 y la fase $\phi=\operatorname{atan2}(4,3)\approx0.9273$ rad. La representación polar es $z=|z|e^{i\phi}$. En Python, la unidad imaginaria es `j` y `cmath` admite funciones complejas. La fase por `atan2` conserva el cuadrante; usar solamente `atan(b/a)` pierde esa información y falla si $a=0$.

```python
import cmath, math
z = 3 + 4j
print(z.real, z.imag, z.conjugate(), abs(z))
r, phi = cmath.polar(z)
print(r, phi, math.degrees(phi))
assert cmath.isclose(cmath.rect(r, phi), z)
```

En mecánica cuántica $|\psi|^2$ puede representar densidad de probabilidad bajo una normalización adecuada. No toda amplitud compleja es una función de onda normalizada; no confundas el módulo con una probabilidad. En procesamiento de señales, la amplitud y fase también son esenciales.

## 6. Operadores, funciones matemáticas y precisión

| Operación | Python | Ejemplo |
|---|---|---|
| Suma, resta, producto | `+`, `-`, `*` | `3*4` → 12 |
| División real | `/` | `5/2` → 2.5 |
| Cociente hacia menos infinito | `//` | `-5//2` → -3 |
| Residuo | `%` | `-5%2` → 1 |
| Potencia | `**` | `2**3` → 8 |
| XOR binario | `^` | `2^3` → 1 |
| Igualdad / desigualdad | `==`, `!=` | `2==2` → True |
| Orden | `<`, `<=`, `>`, `>=` | `3<4` → True |
| Lógica | `and`, `or`, `not` | `0<=T<=100` |

La precedencia determina qué operación se aplica primero. `-2**2` significa `-(2**2)` y devuelve -4; `(-2)**2` devuelve 4. `1/2*m*v**2` funciona, pero `0.5*m*v**2` es más claro. Escribe paréntesis cuando la ecuación lo requiera: la expresión `1/(1-v**2/c**2)**0.5` no equivale a `1/1-v**2/c**2`. La prioridad de operaciones es una propiedad del lenguaje, no una convención que podamos cambiar según la intención.

La biblioteca `math` ofrece `sqrt`, `exp`, `log`, `log10`, `sin`, `cos`, `pi`. En Python, `math.log(x)` es logaritmo natural. Las funciones trigonométricas reciben radianes; la conversión se deduce de la equivalencia $180^\circ=\pi$ rad:

$$\theta_{\mathrm{rad}}=\theta_{\mathrm{deg}}\frac{\pi}{180}.$$

```python
import math
print(math.sin(math.radians(30)))
print(math.log(math.e))
```

Una salida de 0.49999999999999994 en lugar de 0.5 no invalida la identidad trigonométrica. Es la aproximación de punto flotante.

### 6.1. ¿Por qué 0.1 + 0.2 no es exactamente 0.3?

El sistema binario representa números como combinaciones de potencias de dos. Una fracción racional tiene expansión binaria finita cuando su denominador reducido es potencia de dos. Así $1/8=2^{-3}$ es exacto, pero $1/10=1/(2\cdot5)$ tiene expansión periódica. Un `float` almacena una aproximación finita; las operaciones posteriores introducen nuevos redondeos. Esto no es el mismo concepto que error experimental, error de discretización o error del modelo.

```python
import math, sys
print(0.1 + 0.2)
print((0.1+0.2) == 0.3)
print(math.isclose(0.1+0.2, 0.3))
print(sys.float_info.epsilon)
```

La función `math.isclose(a,b,rel_tol=r,abs_tol=s)` verifica aproximadamente

$$|a-b|\le\max(r\max(|a|,|b|),s).$$

Una tolerancia relativa es apropiada cuando la escala del resultado es grande; cerca de cero necesitas una tolerancia absoluta significativa en las unidades del problema. Para verificar que una carga elemental no sea cero, no uses una tolerancia absoluta de $10^{-9}$ C, pues sería mucho mayor que el valor que deseas distinguir. Las tolerancias de pruebas computacionales deben justificarse mediante escala, precisión y método, no elegirlas arbitrariamente hasta que el código pase.

### 6.2. Lógica y validación

Los operadores `and` y `or` evalúan con cortocircuito: si el primer operando determina el resultado, el segundo no se evalúa. Esto permite validar una entrada antes de operar con ella. Por ejemplo `t is not None and t > 0` no compara `None` con cero. `is None` comprueba identidad con el objeto que representa ausencia; `0` puede ser una medición válida. No uses `if not t` para descartar ausentes si cero es físicamente admisible. `math.isfinite` detecta infinitos y NaN. Un valor finito puede seguir siendo físicamente implausible; se necesitan ambas comprobaciones.

## 7. Cadenas y presentación de mediciones

Una cadena es una secuencia inmutable de caracteres. `texto = "FISICA"` tiene índices 0–5 y negativos -6 a -1. El slicing `texto[0:3]` incluye 0, 1, 2 y excluye 3, por lo que devuelve `FIS`. `texto[::-1]` recorre la secuencia en sentido inverso. No puedes cambiar una posición directamente; construye otra cadena si necesitas reemplazar caracteres.

```python
registro = "  2.03 s  "
texto = registro.strip()
numero, unidad = texto.split()
T = float(numero)
print(f"Periodo = {T:.3f} {unidad}")
```

La llamada `strip()` quita espacios al inicio y final; `split()` separa por espacios y devuelve una lista. La conversión numérica no verifica por sí misma la unidad. Si se reciben datos en milisegundos, hay que convertirlos. `f"{T:.3f}"` formatea la salida a tres decimales; no altera `T`. Usa formato científico `.4e` para números pequeños y unidades explícitas. No confundas más decimales impresos con más precisión experimental. Para leer entradas interactivas `input()` devuelve siempre una cadena; el lector debe decidir si convertirla y cómo gestionar los errores. En los notebooks fijamos entradas explícitas para que puedan ejecutarse sin interacción.

## 8. Listas y mutabilidad: mediciones repetidas

Bhatia §2.13 introduce listas. Una lista es ordenada, mutable y admite elementos de distintos tipos. Para datos experimentales homogéneos utilizaremos listas numéricas antes de pasar a arreglos. Cada índice identifica una posición, no un valor. Si el mismo resultado aparece dos veces, ambas observaciones deben conservarse.

```python
T = [2.01, 2.03, 1.98]
T.append(2.00)
T.extend([2.02])
print(T[0], T[-1], T[1:4], len(T))
print(sum(T))
```

`append` agrega un elemento; `extend` agrega cada elemento de un iterable; `insert(i,x)` inserta en posición; `remove(x)` retira la primera ocurrencia del valor; `pop(i)` retira y devuelve el elemento por posición. `sort` ordena la lista in situ y retorna `None`; `sorted(T)` devuelve otra lista. Un resultado experimental dependiente del tiempo no debe ordenarse por magnitud sin conservar los tiempos. Los pares deben mantenerse alineados. Una lista de longitud cero no tiene media aritmética definida.

```python
original = [1.0, 2.0, 3.0]
alias = original
copia = original.copy()
alias[0] = 10.0
print(original, copia)  # [10,2,3] y [1,2,3]
```

`alias = original` no crea otra lista, sino otro nombre del mismo objeto. Una copia superficial crea otra lista pero conserva referencias a sus elementos internos. Para listas anidadas, `copy.deepcopy` copia recursivamente los objetos ordinarios; úsalo cuando la independencia sea necesaria. Más adelante veremos vistas NumPy y memoria compartida. Un error típico de simulación es escribir `filas = [[0]*3]*2`: ambas filas referencian la misma lista. Usa `[[0]*3 for _ in range(2)]` para crear filas independientes.

## 9. Tuplas, diccionarios y conjuntos

Bhatia §§2.14–2.17 compara estas colecciones. Las tuplas representan secuencias cuyos elementos no se reasignan por índice. Las condiciones iniciales `estado = (0.0, 10.0)` se pueden desempaquetar con `x0,v0 = estado`. Una tupla con un único elemento exige la coma: `(3,)`. Inmutabilidad de la tupla no implica inmutabilidad de todos los objetos internos: una lista contenida aún podría mutar. Por eso una tupla no garantiza automáticamente que pueda utilizarse como clave de diccionario; sus elementos deben ser hashables.

El diccionario registra pares clave-valor. Es útil para agrupar metadatos, incluyendo unidades y calibración:

```python
particula = {"nombre": "electron", "masa_kg": 9.1093837e-31,
             "carga_C": -1.602176634e-19, "espin": 0.5}
print(particula["masa_kg"])
print(particula.get("temperatura_K"))  # None si no existe
for clave, valor in particula.items():
    print(clave, valor)
```

Las claves son únicas, su orden de inserción está definido en Python moderno y sus valores pueden repetirse. `particula["masa_kg"]` genera `KeyError` si no existe la clave. `get` devuelve un valor por defecto, normalmente `None`. Elige entre ambos según una clave sea obligatoria u opcional. Métodos `keys`, `values`, `items`, `update`, `pop` ayudan a inspeccionar y editar. No reemplaces silenciosamente una unidad ausente por una unidad arbitraria.

Los conjuntos representan pertenencia y unicidad. Si las etiquetas son `['solido','liquido','solido','gas']`, `set(etiquetas)` contiene tres elementos. No conserva el conteo de cada clase ni el orden de los registros. Para contar muestras usa un diccionario o `collections.Counter`. El conjunto vacío se escribe `set()`, pues `{}` construye un diccionario vacío. Sean $A=\{1,2,3,4\}$ y $B=\{3,4,5,6\}$. La unión contiene todos los elementos; la intersección, los comunes; la diferencia, los exclusivos de A.

```python
A, B = {1,2,3,4}, {3,4,5,6}
print(A | B, A & B, A - B, A ^ B)
```

| Estructura | Orden posicional | Modificable | Duplicados | Uso |
|---|---|---|---|---|
| Lista | Sí | Sí | Sí | Mediciones y series |
| Tupla | Sí | No en posiciones | Sí | Coordenadas y parámetros agrupados |
| Diccionario | Inserción | Sí | Claves únicas | Metadatos y parámetros |
| Conjunto | No definido | Sí | No | Etiquetas únicas y pertenencia |

## 10. Sentencias condicionales: clasificación física

Una sentencia `if` evalúa una condición. `elif` prueba otra si no se ejecutó la primera; `else` cubre los casos restantes. En una cadena de ramas solo se ejecuta la primera verdadera. Dos `if` independientes, en cambio, pueden ejecutar ambos bloques. Esta diferencia importa para clasificar un registro en exactamente una categoría.

### Ejemplo resuelto 3: energía orbital

En el problema newtoniano de dos masas con potencial gravitatorio y momento angular no nulo, la energía mecánica específica (por unidad de masa reducida) del movimiento relativo es

$$\varepsilon=\frac12v^2-\frac{G(M+m)}{r}.$$

Si $\varepsilon<0$, la trayectoria es ligada; si $\varepsilon=0$, es parabólica; si $\varepsilon>0$, hiperbólica. La energía total se recupera multiplicando por la masa reducida $\mu=Mm/(M+m)$. Para ilustrar la clasificación tomemos $v=7.5\times10^3$ m/s, $r=7\times10^6$ m, $G(M+m)\approx3.986\times10^{14}$ m³/s² (satélite de masa despreciable). La contribución cinética específica es $2.8125\times10^7$ J/kg y la gravitacional aproximadamente $-5.6943\times10^7$ J/kg; por tanto, la energía es negativa. No estamos aprendiendo un clasificador: usamos una ley conocida.

```python
import math
GM = 3.986e14
r, v = 7e6, 7.5e3
eps = 0.5*v**2 - GM/r
escala = max(0.5*v**2, GM/r)
tol = 1e-10*escala
if eps < -tol:
    tipo = "ligada"
elif eps > tol:
    tipo = "hiperbolica"
else:
    tipo = "aproximadamente parabolica"
print(eps, tipo)
```

La tolerancia es una banda numérica ilustrativa basada en la escala de los términos. No significa que la incertidumbre observacional de la órbita sea de esa magnitud. Una clasificación experimental necesitaría propagar incertidumbres de r y v, especialmente cerca de la frontera.

## 11. Bucles: algoritmos iterativos

Bhatia §2.19 desarrolla `while` y `for`. El primero repite mientras una condición es verdadera; el segundo recorre un iterable. En `range(inicio,fin,paso)` se excluye el extremo final y el paso es entero no nulo. `range(1,6)` produce 1,2,3,4,5. `range` no es una lista: representa una secuencia de forma compacta. `enumerate` devuelve índice y valor; `zip` empareja elementos y por defecto termina al agotarse el iterable más corto. Para mediciones alineadas comprueba longitudes o usa `zip(..., strict=True)` en Python 3.12.

### Ejemplo resuelto 4: movimiento rectilíneo uniformemente acelerado

Partiendo de $a=dv/dt$ constante, integramos desde 0 hasta t: $v(t)=v_0+at$. Como $dx/dt=v(t)$,

$$x(t)=x_0+\int_0^t(v_0+au)\,du=x_0+v_0t+\frac12at^2.$$

Para $x_0=0$ m, $v_0=2$ m/s y $a=3$ m/s², evaluamos en t=0,1,2,3,4,5 s. La primera iteración produce 0, la segunda 3.5, la tercera 10, luego 19.5, 32 y 47.5 m.

```python
x0, v0, a = 0.0, 2.0, 3.0
tiempos = list(range(6))
posiciones = []
for t in tiempos:
    x = x0 + v0*t + 0.5*a*t**2
    posiciones.append(x)
    print(t, x)
```

Este bucle evalúa la solución exacta en una malla discreta; no está integrando la ecuación por pasos. Al reducir el intervalo de muestreo mejoramos la representación temporal, pero no estamos reduciendo un error de integración numérica porque no lo hay en esta evaluación analítica.

### 11.1. Ejemplo resuelto 5: convergencia y límite de iteraciones

Supongamos que un residuo adimensional positivo se reduce a la mitad en cada paso: $e_{n+1}=e_n/2$, con $e_0=1$. Por inducción, $e_n=2^{-n}$. Si queremos $e_n\le0.01$, aplicamos logaritmos: $n\ge \log(100)/\log(2)\approx6.6439$. El menor entero es 7. Comprobamos $e_6=0.015625$ y $e_7=0.0078125$.

```python
error, n = 1.0, 0
max_iter = 100
while error > 0.01 and n < max_iter:
    error *= 0.5
    n += 1
print(n, error)
assert error <= 0.01
```

Un máximo de iteraciones previene bucles infinitos; llegar al límite no prueba convergencia. El algoritmo debe comprobar qué condición lo terminó. En un algoritmo real el error podría no disminuir. Este ejemplo ilustra una estructura iterativa, no un procedimiento de entrenamiento por sí mismo. `break` interrumpe el bucle; `continue` salta al siguiente paso. Para descartar solo ausentes, usa `if dato is None: continue`; conserva ceros legítimos.

La comprensión de listas `[x**2 for x in range(5)]` equivale a una construcción por bucle y `append`. Una comprensión con condición, `[x for x in datos if x is not None]`, selecciona registros válidos. No confundas la selección de elementos con una imputación: descartar datos puede sesgar los resultados. Esta cuestión se estudiará en la Clase 04.

## 12. Funciones, parámetros y retorno

Bhatia §2.20 presenta funciones definidas por el usuario: nombres, parámetros, argumentos, valores predeterminados y retorno. Una función de Python agrupa instrucciones que se ejecutan cuando se la invoca. Puede corresponder a una función matemática, pero también puede imprimir, modificar objetos o escribir archivos. Una función pura con entradas explícitas facilita la reproducibilidad.

```python
def energia_cinetica(masa, rapidez):
    """Devuelve energia cinetica clasica en J (kg y m/s)."""
    return 0.5*masa*rapidez**2

print(energia_cinetica(2.0, 5.0))
print(energia_cinetica(rapidez=3.0, masa=4.0))
```

`masa` y `rapidez` son parámetros de la definición; 2.0 y 5.0 son argumentos de la llamada. `return` termina la ejecución y devuelve un valor. `print` muestra texto, pero devuelve `None`. Para aplicar álgebra a resultados necesitamos que la función devuelva un número, no solo que lo muestre. Los argumentos por nombre ayudan cuando existen muchas magnitudes. Un parámetro predeterminado como `g=9.81` se usa si el llamador lo omite; no indica una constante universal exacta. Los valores predeterminados mutables se evalúan una vez al definir la función: evita `def f(datos=[])` si la función va a modificar esa lista. Usa `None` y crea una lista nueva dentro.

```python
def caida_libre(t_s, g=9.81):
    return 0.5*g*t_s**2

print(caida_libre(2))           # 19.62 m
print(caida_libre(2, g=1.62))   # 3.24 m
```

Las funciones pueden devolver varios resultados empaquetados en una tupla: `return altura, alcance, tiempo`. Desempaqueta en el mismo orden. `*args` recoge argumentos posicionales adicionales en una tupla y `**kwargs` argumentos por nombre en un diccionario; son útiles cuando el número de entradas varía, pero no reemplazan interfaces bien documentadas. Ejemplo: `def media(*valores): return sum(valores)/len(valores)` requiere al menos uno. `pass` es una instrucción vacía válida que sirve como marcador durante el diseño; no constituye una implementación científica.

### 12.1. Alcance de las variables

Una variable definida dentro de la función es local salvo reglas explícitas de alcance. Una función puede leer nombres globales, pero depender de variables externas mutables dificulta reproducir el cálculo. Prefiere pasar parámetros físicos explícitamente. El nombre local de un argumento vincula el objeto recibido: modificar una lista recibida afecta al objeto del llamador; reasignar el nombre local no cambia el nombre externo. Para que una función no altere los datos crudos, devuelve nuevos resultados o trabaja sobre una copia.

### 12.2. Recursión y ejemplo resuelto 6: factorial

Bhatia cierra §2.20 con recursión. Para un entero no negativo, $0!=1$ y $n!=n(n-1)!$. La condición base impide llamadas infinitas. En física estadística, el coeficiente binomial $\binom Nk=N!/[k!(N-k)!]$ cuenta configuraciones con k éxitos entre N objetos distinguibles. Para N=5, k=2: $5!/(2!3!)=10$.

```python
def factorial(n):
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("Se requiere entero no negativo")
    if n == 0:
        return 1
    return n*factorial(n-1)

print(factorial(5)//(factorial(2)*factorial(3)))
```

La recursión ilustra descomposición de problemas, pero Python tiene un límite de profundidad. Para cálculos grandes utiliza `math.factorial` o `math.comb`, no una recursión extensa. Un conteo combinatorio exacto es distinto de una aproximación continua; el tipo `int` es apropiado aquí.

## 13. Validación, excepciones y pruebas

Una función científica debe especificar su dominio físico. Para energía cinética clásica exige masa positiva y rapidez no negativa y finita. No toda entrada inválida se descubre mediante la sintaxis; una masa negativa puede producir un número sin error de Python. `raise ValueError` comunica que se incumple una condición del dominio. `try/except` gestiona errores esperables sin esconder otros. Nunca captures todas las excepciones para devolver silenciosamente cero: un fallo de medición no es un valor cero.

```python
import math

def energia_cinetica(m, rapidez):
    if not (math.isfinite(m) and m > 0):
        raise ValueError("Masa positiva y finita requerida")
    if not (math.isfinite(rapidez) and rapidez >= 0):
        raise ValueError("Rapidez no negativa y finita requerida")
    return 0.5*m*rapidez**2

assert math.isclose(energia_cinetica(2, 5), 25)
assert energia_cinetica(1, 0) == 0
try:
    energia_cinetica(-1, 5)
except ValueError as error:
    print(error)
```

Una prueba con solución conocida detecta errores de implementación. Otra prueba útil comprueba una propiedad física: duplicar la rapidez cuadruplica la energía, siempre dentro del régimen clásico. `assert` es una herramienta de prueba, no el único mecanismo de validación de entradas (puede deshabilitarse). Escribe un mensaje y una tolerancia adecuada cuando compruebes aproximaciones. Las excepciones, docstrings y pruebas son extensiones de programación científica respecto del capítulo de Bhatia.

| Error | Causa | Qué comprobar |
|---|---|---|
| SyntaxError | Construcción inválida | Paréntesis, dos puntos, comillas |
| IndentationError | Bloque mal alineado | Cuatro espacios, niveles |
| NameError | Nombre inexistente | Orden de ejecución y alcance |
| TypeError | Tipo incompatible | Conversión y argumentos |
| ValueError | Valor fuera del dominio | Datos y unidades |
| IndexError | Índice inválido | Longitud y límite de range |
| KeyError | Clave no disponible | Metadatos |
| ZeroDivisionError | Denominador cero | Condiciones físicas |
| ModuleNotFoundError | Dependencia ausente en el kernel | Intérprete y entorno |

Lee la última línea del traceback para identificar el tipo de excepción, luego sigue las llamadas hasta la línea de tu código. Reduce el problema a un caso pequeño y reproducible antes de modificarlo. La depuración sistemática evita corregir un síntoma introduciendo otro error.

## 14. Introducción a objetos y métodos

Bhatia destaca el carácter orientado a objetos de Python (§2.1). Como ampliación, veamos una clase mínima. Un objeto agrupa estado y operaciones relacionadas. `__init__` inicializa atributos, `self` se refiere a la instancia y un método opera sobre ella. No es obligatorio emplear clases para cualquier programa; una función simple es preferible si solo necesitas una transformación de datos.

```python
class Particula:
    def __init__(self, masa, velocidad):
        if masa <= 0:
            raise ValueError("Masa positiva requerida")
        self.masa = masa
        self.velocidad = velocidad  # componente unidimensional, con signo
    def momento(self):
        return self.masa*self.velocidad
    def energia(self):
        return 0.5*self.masa*self.velocidad**2

p1 = Particula(2.0, 5.0)
p2 = Particula(4.0, -3.0)
print(p1.energia(), p2.momento())  # 25 J, -12 kg m/s
```

Dos instancias comparten la definición de la clase, pero tienen atributos propios. El momento puede ser negativo, la energía cinética no. En Scikit-learn, `model = LinearRegression()` crea un objeto cuyo método `fit(X,y)` aprende parámetros; `predict(X)` los utiliza. Llamar a `fit` altera el estado del objeto; no equivale a evaluar la misma función pura con parámetros fijos. No adelantaremos herencia ni arquitecturas de redes hasta necesitarlas.

## 15. NumPy: del escalar al arreglo

Esta sección es una introducción, no una sustitución de la Clase 03. Zhang et al., §§2.1 y 2.3, organiza operaciones con tensores y álgebra lineal, usando principalmente PyTorch en la edición impresa. Aquí trasladamos las ideas a NumPy. Ananthaswamy, cap. 2, motiva escalares y vectores; Deisenroth, cap. 2, desarrolla estructuras algebraicas. Un escalar es un número; un vector de coordenadas es una colección ordenada; una matriz tiene dos índices. Un arreglo multidimensional permite almacenar datos con varios ejes. No todo arreglo numérico representa un tensor físico con ley de transformación tensorial.

```python
import numpy as np
print([1,2,3]+[4,5,6])
a = np.array([1,2,3]); b = np.array([4,5,6])
print(a+b, a*b, a@b)  # [5 7 9], [4 10 18], 32
```

La suma de listas concatena; en arreglos compatibles, suma elemento a elemento. `a*b` representa el producto de Hadamard, mientras `a@b` para vectores unidimensionales calcula producto escalar. Para matrices, `A@B` aplica la contracción por el índice común. Si $A\in\mathbb R^{m\times n}$ y $B\in\mathbb R^{n\times p}$,

$$(AB)_{ij}=\sum_{k=1}^n A_{ik}B_{kj},\qquad AB\in\mathbb R^{m\times p}.$$

Por ejemplo, para A=[[1,2],[3,4]] y B=[[2,0],[1,2]], el primer elemento de AB es $1(2)+2(1)=4$; el segundo $1(0)+2(2)=4$; la segunda fila da 10 y 8. El producto elemento a elemento, en cambio, da [[2,0],[3,8]]. No intercambies operaciones solo porque ambas devuelven matrices del mismo tamaño.

```python
X = np.array([[300,0.025],[320,0.025],[340,0.030]])
print(X.shape, X.ndim, X.size, X.dtype)
print(X[:,0])
```

Cada fila representa una observación (T en K, V en m³); cada columna, una característica. `shape=(3,2)`, `ndim=2`, `size=6`. El arreglo contiene números de un mismo tipo, aunque las columnas tengan distintas unidades físicas. Sumar temperatura y volumen sería físicamente absurdo. En Machine Learning, cada característica puede tener escala y unidad distinta; más adelante las transformaremos cuidadosamente.

### 15.1. Generación y vectorización

`np.zeros(5)` crea cinco ceros; `np.ones(5)` cinco unos; `np.arange(0,10,2)` crea 0,2,4,6,8. `np.linspace(0,1,5)` incluye ambos extremos por defecto y genera 0,0.25,0.5,0.75,1. Para controlar el número de muestras en una simulación con paso decimal, `linspace` suele ser más claro que `arange` con punto flotante. Si N puntos cubren [a,b] con extremos incluidos, $\Delta t=(b-a)/(N-1)$ para N≥2. No confundas N muestras con N intervalos.

```python
import numpy as np
t = np.linspace(0,2,5)
y = 0.5*9.81*t**2
print(t, y)
```

En la expresión vectorizada, cada componente recibe la misma operación. Matemáticamente $y_i=gt_i^2/2$. NumPy puede ejecutar operaciones en código compilado, evitando bucles explícitos de Python y acercando la expresión al álgebra. No siempre será más rápido para arreglos pequeños y puede consumir memoria adicional; la evaluación rigurosa del rendimiento corresponde a la siguiente clase. El slicing de arreglos puede crear vistas de memoria compartida. Usa `.copy()` cuando necesites una copia independiente.

### Ejemplo resuelto 7: trabajo de una fuerza constante

Sea $\mathbf F=(3,4,2)$ N y $\mathbf d=(2,1,5)$ m. En el sistema cartesiano ortonormal, el trabajo es

$$W=\mathbf F\cdot\mathbf d=3(2)+4(1)+2(5)=20\,\mathrm J.$$

El producto escalar combina componentes correspondientes y reduce a un escalar. Si las direcciones son perpendiculares el trabajo es cero. La forma $\mathbf w^T\mathbf x+b$ de un predictor lineal en ML utiliza una operación análoga, pero sus unidades dependen de las características y los pesos. Implementemos ambas formas:

```python
F = [3,4,2]; d = [2,1,5]
W = sum(fi*di for fi,di in zip(F,d,strict=True))
print(W)
print(np.dot(np.array(F), np.array(d)))
```

## 16. Matplotlib y comunicación científica

Zhang §2.4.2 introduce utilidades de visualización. Para presentar una curva física necesitamos eje independiente, variable dependiente, unidades y condiciones del experimento. `plt.plot` conecta muestras ordenadas; `plt.scatter` representa observaciones independientes; `plt.hist` cuenta o estima densidad según opciones. Una línea suave que une mediciones no significa que hayamos identificado la dinámica entre ellas. Distingue visualmente modelo y medición con leyenda.

```python
import numpy as np
import matplotlib.pyplot as plt
theta = np.linspace(0,2*np.pi,200)
fig, ax = plt.subplots(figsize=(7,4))
ax.plot(theta, np.sin(theta), label="sin(theta)")
ax.set(xlabel="Angulo (rad)", ylabel="Seno", title="Funcion sinusoidal")
ax.grid(alpha=.25); ax.legend()
fig.tight_layout(); plt.show()
```

En una figura experimental incluye barras de error si se conocen incertidumbres de observación. No inventes incertidumbres para embellecer gráficas. Utiliza escalas logarítmicas cuando tengan sentido matemático y físico; el logaritmo de un número negativo no está definido en los reales. Guarda figuras si necesitas el archivo, mediante `fig.savefig` antes de cerrar. Los cuadernos del curso conservan resultados para que Jupyter Book pueda mostrarlos sin un kernel activo.

## 17. Laboratorio B: movimiento parabólico

### 17.1. Deducción desde Newton

Consideramos una partícula lanzada con rapidez $v_0$ y ángulo $\theta$ desde el origen, sin resistencia del aire, con gravedad uniforme y eje vertical positivo hacia arriba. La aceleración es $\mathbf a=(0,-g)$. Integrando las dos componentes de velocidad y posición obtenemos

$$v_x=v_0\cos\theta,\qquad v_y=v_0\sin\theta-gt,$$

$$x(t)=v_0\cos\theta\,t,\qquad y(t)=v_0\sin\theta\,t-\frac12gt^2.$$

En el impacto a la misma altura de lanzamiento, $y(t_f)=0$. Factorizando $t_f(v_0\sin\theta-gt_f/2)=0$ obtenemos dos raíces, t=0 y $t_f=2v_0\sin\theta/g$. La segunda representa el regreso al suelo para un ángulo positivo. En el máximo, $v_y=0$, luego $t_H=v_0\sin\theta/g=t_f/2$. Sustituimos:

$$H=v_0\sin\theta\frac{v_0\sin\theta}{g}-\frac12g\left(\frac{v_0\sin\theta}{g}\right)^2=\frac{v_0^2\sin^2\theta}{2g}.$$

El alcance es $x(t_f)=2v_0^2\cos\theta\sin\theta/g$. Con la identidad de ángulo doble, $R=v_0^2\sin(2\theta)/g$. Para $0<\theta<90^\circ$, el máximo ocurre cuando $2\theta=90^\circ$, es decir 45°. Ángulos complementarios tienen igual alcance, pero diferentes alturas y tiempos de vuelo. Si las alturas de lanzamiento y llegada no coinciden, estas expresiones para tiempo y alcance dejan de aplicar.

### 17.2. Ejemplo resuelto 8

Con $v_0=20$ m/s, $\theta=45^\circ$, $g=9.81$ m/s², ambas velocidades iniciales son $20/\sqrt2\approx14.1421$ m/s. El tiempo es $2(14.1421)/9.81\approx2.8832$ s; $H=200/19.62\approx10.1937$ m; $R=400/9.81\approx40.7747$ m. Para evitar confundir grados y radianes, convertimos con `np.deg2rad`.

```python
import numpy as np
import matplotlib.pyplot as plt

def proyectil(v0, grados, g=9.81, N=200):
    if not (np.isfinite(v0) and v0>0 and np.isfinite(g) and g>0
            and 0<grados<90 and N>=2):
        raise ValueError("Parametros invalidos")
    theta = np.deg2rad(grados)
    vx, vy = v0*np.cos(theta), v0*np.sin(theta)
    tf = 2*vy/g
    t = np.linspace(0,tf,N)
    x, y = vx*t, vy*t-0.5*g*t**2
    return t,x,y,vy**2/(2*g),vx*tf

t,x,y,H,R = proyectil(20,45)
assert np.isclose(y[-1],0,atol=1e-10)
fig,ax=plt.subplots()
ax.plot(x,y); ax.scatter([R/2],[H],label="Maximo analitico")
ax.set(xlabel="x (m)",ylabel="y (m)"); ax.legend(); plt.show()
```

El máximo muestreado puede no coincidir exactamente con el máximo analítico si la malla no incluye $t_f/2$. No atribuyas esa diferencia al modelo físico. Duplicar $v_0$ cuadruplica H y R y duplica el tiempo de vuelo. Reducir g aumenta las tres magnitudes. Compara Tierra, Luna y Marte solo en el modelo ideal; la atmósfera, relieve y condiciones reales pueden alterar la trayectoria.

## 18. Laboratorio C: oscilador armónico simple

Para un resorte ideal horizontal, sin fricción y alrededor del equilibrio, la fuerza es $F=-kx$, con k positiva. Newton establece $m\ddot x=-kx$. Dividiendo entre m:

$$\ddot x+\omega^2x=0,\qquad \omega=\sqrt{k/m}.$$

La función $x(t)=A\cos(\omega t+\phi)$ satisface la ecuación: al derivar dos veces se obtiene $\ddot x=-A\omega^2\cos(\omega t+\phi)=-\omega^2x$. La velocidad es $v=-A\omega\sin(\omega t+\phi)$. El período es $P=2\pi/\omega$. Para condiciones iniciales $x(0)=A$ y $v(0)=0$, podemos elegir $\phi=0$. Si las condiciones fueran arbitrarias necesitaríamos ajustar amplitud y fase.

### 18.1. Energía y comprobación física

El potencial elástico se deduce de $F=-dU/dx$: $U=\int_0^x ku\,du=kx^2/2$. Con $E_c=mv^2/2$, sustituyendo la solución:

$$E=\frac12mA^2\omega^2\sin^2(\omega t+\phi)+\frac12kA^2\cos^2(\omega t+\phi).$$

Como $m\omega^2=k$, y $\sin^2 u+\cos^2 u=1$,

$$E=\frac12 kA^2.$$

Para m=1 kg, k=10 N/m, A=0.5 m, obtenemos $\omega=\sqrt{10}\approx3.1623$ rad/s, $P\approx1.9869$ s y $E=1.25$ J. La verificación `np.allclose(E,E[0],rtol=1e-12,atol=1e-12)` comprueba conservación en la evaluación de la solución analítica. Esta prueba no garantiza que un método de integración futuro conserve la energía.

```python
m,k,A = 1.0,10.0,0.5
w = np.sqrt(k/m)
t = np.linspace(0,10,1001)
x = A*np.cos(w*t)
v = -A*w*np.sin(w*t)
Ec = 0.5*m*v**2; Ep = 0.5*k*x**2
E = Ec+Ep
assert np.allclose(E,0.5*k*A**2,rtol=1e-12,atol=1e-12)
```

En el equilibrio la energía potencial es cero y la rapidez máxima; en los extremos sucede lo contrario. La gráfica de energía cinética y potencial oscila al doble de frecuencia que x, ya que $\cos^2 u=(1+\cos2u)/2$. En un espacio de fases (x,v), la trayectoria es una elipse: $x^2/A^2+v^2/(A^2\omega^2)=1$. Esta representación se utiliza en dinámica y se retomará al estudiar redes hamiltonianas.

## 19. Laboratorio D: estadística de mediciones

Ahn, cap. 1 §§2–3, desarrolla medidas de tendencia central y dispersión. Implementaremos esas definiciones primero con Python puro y después con NumPy. Supongamos cinco mediciones sintéticas del período de un péndulo en segundos: 2.01, 2.03, 1.98, 2.00, 2.02. La media aritmética es

$$\bar T=\frac1N\sum_i T_i=\frac{10.04}{5}=2.008\ \mathrm s.$$

Los residuos respecto a la media suman cero: $\sum_i(T_i-\bar T)=\sum_i T_i-N\bar T=0$. Por eso promediar residuos con signo no mide dispersión. Cuadrarlos evita cancelación. La varianza muestral corregida se define como

$$s^2=\frac1{N-1}\sum_{i=1}^N(T_i-\bar T)^2.$$

| T (s) | Residuo (s) | Cuadrado (s²) |
|---:|---:|---:|
| 2.01 | 0.002 | 0.000004 |
| 2.03 | 0.022 | 0.000484 |
| 1.98 | -0.028 | 0.000784 |
| 2.00 | -0.008 | 0.000064 |
| 2.02 | 0.012 | 0.000144 |
| Suma | 0 | 0.001480 |

Dividiendo por 4 obtenemos $s^2=0.00037$ s² y $s=0.0192354$ s. ¿Por qué N−1? Tras calcular la media a partir de los datos, los residuos satisfacen una restricción lineal: solo N−1 pueden variar independientemente. Bajo el modelo de observaciones independientes e idénticamente distribuidas con varianza finita, esta corrección hace insesgada la estimación de varianza. La desviación estándar no es necesariamente un estimador insesgado de la desviación poblacional. Para describir la dispersión de toda una población conocida se puede usar N. El argumento `ddof=1` en NumPy resta una unidad a N. No se debe cambiar sin especificar qué se está estimando.

```python
import math
import numpy as np
T = [2.01,2.03,1.98,2.00,2.02]
N = len(T)
media = sum(T)/N
s2 = sum((ti-media)**2 for ti in T)/(N-1)
s = math.sqrt(s2)
print(media,s2,s)
assert math.isclose(s,np.std(T,ddof=1))
```

El error estándar estimado de la media sería $s/\sqrt N\approx0.008602$ s si las mediciones son independientes y representan la misma población. No contempla errores sistemáticos de calibración. Un intervalo de confianza necesita supuestos adicionales y un factor de cobertura; no debe identificarse con la banda media ± s. En la Unidad 5 deduciremos la corrección de Bessel y estudiaremos inferencia con mayor rigor. En el laboratorio compara la media y mediana al introducir un valor atípico y explica por qué la media es sensible a él. No elimines mediciones reales solo porque alteren el promedio.

## 20. Laboratorio E: nuestro primer algoritmo de aprendizaje

### 20.1. Problema de estimación y pérdida

Para la magnitud de la fuerza aplicada en equilibrio de un resorte ideal, el modelo es $F=kx$. No confundas esta fuerza aplicada con la fuerza restauradora $-kx$. Los datos simulados, con ruido, son:

| x (m) | F (N) |
|---:|---:|
| 0.1 | 2.1 |
| 0.2 | 3.9 |
| 0.3 | 6.2 |
| 0.4 | 7.8 |

El predictor es $\hat F_i=kx_i$. El error residual es $r_i=F_i-\hat F_i$ y la pérdida MSE es

$$\mathcal L(k)=\frac1N\sum_{i=1}^N(F_i-kx_i)^2.$$

El MSE tiene unidades N²; su raíz tiene unidades N. En la Clase 01 obtuvimos la solución analítica diferenciando. Ahora la rederivamos para disponer de una referencia con la cual validar el algoritmo. Expandimos:

$$\mathcal L(k)=\frac1N\left(\sum F_i^2-2k\sum x_iF_i+k^2\sum x_i^2\right).$$

La derivada es $(-2\sum x_iF_i+2k\sum x_i^2)/N$. Igualamos a cero:

$$k^*=\frac{\sum x_iF_i}{\sum x_i^2}=\frac{5.97}{0.30}=19.9\ \mathrm{N/m}.$$

La segunda derivada es $2\sum x_i^2/N=0.15$ m², positiva; por tanto, es un mínimo único. Los residuos en ese parámetro son 0.11, -0.08, 0.23 y -0.16 N. La suma de cuadrados es 0.097 N² y el MSE vale 0.02425 N². Al evaluar un nuevo x=0.25 m obtenemos 4.975 N. Esta predicción no es una medición de prueba: no conocemos el objetivo real correspondiente.

### 20.2. Algoritmo desde cero: búsqueda discreta

Supongamos que no conocemos la fórmula cerrada del mínimo. Elegimos candidatos de 0 a 40 N/m con paso 0.1 N/m. Para cada uno evaluamos la pérdida. El mejor parámetro provisional se actualiza solo si el error disminuye. Inicializamos el mejor error en infinito, para garantizar que el primer candidato finito sea aceptado.

```python
x = [0.1,0.2,0.3,0.4]
F = [2.1,3.9,6.2,7.8]

def perdida(x, F, k):
    if len(x)!=len(F) or not x:
        raise ValueError("Datos alineados y no vacios requeridos")
    return sum((fi-k*xi)**2 for xi,fi in zip(x,F,strict=True))/len(x)

mejor_k, mejor_error = None, float('inf')
for i in range(401):
    candidato = i/10
    error = perdida(x,F,candidato)
    if error < mejor_error:
        mejor_k, mejor_error = candidato,error
print(mejor_k, mejor_error, mejor_k*0.25)
```

El bucle implementa un invariante: después de cada iteración, `mejor_error` es el mínimo entre los candidatos ya evaluados. Al terminar, hemos encontrado el mínimo de la malla, no necesariamente del continuo. En este caso coincide con el analítico porque 19.9 pertenece a la malla. Para una cuadrática estrictamente convexa con óptimo dentro del intervalo, el candidato más cercano dista a lo sumo la mitad del paso. De completar el cuadrado se obtiene

$$\mathcal L(k)-\mathcal L(k^*)=\frac{\sum x_i^2}{N}(k-k^*)^2,$$

lo que explica el crecimiento del error con la distancia al óptimo. Si la malla tiene paso 1 N/m, el candidato 20 da MSE 0.025 N²; la diferencia es $0.075(0.1)^2=0.00075$ N². Para d parámetros con 401 valores cada uno, la búsqueda requiere $401^d$ evaluaciones; para cuatro parámetros supera 25 mil millones. En redes neuronales, el espacio de parámetros exige otros métodos. El descenso de gradiente se estudiará después de cálculo vectorial.

### 20.3. Implementación vectorizada y generalización

```python
import numpy as np
xv = np.array(x); Fv = np.array(F)
ks = np.arange(401)/10
pred = ks[:,None]*xv[None,:]
losses = np.mean((Fv[None,:]-pred)**2,axis=1)
k_num = ks[np.argmin(losses)]
assert np.isclose(k_num,mejor_k)
```

Aquí cada fila contiene las predicciones de un candidato para las cuatro elongaciones. Las formas (401,1) y (1,4) se expanden a (401,4). El broadcasting se estudiará formalmente en la Clase 03. `axis=1` reduce las cuatro observaciones de cada candidato. `argmin` devuelve el índice del mínimo, no su valor. En el cuaderno también compararemos con `LinearRegression(fit_intercept=False)` porque el modelo físico obliga a pasar por el origen. Si existiese sesgo instrumental, un intercepto podría ser necesario. No concluyas que k=19.9 es la verdadera constante de un resorte real solo por este ajuste a cuatro datos simulados. La generalización requiere observaciones independientes y estimación de incertidumbre.

## 21. Ejemplos complementarios y problemas de transferencia

### 21.1. Ejemplo resuelto 9: niveles de una partícula en una caja

Para una partícula no relativista en un pozo infinito 1D de longitud L, las condiciones de frontera obligan a $k_n=n\pi/L$ con n=1,2,... . La energía $E=\hbar^2k^2/(2m)$ da $E_n=n^2h^2/(8mL^2)$. Con electrón de masa $9.1093837\times10^{-31}$ kg y L=1 nm, $E_1\approx0.3760$ eV. Entonces $E_2=4E_1$, $E_3=9E_1$, y así sucesivamente. El estado n=0 no es un estado normalizable no trivial. El bucle debe empezar en 1.

```python
h=6.62607015e-34; m=9.1093837e-31; L=1e-9; e=1.602176634e-19
for n in range(1,6):
    E=n**2*h**2/(8*m*L**2)
    print(n, f"{E/e:.4f} eV")
```

Los primeros niveles son aproximadamente 0.3760, 1.5041, 3.3843, 6.0165 y 9.4008 eV. Si duplicamos L, se dividen entre cuatro. Verifica esa relación con una función. Este modelo supone paredes infinitas y masa efectiva igual a la masa del electrón libre; en una nanoestructura real estas idealizaciones pueden no ser correctas.

### 21.2. Ejemplo resuelto 10: energía relativista

La energía total de una partícula masiva es $E=\gamma mc^2$, donde $\gamma=(1-v^2/c^2)^{-1/2}$. La energía cinética es $(\gamma-1)mc^2$, no E. Para un electrón con v=0.8c, $\gamma=1/\sqrt{0.36}=5/3$. La energía total es aproximadamente $1.365\times10^{-13}$ J. A baja rapidez, la expansión binomial $\gamma\approx1+v^2/(2c^2)$ recupera $E_c\approx mv^2/2$. No se admite v≥c para una partícula masiva.

```python
import math
def energia_relativista(m,v,c=299792458):
    if not (math.isfinite(m) and m>0 and math.isfinite(v) and 0<=v<c):
        raise ValueError("Dominio relativista invalido")
    gamma=1/math.sqrt(1-(v/c)**2)
    return gamma*m*c**2
print(energia_relativista(9.1093837e-31,0.8*299792458))
```

Esta función comprueba el dominio. En cálculos de energía cinética extremadamente baja, restar dos valores muy próximos puede perder precisión; esa es otra situación de análisis numérico, no un error de la teoría relativista.

## 22. Formulario, glosario y errores conceptuales

| Concepto | Fórmula o sintaxis | Interpretación |
|---|---|---|
| Asignación | `x = x+1` | Estado nuevo a partir del anterior |
| Secuencia | `range(a,b)` | b excluido |
| Media | `sum(x)/len(x)` | Centro aritmético |
| Varianza muestral | `np.var(x,ddof=1)` | Dispersión cuadrática |
| Módulo complejo | `abs(z)` | Raíz de z por su conjugado |
| Producto escalar | `np.dot(a,b)` | Suma de productos de componentes |
| Producto matricial | `A @ B` | Contracción del eje común |
| MSE | `np.mean((y-yhat)**2)` | Media de residuos cuadrados |
| Ajuste sin intercepto | `sum(x*y)/sum(x*x)` | Mínimo cuadrático si x no es cero |
| Verificación | `math.isclose`, `np.allclose` | Tolerancias numéricas |

| Término inglés | Español |
|---|---|
| Assignment | Asignación |
| Identifier | Identificador |
| Floating point | Punto flotante |
| Mutable / immutable | Mutable / inmutable |
| Slice | Segmento de una secuencia |
| Dictionary / set | Diccionario / conjunto |
| Loop / branch | Bucle / rama |
| Argument / parameter | Argumento / parámetro |
| Return value | Valor de retorno |
| Scope | Alcance |
| Exception / traceback | Excepción / traza de llamadas |
| Array / shape | Arreglo / forma |
| Vectorization | Vectorización |
| Kernel / environment | Núcleo / entorno |
| Loss / residual | Pérdida / residuo |

Errores que debes poder explicar sin consultar el código: usar `^` como potencia; sumar listas esperando una suma vectorial; confundir `=` y `==`; utilizar grados en `sin`; tratar `None` como cero; perder alineación entre variables por ordenar una lista; modificar datos a través de un alias; usar `print` en lugar de `return`; tomar una solución analítica muestreada por una integración numérica; confundir dispersión experimental con error de redondeo; asumir que error de entrenamiento mide generalización. El propósito de este formulario no es sustituir el razonamiento, sino recordarte las herramientas para expresarlo.

## 23. Proyecto, evaluación y transición a la Clase 03

Desarrolla un notebook propio con tres sistemas: trayectoria de proyectil para varios ángulos, oscilador con conservación de energía y estimación de un parámetro a partir de datos sintéticos. Incluye fundamento matemático, unidades, condiciones iniciales, funciones reutilizables, al menos cuatro gráficas con ejes identificados, comprobaciones contra soluciones analíticas y discusión de supuestos. No copies las salidas sin explicar su significado. Reinicia el kernel y ejecuta todo al terminar.

El [laboratorio](laboratorio.ipynb) contiene cinco prácticas guiadas A–E: fundamentos y magnitudes; proyectil; oscilador; estadística; búsqueda de parámetros. Los [ejercicios](ejercicios.ipynb) incluyen problemas para practicar y cuatro problemas de evaluación. Consulta [soluciones](soluciones.ipynb) solo después de intentarlos. La [evaluación](evaluacion.md) se califica sobre 20: diez preguntas conceptuales y cuatro problemas de aplicación. La meta sugerida es 14/20. Registra el resultado cuando realmente completes las actividades; tener un notebook publicado no significa que hayas aprobado la clase.

Antes de continuar, debes ser capaz de traducir una sumatoria en un bucle, distinguir el dato observado del predicho, justificar por qué el MSE tiene unidades cuadradas y entender el concepto de forma de un arreglo. En la Clase 03 estudiaremos con mayor rigor NumPy, ejes, broadcasting, normas, productos y generación reproducible de datos. No es necesario dominar de antemano todas esas operaciones para aprobar esta clase: lo importante es haber comprendido el salto de un programa escalar a uno que procesa múltiples observaciones.
