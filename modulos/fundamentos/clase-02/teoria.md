# Clase 02. Fundamentos de Python para física y ML

**Módulo I · Unidad 1 · 6 horas sugeridas.**

Objetivos: configurar Python, representar magnitudes y datos, usar estructuras y funciones, simular sistemas físicos e implementar una búsqueda de parámetros. Texto base: Bhatia, capítulo 2. [Instalación paso a paso](../../../guia.md).

## 1. De la física al código

Problema → ecuación → algoritmo → implementación → resultado → validación. Python es un lenguaje de alto nivel y tipado dinámico; CPython compila el código a bytecode que ejecuta su máquina virtual. Es posible trabajar en modo interactivo, con scripts `.py` o cuadernos `.ipynb`. En notebooks, el orden de ejecución de celdas importa: reinicia el kernel y ejecuta de arriba abajo para comprobar reproducibilidad.

$$E_c=\tfrac12mv^2.$$

```python
m = 2.0  # kg
v = 5.0  # m/s
Ec = 0.5 * m * v**2
print(Ec)  # 25.0 J
```

## 2. Sintaxis: Bhatia §§2.4–2.9

Los identificadores pueden contener letras, números y guion bajo, sin comenzar por un dígito; distinguen mayúsculas. `masa_1` es válido; `2masa`, `masa-total` y `class` no son nombres de variable válidos. Palabras reservadas: `if`, `else`, `for`, `while`, `def`, `return`, `import`, `True`, `None`; consulta `keyword.kwlist`. Los comentarios empiezan por `#`. Usa cuatro espacios por nivel de indentación, no mezcles tabulaciones y espacios. Documenta unidades, condiciones iniciales y supuestos.

```python
q = -1.6e-19
if q < 0:
    print("Carga negativa")
else:
    print("Carga no negativa")
```

Asignación no equivale a igualdad matemática: `x = 5; x = x + 1` cambia el valor vinculado a `x` a 6. Esta actualización será importante en optimización.

## 3. Tipos, números, cadenas: §§2.10–2.12

| Tipo | Ejemplo | Interpretación |
|---|---|---|
| int | 1000 | Número de partículas |
| float | 298.15 | Temperatura |
| complex | 3+4j | Amplitud compleja |
| bool | True | Indicador lógico |
| str | "Silicio" | Etiqueta |
| NoneType | None | Dato ausente |

`type(x)` inspecciona el tipo. `float("9.81")` convierte texto numérico; `int(3.9)` trunca hacia cero; `str(100)` produce texto. Constantes en notación científica: `c=2.99792458e8`, `h=6.62607015e-34`, `k_B=1.380649e-23`. Para `z=3+4j`, `z.real`, `z.imag`, `abs(z)` y `z.conjugate()` devuelven 3, 4, 5 y 3−4j; $|z|=\sqrt{3^2+4^2}$.

| Operación | Python |
|---|---|
| suma/resta | `+`, `-` |
| multiplicación/división | `*`, `/` |
| potencia | `**` (no `^`, que es XOR) |
| división hacia abajo / resto | `//`, `%` |
| comparación | `==`, `!=`, `<`, `>`, `<=`, `>=` |
| lógica | `and`, `or`, `not` |
| raíz, exponencial, log natural | `math.sqrt`, `math.exp`, `math.log` |
| seno/coseno | `math.sin`, `math.cos` (radianes) |

$\theta_{rad}=\pi\theta_{deg}/180$. `math.radians(30)` convierte grados. `0.1+0.2` puede diferir de 0.3 por representación binaria; usa `math.isclose` o `np.allclose` con tolerancias justificadas. El redondeo computacional no es incertidumbre experimental.

Cadenas: `texto="FISICA"`; `texto[0]` es F, `texto[-1]` A, `texto[0:3]` FIS, `len(texto)` 6. El límite final de slicing se excluye. Métodos `strip`, `replace`, `split` ayudan a limpiar textos. Con `g=9.80665`, `f"{g:.3f} m/s²"` muestra 9.807 m/s² sin cambiar el valor guardado; `.4e` muestra notación científica.

## 4. Estructuras de datos: §§2.13–2.17

- **Listas**: ordenadas, modificables, admiten duplicados. `T=[80,72.5,65.3]`; `T.append(59.2)` agrega; `T[0]=79.8` reemplaza. `extend`, `insert`, `remove`, `pop`, `sort`, `len`, `sum` son operaciones frecuentes.
- **Tuplas**: secuencias inmutables en cuanto a asignación de posiciones: `x0,v0=(0.0,10.0)`. Pueden contener objetos mutables.
- **Diccionarios**: claves únicas asociadas a valores; orden de inserción: `particula={"masa":9.109e-31,"carga":-1.602176634e-19}`. Accede por `particula["masa"]`; asignar `b=a` no copia el diccionario, `a.copy()` hace copia superficial.
- **Conjuntos**: elementos únicos sin orden posicional, `set(["solido","liquido","solido"])`; unión `A|B`, intersección `A&B`, diferencia `A-B`. El conjunto vacío es `set()`, no `{}`.

| Estructura | Orden posicional | Mutabilidad | Acceso |
|---|---|---|---|
| list | Sí | Sí | Índice |
| tuple | Sí | No (posiciones) | Índice |
| dict | Inserción | Sí | Clave |
| set | No | Sí | Pertenencia |

## 5. Control de flujo: §§2.18–2.19

`if/elif/else` selecciona una rama. En el problema gravitacional de dos cuerpos con momento angular no nulo, $E=\mu v^2/2-GMm/r$; $E<0$ indica órbita ligada, $E=0$ parabólica y $E>0$ hiperbólica. En código se necesita una tolerancia acorde a la escala energética. Esto es clasificación por reglas, no aprendizaje.

```python
E = -10.0
tol = 1e-9
if E < -tol:
    print("Ligada")
elif E > tol:
    print("Hiperbolica")
else:
    print("Energia aproximadamente cero")
```

Un bucle `for` recorre elementos. `range(5)` genera 0,1,2,3,4. Para $x(t)=x_0+v_0t+at^2/2$:

```python
for t in range(6):
    x = 2*t + 0.5*3*t**2
    print(t, x)
```

Resultados: 0, 3.5, 10, 19.5, 32, 47.5 m. Un `while` continúa mientras se cumpla una condición; para $e_{n+1}=e_n/2$ y $e_0=1$, se necesitan 7 pasos hasta $e_n\le0.01$. `break` termina el bucle; `continue` omite una iteración. Comprensión de listas: `[x**2 for x in range(5)]` → `[0,1,4,9,16]`.

## 6. Funciones: §2.20

En matemáticas $f:X\to Y$. En programación, `def` define un procedimiento y `return` devuelve un resultado (también puede haber efectos secundarios).

```python
def energia_cinetica(m, v):
    """Energia no relativista (J), masa (kg), rapidez (m/s)."""
    if m <= 0:
        raise ValueError("La masa debe ser positiva")
    return 0.5*m*v**2
```

`energia_cinetica(2,5)` → 25 J. Variables locales viven en el ámbito de la función. Prefiere parámetros explícitos a dependencias globales. Valores predeterminados: `def caida_libre(t,g=9.81): return 0.5*g*t**2`. Docstrings documentan propósito y unidades. `try/except` permite manejar excepciones específicas; no oculta errores físicos.

## 7. Orientación a objetos (ampliación)

```python
class Particula:
    def __init__(self, masa, velocidad):
        self.masa = masa
        self.velocidad = velocidad
    def energia_cinetica(self):
        return 0.5*self.masa*self.velocidad**2
    def momento(self):
        return self.masa*self.velocidad

p1 = Particula(2.0, 5.0)
print(p1.energia_cinetica())
```

Clases definen atributos y métodos; los objetos son instancias. En ML veremos `model.fit(X,y)` y `model.predict(X)`.

## 8. NumPy y Matplotlib (anticipo de la Unidad 2)

Listas sumadas se concatenan; arreglos sumados realizan operaciones elemento a elemento. `np.array([1,2,3]) + np.array([4,5,6])` → `[5,7,9]`. `np.zeros`, `np.ones`, `np.arange`, `np.linspace` crean arreglos; `linspace(0,1,5)` incluye el extremo y da 0,.25,.5,.75,1. Una matriz de tres observaciones y dos características tiene `shape=(3,2)`, `ndim=2`, `size=6`; `dtype` indica tipo de elementos. Vectorización permite aplicar fórmulas a arreglos: `y=0.5*g*t**2`. `A*B` multiplica elemento a elemento, `A@B` matricialmente.

Ejemplo: $A=\begin{pmatrix}1&2\\3&4\end{pmatrix}$, $B=\begin{pmatrix}2&0\\1&2\end{pmatrix}$.

$$A\odot B=\begin{pmatrix}2&0\\3&8\end{pmatrix},\quad AB=\begin{pmatrix}4&4\\10&8\end{pmatrix}.$$

Matplotlib: `plt.plot(x,y)` para curvas; `scatter` para puntos, `hist` para histogramas; `xlabel`, `ylabel`, `title`, `legend`, `grid`, `show` documentan la gráfica. Ejemplo: `x=np.linspace(0,2*np.pi,200); y=np.sin(x)`.

## 9. Laboratorio 1: movimiento parabólico

Sin resistencia, con gravedad constante, lanzamiento y llegada a la misma altura:

$$v_{0x}=v_0\cos\theta,\quad v_{0y}=v_0\sin\theta,$$
$$x=v_{0x}t,\quad y=v_{0y}t-\tfrac12gt^2,$$
$$t_f=2v_{0y}/g,\quad H=v_{0y}^2/(2g),\quad R=v_0^2\sin(2\theta)/g.$$

Para $v_0=20$ m/s, $\theta=45^\circ$, $g=9.81$ m/s²: $t_f\approx2.8832$ s, $H\approx10.1937$ m, $R\approx40.7747$ m. Compara 30°, 45°, 60°; cambia gravedad a 1.62; duplica rapidez. El alcance es máximo a 45° solo con estas hipótesis. Ángulos complementarios tienen igual seno de ángulo doble; duplicar rapidez cuadruplica alcance.

## 10. Laboratorio 2: oscilador armónico

$$m\ddot x=-kx,\quad \omega=\sqrt{k/m},\quad x=A\cos(\omega t+\phi),$$
$$v=-A\omega\sin(\omega t+\phi),\quad a=-\omega^2x.$$

$$E=\frac12mv^2+\frac12kx^2=\frac12kA^2(\sin^2+\cos^2)=\frac12kA^2.$$

Para $m=1$ kg, $k=10$ N/m y $A=0.5$ m, $E=1.25$ J. Graficar posición y energías; usar `np.allclose` para comprobar la conservación. Es una evaluación de la solución analítica, no integración numérica de la ecuación diferencial.

## 11. Laboratorio 3: datos experimentales

Periodos simulados: 2.01, 2.03, 1.98, 2.00, 2.02 s. Media y varianza muestral:

$$\bar T=\frac1N\sum T_i=2.008\ \mathrm{s},\quad s^2=\frac{\sum(T_i-\bar T)^2}{N-1}=0.00037\ \mathrm{s^2},$$
$$s=0.019235\ \mathrm{s}.$$

Residuos: 0.002, 0.022, −0.028, −0.008, 0.012; suma cuadrática 0.001480. Implementa primero con bucle, después `np.mean`, `np.var(ddof=1)`, `np.std(ddof=1)`. Una banda media ± desviación estándar no es un intervalo de confianza de la media.

## 12. Laboratorio 4: primer algoritmo de aprendizaje puro

Ley de Hooke: $F=kx$; cuatro mediciones de la clase 01. Evalúa 401 candidatos de 0 a 40 N/m con paso 0.1. Calcula $\mathcal L(k)=\sum(F_i-kx_i)^2/4$ con un bucle; guarda el mejor candidato mediante un condicional. Resultado $k=19.9$ N/m, MSE 0.02425 N², predicción para $x=0.25$ m de 4.975 N. La solución coincide con el mínimo analítico. Para $d$ parámetros y 401 candidatos por parámetro habría $401^d$ combinaciones: esta búsqueda no escala a redes profundas.

## 13. Ejercicios resueltos

**Fotón:** $E=hc/\lambda$, $\lambda=500$ nm; $E\approx3.973\times10^{-19}$ J = 2.480 eV. Usa una función que devuelva una tupla `(E, E/e)`.

**Pozo infinito unidimensional:** $E_n=n^2h^2/(8mL^2)$, electrón y $L=1$ nm. Para $n=1,2,3,4,5$: aproximadamente 0.3760, 1.5041, 3.3843, 6.0165, 9.4008 eV. Programa un bucle y grafica niveles.

**Trabajo:** $\mathbf F=(3,4,2)$ N, $\mathbf d=(2,1,5)$ m; $W=\mathbf F\cdot\mathbf d=20$ J. Usa bucle y `np.dot`. El mismo producto escalar aparece en $\hat y=\mathbf w^T\mathbf x+b$.

## 14. Depuración y práctica

`SyntaxError`: sintaxis; `IndentationError`: sangría; `NameError`: identificador inexistente; `TypeError`: tipos incompatibles; `ValueError`: valor inadmisible; `IndexError`: índice fuera de rango; `ZeroDivisionError`: división por cero; `ModuleNotFoundError`: biblioteca ausente del entorno. Lee el traceback y comprueba las entradas. Ejemplo: una función distancia/tiempo debe rechazar tiempo no positivo.

Formulario: `len(x)`, `sum(x)`, `np.mean(x)`, `np.dot(a,b)`, `X.shape`, `A@B`, `for i in range(N)`, `def f(x)`, `return`, `plt.plot`. Glosario: assignment (asignación), float (punto flotante), array (arreglo), loop (bucle), function (función), shape (dimensiones), broadcasting (expansión compatible), virtual environment (entorno virtual), debugging (depuración), notebook (cuaderno).

## 15. Proyecto integrador y siguientes pasos

Elabora un notebook con trayectoria para distintos ángulos, oscilador y estimación de un parámetro. Usa funciones, listas y NumPy; documenta unidades, incluye al menos cuatro gráficas, compara resultados analíticos, verifica energía, implementa MSE y escribe conclusiones. Ejecuta [laboratorio](laboratorio.ipynb), [ejercicios](ejercicios.ipynb) y [evaluación](evaluacion.md); consulta [soluciones](soluciones.ipynb) y [referencias](referencias.md). Meta sugerida: 14/20. Clase 03: computación científica con NumPy.
