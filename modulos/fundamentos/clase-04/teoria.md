# Clase 04 · Tratamiento de datos científicos con Pandas, Matplotlib y SciPy

**IRBIS ML · Módulo I · Unidad 2 · Física de pregrado.** Prerrequisitos: [Python](../clase-02/teoria.md) y [NumPy](../clase-03/teoria.md). No requiere GPU. Duración sugerida: 10 horas (3 de teoría, 2 de ejercicios a mano, 3 de programación, 1 de interpretación física y 1 de evaluación), distribuibles en varias sesiones. No se pretende memorizar una biblioteca: la meta es convertir mediciones imperfectas en evidencia científica reproducible.

## 0. Ruta de estudio y fuentes

Aprenderás a inspeccionar CSV, representar magnitudes con unidades, diagnosticar ruido y datos faltantes, integrar experimentos y metadatos, crear variables físicas, visualizar distribuciones y residuos, ajustar transformaciones sin fuga de datos y aplicar interpolación, diferenciación e integración numéricas. Al final resolverás un problema inverso sencillo de enfriamiento y prepararás sus datos para un modelo de ML.

Bhatia, capítulos 3 y 4, establece las etapas de limpieza, integración, transformación, reducción y codificación, seguidas de implementación. Zhang et al., §2.2, desarrolla lectura de archivos, preparación de entradas/objetivos y conversión a arreglos/tensores; §2.4.2 desarrolla visualización con Matplotlib. Adoptaremos esa secuencia conceptual, pero modificaremos el orden práctico: las transformaciones que aprenden estadísticas deben ajustarse **después de separar el entrenamiento**. La física experimental, el tratamiento de incertidumbre, los métodos de SciPy y los ejemplos son ampliaciones didácticas explícitas, no transcripciones de los libros. Véanse las [referencias](referencias.md).

| Sesión | Actividad | Producto |
|---|---|---|
| A | Secciones 1–8 | Tabla auditada y diccionario de datos |
| B | Secciones 9–14 | Preprocesamiento sin fuga y gráficas |
| C | Secciones 15–20 | Interpolación, derivadas e integración |
| D | Secciones 21–24 | Ajuste, evaluación y proyecto |

## 1. De una ley física a un conjunto de mediciones

En la Clase 03 trabajamos con arreglos homogéneos: cada elemento tenía un tipo numérico. En un laboratorio real aparecen además identificadores, unidades, categorías de sensor, fechas, muestras ausentes y registros repetidos. Una tabla es una forma de representar esa información sin destruir su significado.

Consideremos un cuerpo inicialmente caliente en una habitación. Si el intercambio de calor es proporcional a la diferencia de temperatura, la capacidad calorífica es aproximadamente constante y el ambiente permanece a temperatura $T_a$, la ley de Newton del enfriamiento conduce a

$$C\frac{dT}{dt}=-hA_s(T-T_a),\qquad k=\frac{hA_s}{C}>0.$$

Aquí $C$ es la capacidad calorífica en J/K, $h$ el coeficiente de intercambio en W/(m² K), $A_s$ el área en m² y $k$ una constante en s⁻¹. Definimos $u=T-T_a$. Separando variables:

$$\frac{du}{u}=-k\,dt,\qquad \ln\left|\frac{u(t)}{u(0)}\right|=-kt.$$

Si $T_0>T_a$, la solución es

$$\boxed{T(t)=T_a+(T_0-T_a)e^{-kt}}.$$

El caso $u(0)=0$ se resuelve directamente: $T(t)=T_a$. Esta expresión es el **modelo directo**. Si conocemos $T_a$, $T_0$ y $k$, calculamos $T$. El problema inverso consiste en estimar $k$ a partir de mediciones. Para hacerlo no basta con utilizar una función de ajuste: primero debemos averiguar qué representan los datos.

### 1.1 Medición, error y ruido

Representaremos la lectura de un sensor por

$$y_i=T(t_i;\theta)+b_s+\varepsilon_i,$$

donde $\theta=(T_0,T_a,k)$, $b_s$ es un sesgo instrumental y $\varepsilon_i$ un error aleatorio. Un sesgo constante no se elimina aumentando el número de lecturas. El ruido aleatorio de media cero puede atenuarse promediando mediciones independientes; esa independencia debe justificarse. Una deriva temporal exige otro modelo. Una lectura atípica puede ser un fallo o un fenómeno genuino.

Ejemplo: si cuatro lecturas de un sensor en equilibrio son 24.8, 25.1, 25.0 y 25.1 °C, la media es 25.0 °C; las desviaciones son −0.2, 0.1, 0 y 0.1 °C. La desviación estándar muestral es $\sqrt{0.06/3}=0.1414$ °C. La incertidumbre estándar de la media sería $s/\sqrt4=0.0707$ °C bajo supuestos de independencia y estabilidad. Si el instrumento tiene un sesgo de +0.5 °C, la media sigue sesgada. No confundas dispersión, incertidumbre y exactitud.

## 2. El ciclo de preprocesamiento

Bhatia distingue limpieza, integración, transformación y reducción. Para un experimento científico añadiremos controles de procedencia y validación independiente.

```mermaid
flowchart TD
 A[Mediciones crudas + metadatos] --> B[Auditoría: tipos, unidades, claves]
 B --> C[Correcciones físicas deterministas y banderas]
 C --> D[Separar por experimento o tiempo]
 D --> E[Entrenamiento]
 D --> F[Prueba reservada]
 E --> G[Ajustar imputación y escalamiento]
 G --> H[Transformar entrenamiento]
 G --> I[Aplicar mismos parámetros a prueba]
 F --> I
 H --> J[Ajustar modelo]
 J --> K[Evaluación en prueba]
 I --> K
```

Las transformaciones fijas (por ejemplo, segundos a minutos según una unidad documentada) no necesitan estimar parámetros del conjunto. En cambio una mediana, media, desviación estándar, cuantil o PCA sí depende de los datos. Si se calcula usando la prueba, se está permitiendo que influya en el entrenamiento. En esta clase preservaremos los datos crudos y documentaremos cada decisión.

## 3. Pandas: Series, DataFrame e índices

Una `Series` es una secuencia unidimensional con etiquetas de índice; un `DataFrame` es una tabla con columnas que pueden tener tipos distintos. Cada fila debe corresponder a una unidad observacional definida. En ML las características de una muestra se organizan normalmente en las columnas de $X\in\mathbb R^{N\times d}$ y el objetivo en $y\in\mathbb R^N$. En Pandas las etiquetas permiten alinear datos: no son meramente posiciones como en una lista.

```python
import pandas as pd
import numpy as np

df = pd.DataFrame({
    't_s': [0., 10., 20., 30., 40.],
    'T_C': [80., 74., np.nan, 64., 60.],
    'sensor': ['A', 'A', 'A', 'A', 'A']
})
print(df)
print(df.shape, df.dtypes)
print(type(df['T_C']))           # Series
print(type(df[['T_C']]))         # DataFrame
print(df[['t_s','T_C']].to_numpy(dtype=float).shape)
```

| Operación | Sintaxis | Observación |
|---|---|---|
| Selección de columna | `df['T_C']` | Series |
| Varias columnas | `df[['t_s','T_C']]` | DataFrame, conserva dos ejes |
| Selección por etiqueta | `df.loc[0:2, 'T_C']` | Incluye etiqueta 2 si existe |
| Selección por posición | `df.iloc[0:2, 1]` | Excluye posición 2 |
| Máscara | `df.loc[df['t_s'] >= 20]` | Filas que cumplen la condición |
| Copia independiente | `df.copy()` | Evita depender de modificaciones de otro objeto |
| Ordenación | `df.sort_values('t_s')` | No cambia el significado del índice automáticamente |

### 3.1 Alineación por etiquetas: un error silencioso

```python
s1 = pd.Series([10.,20.], index=['A','B'])
s2 = pd.Series([2.,1.], index=['B','A'])
print(s1+s2)  # A: 11, B: 22
```

Si convirtiéramos ambas Series a NumPy sin alinear índices, obtendríamos 12 y 21: una asociación incorrecta de sensores. Antes de convertir a arreglos, comprueba correspondencia entre filas y objetivos. Para asignar un resultado a una tabla filtrada, usa `.loc` sobre una copia explícita.

## 4. Lectura y escritura de CSV reproducibles

Un archivo CSV es texto estructurado mediante separadores; no preserva tipos, unidades o metadatos por sí solo. No debemos confiar en la apariencia de una hoja de cálculo. El punto decimal y la coma como separador pueden variar entre sistemas.

```python
from io import StringIO
texto = '''experimento;t_s;T_C;sensor
E1;0;80,0;A
E1;10;74,2;A
E1;20;NA;A
E1;30;64,1;A
'''
raw = pd.read_csv(StringIO(texto), sep=';', decimal=',',
                  na_values=['NA','-999'], dtype={'experimento':'string','sensor':'string'})
print(raw)
raw.info()
```

En un archivo físico se reemplaza `StringIO(texto)` por una ruta `Path('mediciones.csv')`. Para exportar `df.to_csv('limpio.csv', index=False, encoding='utf-8')`; `index=False` evita introducir un índice accidental como característica. Un archivo crudo nunca debe sobrescribirse. El notebook trabaja con CSV sintéticos en memoria para funcionar sin descargas ni rutas absolutas; los estudiantes pueden sustituirlos por copias de sus propios archivos.

### 4.1 Diccionario de datos

| Campo | Tipo | Unidad o significado | Rol |
|---|---|---|---|
| experimento | texto | Identificador de ensayo | Agrupación, no entrada arbitraria |
| t_s | real | s desde inicio | Entrada |
| T_C | real | °C, lectura | Objetivo en enfriamiento |
| Ta_C | real | °C, ambiente | Entrada o parámetro conocido |
| sensor | categoría | A/B | Metadato o entrada categórica |
| offset_C | real | °C, sesgo calibrado | Corrección conocida |

La unidad Celsius es válida para diferencias de temperatura; para cocientes de temperaturas absolutas o leyes como Stefan–Boltzmann debemos usar kelvin. La conversión es $T_K=T_{°C}+273.15$. A diferencia de multiplicar por un factor, la conversión Celsius–kelvin incluye un desplazamiento. Una característica estandarizada carece de unidad, pero no se convierte por ello en una magnitud física universal.

## 5. Auditoría inicial de calidad

Antes de entrenar nada, examina tamaño, primeras/últimas filas, tipos, valores ausentes, duplicados y rangos. Registra conteos antes y después de cada etapa.

```python
print(raw.head())
print(raw.shape)
print(raw.isna().sum())
print(raw.isna().mean().mul(100))  # porcentajes
print(raw.describe(include='all'))
print(raw.duplicated().sum())
```

Un código de error como −999 debe interpretarse según el manual del instrumento, no mediante una regla universal. Un `0` puede ser una medición legítima. `NaN` representa ausencia numérica, `None` ausencia de objeto y `pd.NA` ausencia en tipos anulables. No uses `x == np.nan`: utiliza `pd.isna(x)` o `np.isnan` en arreglos numéricos. `np.inf` no es NaN; conviene comprobar finitud con `np.isfinite`.

### 5.1 Duplicados, réplicas y consistencia

Un registro exacto repetido por un fallo de exportación se puede eliminar con `drop_duplicates()`, dejando constancia. Dos lecturas tomadas deliberadamente en el mismo instante son réplicas, no necesariamente duplicados. Una clave `experimento,t_s,sensor` debe ser única solo cuando el protocolo así lo establece. Si dos lecturas diferentes tienen la misma clave, inspecciónalas antes de promediar.

```python
clave = ['experimento','t_s','sensor']
print(raw.loc[raw.duplicated(clave, keep=False)])
```

En un ensayo se debe comprobar monotonicidad temporal, coherencia de unidades, rango del sensor y correspondencia entre identificadores. Usa `pd.to_numeric(..., errors='coerce')` para detectar texto no convertible y conserva la máscara de los registros que se volvieron ausentes; no conviertas errores silenciosamente sin contabilizarlos.

## 6. Datos faltantes: qué podemos y qué no podemos inferir

Bhatia §3.2.1 y Zhang §2.2.2 comparan eliminación e imputación. Una observación perdida puede depender del azar, de otras variables observadas o del propio valor no observado. En estadística se denominan MCAR, MAR y MNAR, respectivamente (ampliación conceptual; se formalizarán en probabilidad). No se puede distinguir con certeza el mecanismo solo a partir de una tabla incompleta.

| Estrategia | Ventaja | Riesgo |
|---|---|---|
| Eliminar filas | Conserva solo observaciones reales | Pérdida de información y posible sesgo |
| Media | Simple y reproducible | Reduce artificialmente dispersión |
| Mediana | Menos sensible a extremos | No conserva dinámica temporal |
| Moda/categoría desconocida | Adecuada para categorías | Puede introducir asociaciones artificiales |
| Interpolación temporal | Respeta orden local | Falla en saltos, huecos grandes y bordes |
| Modelo de imputación | Aprovecha relaciones multivariadas | Añade hipótesis, costo y error |

Para un objetivo supervisado faltante, en esta etapa se excluye esa fila del entrenamiento y la evaluación de etiquetas. No sustituyas la etiqueta con una predicción y después la contabilices como medición real. Para características, ajusta imputadores en entrenamiento y aplica después a otros conjuntos. En análisis físico, presenta los valores estimados como tales y conserva una bandera de imputación.

### Ejercicio resuelto 1 — media, mediana e impacto sobre la varianza

Para los valores observados [20, 22, 24, 100] y un dato perdido, la media es 41.5, la mediana 23. La suma de cuadrados respecto a la media es 4571; la varianza poblacional observada es 1142.75. Al rellenar con 41.5, la suma de cuadrados no cambia y se divide por 5: 914.2. En general, si existen $n$ observaciones y $m$ faltantes rellenados con la media observada,

$$\bar x'=\bar x,\qquad \sigma'^2=\frac{n}{n+m}\sigma^2.$$

La reducción de varianza no significa que el sensor haya mejorado. El valor 100 influye mucho en la media, por eso la mediana puede ser preferible si existe contaminación; no es una regla universal. Para una serie de temperatura temporal, ni 41.5 ni 23 necesariamente representan el instante perdido.

```python
s = pd.Series([20.,22.,24.,100.,np.nan])
print(s.mean(),s.median())
print(s.var(ddof=0), s.fillna(s.mean()).var(ddof=0))
```

## 7. Ruido y observaciones atípicas

Bhatia §3.2.1 discute suavizado por intervalos, agrupación y regresión. Distingue el *diagnóstico* de la *decisión*: una lectura atípica puede ser información relevante (p. ej., una transición de fase). Un dato fuera del rango declarado del sensor o con código de fallo sí tiene evidencia instrumental para invalidarlo. Un umbral estadístico no es una prueba de fallo.

### 7.1 Rango intercuartílico (IQR)

Sean $Q_1$ y $Q_3$ los cuantiles 0.25 y 0.75. Definimos

$$IQR=Q_3-Q_1,\qquad L=Q_1-1.5IQR,\qquad U=Q_3+1.5IQR.$$

Ejemplo: [9, 10, 10, 11, 12, 13, 30]. Con interpolación lineal de cuantiles, $Q_1=10$, $Q_3=12.5$, $IQR=2.5$, límites 6.25 y 16.25. Se marca 30, no se borra automáticamente.

```python
s = pd.Series([9,10,10,11,12,13,30])
q1,q3 = s.quantile([.25,.75]); iqr = q3-q1
flag = ~s.between(q1-1.5*iqr, q3+1.5*iqr)
print(s[flag])
```

### 7.2 Mediana y MAD

$$MAD=\operatorname{mediana}(|x_i-\operatorname{mediana}(x)|).$$

Si la distribución subyacente es normal, $1.4826\,MAD$ es una estimación robusta de la escala. Un indicador robusto es $(x_i-\operatorname{mediana}x)/(1.4826MAD)$; si MAD=0, el cociente no es válido. Un umbral fijo exige contexto. En una señal de enfriamiento, la tendencia física cambia con el tiempo: un detector global puede marcar erróneamente las temperaturas iniciales. Es preferible estudiar residuos respecto a un modelo físico, ruido local o un rango de calibración conocido.

### 7.3 Binning y discretización

Los intervalos de igual ancho preservan significado físico (por ejemplo, 20–30 °C), pero pueden quedar desigualmente poblados. Los intervalos de igual frecuencia aproximan cantidades similares de datos, pero no conservan el mismo ancho físico. `pd.cut` permite intervalos fijos, `pd.qcut` cuantiles (puede haber fronteras repetidas). Convertir valores continuos en categorías pierde resolución. El promedio o mediana dentro de un bin puede reducir ruido y borrar estructura temporal; no ordenes una señal temporal por amplitud para luego pretender que conservas su dinámica.

## 8. Integración de fuentes y agregación

Bhatia §3.2.2 trata la integración: resolver diferencias de esquema, unidades y redundancias entre fuentes. Supongamos que el sensor A posee un sesgo conocido de +0.4 °C y B de −0.2 °C. Si $T_{\rm lectura}=T_{\rm real}+b_s$, corregimos $T_{\rm corr}=T_{\rm lectura}-b_s$.

```python
lecturas = pd.DataFrame({'sensor':['A','B','A'], 'T_C':[30.4,29.8,40.4]})
cal = pd.DataFrame({'sensor':['A','B'], 'offset_C':[.4,-.2]})
unido = lecturas.merge(cal, on='sensor', how='left', validate='many_to_one', indicator=True)
assert unido['_merge'].eq('both').all()
unido['T_corr_C'] = unido['T_C'] - unido['offset_C']
print(unido)
```

El resultado es 30, 30, 40 °C. `validate='many_to_one'` evita multiplicar filas por claves repetidas en calibración. `left` conserva lecturas sin calibración para identificarlas; un `inner` podría perderlas sin advertencia. No confundas `merge` (asociación por claves) con `concat` (apilamiento de tablas con esquema compatible). Una calibración obtenida con mediciones independientes y conocida antes del experimento puede aplicarse a todos los grupos; una calibración estimada con los propios datos de prueba es otro problema.

### 8.1 Agrupar sin perder la unidad de observación

```python
resumen = unido.groupby('sensor')['T_corr_C'].agg(['count','mean','std'])
print(resumen)
```

`count` cuenta valores no ausentes y `size` filas. La media de A es 35 °C, B es 30 °C; eso no prueba que A mida más alto: los instantes y condiciones pueden diferir. Para comparar repetición experimental, agrupa por condiciones comparables. La reducción por agregación debe ser coherente con la pregunta científica. Un promedio de experimentos con diferentes números de observaciones no es necesariamente igual al promedio de sus medias.

## 9. Transformación, reducción y construcción de características físicas

Bhatia §3.2.3–3.2.4 estudia agregación, escalamiento, selección, discretización y reducción dimensional. No todas las columnas son características útiles. Una variable derivada debería estar disponible en el instante de predicción y no contener inadvertidamente el resultado que se intenta predecir.

Ejemplos físicos:

| Mediciones originales | Característica derivada | Condición |
|---|---|---|
| Temperaturas T y Ta | T−Ta | Ta conocida; si T es objetivo, no usar T−Ta como entrada |
| Fuerza y desplazamiento | Trabajo aproximado | Trayectoria y signo definidos |
| Velocidades vx, vy, vz | Norma de la velocidad | Componentes en la misma unidad |
| Ventana de señal acústica | RMS, energía relativa | Ventana disponible antes de la decisión |
| Tiempo y temperatura absoluta | t, Ta | No usar tiempo futuro para pronóstico causal |

Para una señal de tensión muestreada uniformemente, la amplitud eficaz es $V_{RMS}=\sqrt{N^{-1}\sum_i v_i^2}$. Tiene unidades de V. Si la tensión está sobre una resistencia conocida R, la potencia media es $V_{RMS}^2/R$. La suma $\sum v_i^2\Delta t$ tiene unidades V²·s; no es energía en J sin conocer la relación física del circuito. Una característica debe incluir su significado, no solamente una fórmula.

La **selección** conserva algunas columnas originales. La **extracción** construye variables nuevas; PCA combina columnas en direcciones de máxima varianza. La deducción espectral y el cambio de base se estudiarán en álgebra lineal. Reducir dimensiones puede ocultar señales débiles científicamente relevantes; no elijas solo por varianza sin examinar el objetivo.

## 10. Datos categóricos

Una variable nominal no tiene orden intrínseco (sensor A, B, C). Una ordinal sí (bajo, medio, alto, según umbrales explícitos). Bhatia §§3.3 y 4.4 y Zhang §2.2.2 utilizan codificación categórica. Si asignamos A=0, B=1, C=2, un algoritmo que emplea distancias podría interpretar que C está dos veces más lejos de A que B. No existe esa distancia física.

One-hot representa cada categoría con un vector canónico:

$$A\mapsto(1,0,0),\quad B\mapsto(0,1,0),\quad C\mapsto(0,0,1).$$

```python
sensores = pd.Series(['A','C','B','A'], name='sensor')
print(pd.get_dummies(sensores, dtype=int))
```

Para un conjunto fijo de datos sirve `get_dummies`. Para entrenamiento y prueba separados, es mejor ajustar un `OneHotEncoder` en entrenamiento y transformar ambos con el mismo vocabulario. `handle_unknown='ignore'` genera ceros para categorías nuevas; registra esas apariciones y no presupongas que el modelo extrapola bien. No uses identificadores únicos arbitrarios como predictores. Para regresión con intercepto, todas las columnas one-hot de una variable son linealmente dependientes junto con la columna de unos; el ajuste de predicciones puede seguir siendo posible, pero los coeficientes pueden no ser identificables de manera única.

## 11. Separación de datos y fuga de información

En aprendizaje supervisado, reserva datos para evaluar el modelo. La unidad de separación depende de qué significa generalizar: si queremos predecir un nuevo ensayo de enfriamiento, todas las lecturas de ese ensayo deben estar en prueba o entrenamiento, no repartidas. En pronóstico temporal debe preservarse el orden. La validación, cuando se ajustan hiperparámetros, es diferente de la prueba final. Con pocas campañas, las métricas serán inestables: no afirmes generalización amplia por tener muchas filas correlacionadas.

```python
from sklearn.model_selection import GroupShuffleSplit
# df: tabla de mediciones con columna 'experimento'
split = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42)
# train_idx, test_idx = next(split.split(df, groups=df['experimento']))
# train = df.iloc[train_idx].copy(); test = df.iloc[test_idx].copy()
```

El fragmento indica cómo usar la interfaz; el laboratorio ofrece un ejemplo ejecutable completo con grupos. No mezcles aleatoriamente ventanas acústicas solapadas del mismo registro ni imágenes del mismo espécimen si quieres medir rendimiento en espécimen nuevo. No utilices el objetivo para construir entradas que no existirían al predecir.

### Ejercicio resuelto 2 — demostrar la fuga por imputación

Datos de entrenamiento [1, 3, faltante] y prueba [101, faltante]. La media observada del entrenamiento es 2. Si se calcula la media global, es 35. El faltante del entrenamiento pasaría de 2 a 35 exclusivamente por información de prueba. No necesitamos una etiqueta de prueba para producir fuga; basta usar su distribución. Solución correcta: estimar 2 con entrenamiento y rellenar ambos faltantes con 2. El resultado puede ser una mala imputación para el grupo de prueba: eso revela un desplazamiento de distribución, no autoriza aprender de la prueba.

## 12. Escalamiento: deducción y significado geométrico

Considera dos experimentos con diferencia de temperatura 10 °C y diferencia de tiempo 0.1 s. Una distancia euclídea calculada directamente combinaría unidades incompatibles. En un espacio de características, la escala elegida define la importancia relativa de las diferencias. No es una distancia física sin un modelo métrico apropiado. Bhatia §§3.2.3 y 4.6 desarrolla min–max y estandarización.

### 12.1 Normalización min–max

Queremos una transformación afín $z=ax+b$ que cumpla $z(x_{min})=0$ y $z(x_{max})=1$. Restando las ecuaciones obtenemos

$$a=\frac1{x_{max}-x_{min}},\qquad b=-\frac{x_{min}}{x_{max}-x_{min}},$$

$$\boxed{z=\frac{x-x_{min}}{x_{max}-x_{min}}}.$$

Ejemplo: entrenamiento [20, 30, 50] °C. Rango=30 °C; transformaciones [0, 1/3, 1]. Una prueba de 65 °C produce 1.5. Esto es correcto: la prueba puede quedar fuera del intervalo de entrenamiento. No recalcules el rango ni recortes automáticamente. Si el rango es cero, la fórmula manual es indefinida; detecta columnas constantes. `MinMaxScaler` maneja esa situación con una convención de escala. El inverso de una transformación no degenerada es $x=x_{min}+z(x_{max}-x_{min})$.

### 12.2 Estandarización z-score

$$\mu=\frac1N\sum_i x_i,\quad \sigma=\sqrt{\frac1N\sum_i(x_i-\mu)^2},\quad z_i=\frac{x_i-\mu}{\sigma}.$$

Si $\sigma>0$, entonces

$$\frac1N\sum_i z_i=\frac{\sum_i x_i-N\mu}{N\sigma}=0,$$

$$\frac1N\sum_i z_i^2=\frac{\sum_i (x_i-\mu)^2}{N\sigma^2}=1.$$

Así la media poblacional empírica del conjunto ajustado es 0 y su varianza con divisor N es 1. `StandardScaler` usa esa convención (`ddof=0`); `Series.std()` por defecto usa N−1. Estandarizar no convierte una distribución en gaussiana ni garantiza ausencia de extremos. No implica que la media de prueba sea 0. El inverso es $x=\mu+\sigma z$.

### Ejercicio resuelto 3 — calcular ambos escaladores

Datos de entrenamiento [2, 4, 6] A. Min–max: [0, .5, 1]. Media: 4 A. Varianza poblacional: $(4+0+4)/3=8/3$ A², desviación $\sqrt{8/3}=1.63299$ A. Z-scores [−1.22474,0,1.22474]. Prueba x=8 A: min–max=1.5, z=2.44949. No recalcular parámetros en prueba.

```python
from sklearn.preprocessing import MinMaxScaler, StandardScaler
xtr = np.array([2.,4.,6.]).reshape(-1,1)
xte = np.array([[8.]])
for scaler in (MinMaxScaler(), StandardScaler()):
    ztr = scaler.fit_transform(xtr)
    zte = scaler.transform(xte)
    print(ztr.ravel(), zte.ravel())
    assert np.allclose(scaler.inverse_transform(zte), xte)
```

### 12.3 Escalamiento robusto y cuándo no escalar

Una alternativa es $z=(x-\operatorname{mediana}x)/IQR$, implementada por `RobustScaler` con sus opciones habituales. Es menos sensible a extremos, pero no elimina la contaminación ni transforma la distribución en normal. Un IQR nulo exige una convención o revisión. Los árboles de decisión suelen ser poco sensibles a transformaciones monótonas de escala; los métodos de distancia y la optimización por gradiente sí suelen depender de ella. No existe una transformación óptima universal. No escales identificadores o banderas binarias sin razón. No confundir min–max con normalización de vectores a norma unitaria.

### 12.4 Relación con el modelo lineal

Si $z=(x-\mu)/\sigma$ y $\hat y=w_z z+b_z$, entonces en unidades originales

$$\hat y=\frac{w_z}{\sigma}x+b_z-\frac{w_z\mu}{\sigma},\quad w_x=w_z/\sigma,\quad b_x=b_z-w_z\mu/\sigma.$$

La predicción es equivalente al cambiar parámetros; la escala modifica la geometría de optimización, no la ley física. Ejemplo: $\mu=4$ A, $\sigma=2$ A, $w_z=20$ V, $b_z=40$ V: obtenemos $V=10I$, una resistencia 10 Ω. Un coeficiente en espacio estandarizado no debe interpretarse automáticamente como una constante física.

## 13. Pipeline reproducible con scikit-learn

Un pipeline encapsula operaciones en orden. `fit` aprende estadísticas y parámetros, `transform` aplica transformaciones ya ajustadas, `predict` estima objetivos. `ColumnTransformer` aplica procesos distintos a columnas numéricas y categóricas. Con validación cruzada, se debe ajustar todo el pipeline dentro de cada pliegue. El laboratorio usa esta estructura:

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

numericas = Pipeline([
    ('imputar', SimpleImputer(strategy='median')),
    ('escalar', StandardScaler())])
categoricas = Pipeline([
    ('imputar', SimpleImputer(strategy='most_frequent')),
    ('codificar', OneHotEncoder(handle_unknown='ignore'))])
pre = ColumnTransformer([
    ('num', numericas, ['t_s','Ta_C']),
    ('cat', categoricas, ['sensor'])])
modelo = Pipeline([('pre',pre),('reg',LinearRegression())])
# modelo.fit(X_train,y_train)
# y_pred = modelo.predict(X_test)
```

La regresión lineal es aquí un modelo de referencia deliberadamente sencillo; su inadecuación para un enfriamiento exponencial será parte de la interpretación. La regresión se estudiará con más profundidad en el Módulo II. Evita ajustar el pipeline a la tabla completa antes de separar datos, e inspecciona `get_feature_names_out()` para saber qué se generó. En un problema real, revisa la incertidumbre, las categorías nuevas y las características totalmente faltantes.

## 14. Matplotlib: la gráfica como instrumento de diagnóstico

Una visualización científica debe permitir comparar cantidades sin esconder unidades, condiciones o incertidumbre. Zhang §2.4.2 usa Matplotlib para visualizar funciones y sus pendientes. Aquí distinguimos datos de modelos y estimaciones.

| Gráfico | Pregunta | Precaución |
|---|---|---|
| Dispersión (`scatter`) | ¿Cómo se relacionan mediciones? | No implica causalidad |
| Línea (`plot`) | ¿Cuál es la evolución temporal? | Ordenar t; no conectar huecos como datos reales |
| Histograma (`hist`) | ¿Cuál es la distribución? | El ancho de bin cambia el aspecto |
| Caja (`boxplot`) | ¿Hay asimetría o extremos? | Los bigotes no son intervalos de confianza |
| Residuos | ¿El modelo falla sistemáticamente? | Analizar estructura, no solo MSE |
| Barras de error (`errorbar`) | ¿Qué incertidumbre tiene cada punto? | Especificar si es s, SEM u otra cantidad |

```python
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7,4))
ax.scatter([0,10,30],[80,74,64], label='Medido')
ax.scatter([20],[69], marker='x', label='Interpolado')
ax.set(xlabel='Tiempo (s)', ylabel='Temperatura (°C)')
ax.legend(); ax.grid(alpha=.25); plt.show()
```

No etiquetes una banda de ±s como intervalo de confianza del 95 %. Un histograma normalizado a densidad tiene área total aproximadamente 1; no necesariamente suma de alturas 1. Usa escalas logarítmicas solo para valores positivos y cuando tengan interpretación. Las gráficas del laboratorio conservan observaciones marcadas, modelos y residuos, y distinguen datos sintéticos de experimentos reales.

## 15. Introducción a SciPy y métodos numéricos

NumPy aporta arreglos y álgebra numérica. SciPy ofrece algoritmos especializados en interpolación (`interpolate`), integración (`integrate`), optimización (`optimize`), señales (`signal`), estadística (`stats`) y otros dominios. Son ampliaciones computacionales del curso, no secciones de Bhatia que expliquen SciPy. Utilizaremos rutinas junto con deducciones a mano para que el algoritmo no sea una caja negra.

Las mediciones son muestras discretas de funciones continuas; no determinan de forma única el comportamiento entre ellas. Toda reconstrucción requiere un supuesto de regularidad, modelo o escala temporal.

## 16. Interpolación lineal

Dados $(t_0,y_0)$ y $(t_1,y_1)$ con $t_1>t_0$, imponemos una recta que pase por ambos:

$$y(t)=a(t-t_0)+y_0,\qquad a=\frac{y_1-y_0}{t_1-t_0}.$$

$$\boxed{y(t)=(1-\alpha)y_0+\alpha y_1,\quad \alpha=\frac{t-t_0}{t_1-t_0}}.$$

Para $t\in[t_0,t_1]$, $0\le\alpha\le1$: la estimación es una combinación convexa. Fuera del intervalo estamos extrapolando, con riesgo mayor.

### Ejercicio resuelto 4 — recuperar una temperatura ausente

Si a 10 s tenemos 74 °C y a 30 s tenemos 64 °C, estimar a 20 s:

$$\alpha=(20-10)/(30-10)=1/2,\qquad T(20)=69\;°C.$$

Si el enfriamiento fuera exponencial y Ta=20 °C, la diferencia de temperatura a la mitad sería la media geométrica de 54 y 44: $T(20)=20+\sqrt{54\times44}\approx68.744$ °C. La interpolación lineal sobreestima en ~0.256 °C en este ejemplo; no sabemos el error real sin conocer el modelo verdadero.

```python
from scipy.interpolate import PchipInterpolator
xp = np.array([0.,10.,30.,40.]); yp=np.array([80.,74.,64.,60.])
print(np.interp(20,xp,yp))  # 69
pchip=PchipInterpolator(xp,yp,extrapolate=False)
print(pchip(20))
```

PCHIP es un interpolador cúbico que conserva monotonía en datos monótonos y suele evitar sobreoscilaciones de splines cúbicos sin restricciones. No elimina ruido; pasa por los datos. `np.interp` por defecto devuelve valores extremos fuera del intervalo; controla explícitamente el dominio o usa `left=np.nan, right=np.nan`. Ordena los puntos, evita abscisas repetidas y no interpoles a través de ensayos diferentes.

### 16.1 Error de aproximación

Si $f$ tiene segunda derivada continua, el error de interpolación lineal en un punto interior puede escribirse

$$f(t)-p_1(t)=\frac{f''(\xi)}2(t-t_0)(t-t_1),\quad \xi\in(t_0,t_1).$$

Como el máximo de $|(t-t_0)(t-t_1)|$ es $h^2/4$, con $h=t_1-t_0$,

$$|f(t)-p_1(t)|\le \frac{h^2}8\max_{[t_0,t_1]}|f''|.$$

No confundir este límite de error de aproximación de una función suave con el error adicional de sensores ruidosos. En predicción causal, interpolar con puntos posteriores a la decisión puede constituir fuga de información. En reconstrucción retrospectiva de una señal completa, se puede permitir si se documenta.

## 17. Suavizado de señales y ruido

Una media móvil centrada de ancho impar $M=2q+1$ es

$$\tilde y_i=\frac1M\sum_{j=-q}^{q}y_{i+j}.$$

Para ruido independiente de media cero y varianza $\sigma^2$, la varianza del promedio de M muestras es $\sigma^2/M$ (si son independientes). Si existe correlación, aparecen términos de covarianza. Para una función que varía significativamente en la ventana, la media móvil introduce sesgo: mezcla estados físicos distintos. Una media móvil centrada utiliza futuro y no es causal. En los bordes, la ventana no está completa y se requiere una política explícita.

```python
s = pd.Series([0.,1.,3.,1.,0.])
print(s.rolling(3,center=True,min_periods=3).mean())
```

Resultados: NaN, 4/3, 5/3, 4/3, NaN. El pico de 3 se ha reducido a 1.667: el filtro puede eliminar un pulso real, no solo ruido. El filtro Savitzky–Golay ajusta localmente un polinomio de bajo grado y puede preservar formas suaves mejor que un promedio; exige muestreo regular para el uso ordinario. En el laboratorio comparamos ambas opciones con una referencia sintética conocida, no pretendemos que cualquier filtro sea el mejor.

## 18. Diferenciación numérica y amplificación de ruido

La velocidad es $v=dx/dt$. Para un paso uniforme $h$, desarrollamos Taylor:

$$x(t+h)=x(t)+hx'(t)+\frac{h^2}{2}x''(t)+\frac{h^3}{6}x'''(t)+\cdots$$

$$x(t-h)=x(t)-hx'(t)+\frac{h^2}{2}x''(t)-\frac{h^3}{6}x'''(t)+\cdots$$

Restando y dividiendo por $2h$:

$$\frac{x(t+h)-x(t-h)}{2h}=x'(t)+\frac{h^2}{6}x'''(t)+O(h^4)$$

si la función es suficientemente suave. La diferencia central tiene error de truncamiento $O(h^2)$, mientras que la progresiva $(x(t+h)-x(t))/h$ tiene error $O(h)$.

Para ruido independiente $\epsilon$ de varianza $\sigma^2$ en ambas mediciones, la parte ruidosa de la derivada central tiene varianza

$$\operatorname{Var}\left(\frac{\epsilon_{i+1}-\epsilon_{i-1}}{2h}\right)=\frac{\sigma^2}{2h^2}.$$

Por eso disminuir h no mejora necesariamente una derivada experimental: reduce error de truncamiento, pero amplifica ruido. La diferencia progresiva tiene varianza $2\sigma^2/h^2$. `np.gradient(y,t)` permite tiempos no uniformes; no aplicar la fórmula uniforme sin comprobar el espaciado. En los extremos usa aproximaciones unilaterales (orden configurable).

### Ejercicio resuelto 5 — velocidad y aceleración

Para $x=t^2$ m con t en s, en t=1 y h=0.1 s:

$$v\approx\frac{1.1^2-0.9^2}{0.2}=2.0\;\mathrm{m/s}.$$

La segunda diferencia central es

$$a\approx\frac{x(t+h)-2x(t)+x(t-h)}{h^2}=\frac{1.21-2+0.81}{0.01}=2\;\mathrm{m/s^2}.$$

Son exactas en aritmética ideal para este polinomio. Para ruido de posición de 0.01 m de desviación estándar, la derivada central con h=0.1 s tiene desviación de ruido $0.01/(\sqrt2\cdot0.1)=0.0707$ m/s; con h=0.01 s sube a 0.707 m/s. El laboratorio utiliza un oscilador para comprobar este efecto.

## 19. Integración numérica: regla del trapecio y Simpson

Para una fuerza variable a lo largo de una trayectoria unidimensional, el trabajo es $W=\int_{x_a}^{x_b}F(x)\,dx$. Si aproximamos F en cada subintervalo por una recta, su integral es el área de un trapecio:

$$\int_{x_i}^{x_{i+1}}F(x)dx\approx\frac{x_{i+1}-x_i}2(F_i+F_{i+1}).$$

Sumando, incluso con espaciado no uniforme,

$$W_h=\sum_{i=0}^{N-2}\frac{x_{i+1}-x_i}2(F_i+F_{i+1}).$$

La regla de Simpson compuesta para subintervalos uniformes de ancho h y número par de subintervalos aproxima con polinomios cuadráticos:

$$I\approx\frac h3(f_0+4f_1+2f_2+4f_3+\cdots+4f_{n-1}+f_n).$$

Para funciones suficientemente suaves, el error global del trapecio compuesto uniforme es $O(h^2)$ y el de Simpson clásico $O(h^4)$. No se garantiza ese orden para señales ruidosas o discontinuas. Las funciones de SciPy permiten pasar coordenadas `x`; aquí estudiaremos el caso uniforme en Simpson. `quad` integra una función evaluable adaptativamente, no directamente un conjunto discreto ruidoso; su estimación de error no es incertidumbre instrumental.

### Ejercicio resuelto 6 — trabajo del resorte y comparación

Con fuerza externa cuasiestática $F=kx$ para k=20 N/m y desplazamiento de 0 a 0.4 m,

$$W=\int_0^{0.4}20x\,dx=10(0.4)^2=1.6\;\mathrm J.$$

Para x=[0,0.1,0.2,0.3,0.4] m, F=[0,2,4,6,8] N, los cuatro trapecios valen 0.1, 0.3, 0.5 y 0.7 J. Suma=1.6 J: exacta para una función lineal. Para una fuerza $F=3x^2$ con x de 0 a 2 m, en x=[0,1,2] tenemos F=[0,3,12]; trapecio=9 J, Simpson=8 J, integral analítica=8 J. (El coeficiente 3 tiene unidad N/m²). El signo del trabajo del resorte sería el opuesto al de la fuerza externa al estirarlo.

```python
from scipy.integrate import trapezoid, simpson, quad
x=np.array([0.,1.,2.]); F=3*x**2
print(trapezoid(F,x=x),simpson(F,x=x),quad(lambda x:3*x*x,0,2))
```

No ordenar las coordenadas indiscriminadamente si el orden corresponde a una trayectoria física con retorno: la integral orientada puede cambiar de signo. Para una función de posición monovaluada en un intervalo creciente sí ordenamos antes de aplicar la fórmula.

## 20. Estimar una constante física con SciPy

Volvemos al enfriamiento. Supondremos $T_a$ y $T_0$ conocidos por un protocolo independiente. El modelo depende de un parámetro positivo k:

$$r_i(k)=y_i-[T_a+(T_0-T_a)e^{-kt_i}],\quad L(k)=\frac1N\sum_i r_i(k)^2.$$

La derivada es $dr_i/dk=(T_0-T_a)t_i e^{-kt_i}$. Por tanto,

$$\frac{dL}{dk}=\frac2N\sum_i r_i(k)(T_0-T_a)t_i e^{-kt_i}.$$

La ecuación estacionaria es no lineal en k; no tiene, en general, la solución cerrada de Hooke. `curve_fit` minimiza suma de cuadrados no lineales (con restricciones si se especifican). Si las incertidumbres individuales $\sigma_i$ son conocidas y los errores son independientes, podemos ponderar por $1/\sigma_i^2$. Si la incertidumbre es correlacionada, necesitamos una matriz de covarianza u otro modelo de error.

### 20.1 Linealización logarítmica

Si $T_i>T_a$,

$$\ln\left(\frac{T_i-T_a}{T_0-T_a}\right)=-kt_i.$$

El argumento del logaritmo es adimensional. Para una observación exacta $T_0=80$, $T_a=20$ y $T(10)=50$ °C:

$$k=-\frac1{10}\ln(30/60)=\frac{\ln2}{10}\approx0.0693147\;\mathrm{s^{-1}}.$$

El logaritmo amplifica errores cerca de Ta: $d\ln(T-T_a)/dT=1/(T-T_a)$. Con ruido aditivo homocedástico en T, ajustar el logaritmo no equivale a minimizar el MSE de temperaturas. Cerca de equilibrio pueden aparecer T≤Ta por ruido; no los descartes solo para obtener un logaritmo. El ajuste directo en la escala original evita esa restricción matemática, aunque aún necesita un modelo físico adecuado.

### 20.2 Incertidumbre aproximada del ajuste

Para mínimos cuadrados con N datos y p parámetros, una estimación de escala residual bajo errores independientes y modelo correcto es $s_r^2=\sum r_i^2/(N-p)$. Si $J$ contiene derivadas del modelo respecto a parámetros, la aproximación local de la covarianza es

$$\operatorname{Cov}(\hat\theta)\approx s_r^2(J^TJ)^{-1}$$

si la matriz es invertible y los supuestos son adecuados. La raíz de la diagonal aproxima errores estándar locales. `curve_fit` devuelve una covarianza aproximada; no es una garantía de identificación, ni incorpora automáticamente sesgo instrumental, errores en Ta, T0 o tiempos. En un ensayo con correlación temporal, la estimación ingenua puede ser demasiado optimista. Profundizaremos en inferencia estadística más adelante.

## 21. Laboratorio integrador: enfriamiento con sensores imperfectos

El [notebook de laboratorio](laboratorio.ipynb) contiene cinco prácticas autocontenidas y salidas guardadas. La práctica principal simula ocho ensayos de 61 observaciones con diferentes temperaturas iniciales, ambiente y tipos de sensor. Introducimos una lectura fuera del rango instrumental, un duplicado de exportación y valores ambientales/objetivos faltantes. Los metadatos de calibración son independientes y conocidos en la simulación. Conservamos el dato crudo; retiramos duplicados según protocolo; marcamos lecturas fuera de rango; corregimos offset; separamos grupos y construimos un pipeline de referencia que imputa solo características. Comparamos con el modelo físico de k compartido, ajustado únicamente con ensayos de entrenamiento y condiciones de contorno conocidas. La prueba contiene ensayos enteros reservados; no se selecciona el mejor modelo usando reiteradamente sus resultados. El ruido y las anomalías son sintéticos, no mediciones de laboratorio.

| Etapa | Evidencia esperada |
|---|---|
| Inspección | Número de filas, tipos y ausencia por campo |
| Limpieza | Duplicados eliminados y lecturas inválidas marcadas |
| Integración | Una calibración por sensor, sin multiplicación de filas |
| División | Grupos de entrenamiento y prueba sin intersección |
| Preprocesamiento | Parámetros aprendidos solo en entrenamiento |
| Ajuste | k positiva, pérdida de entrenamiento y error de prueba |
| Validación física | Residuos frente a tiempo, signo de k, unidades |

Las otras prácticas desarrollan estadísticas descriptivas y escalamiento, interpolación y filtros, diferenciación de un oscilador y trabajo por integración. Lee cada celda Markdown antes de ejecutar, cambia un parámetro por vez, y explica las diferencias respecto al resultado analítico. Repetir celdas fuera de orden puede alterar el estado: reinicia el kernel y ejecuta todo cuando verifiques tu entrega.

## 22. Ejercicios resueltos adicionales y errores frecuentes

### Ejemplo 7 — reducir datos sin sesgar la media

Ensayo A: dos lecturas, 10 y 12; ensayo B: cuatro lecturas, 18, 20, 22, 24. Media A=11, B=21. Promedio de medias=16; media de todas las lecturas $(22+84)/6=17.6667$. Si la unidad experimental es el ensayo y se quiere el promedio entre ensayos, 16 puede ser la cantidad adecuada; si se quiere el promedio entre lecturas, 17.6667. La agregación debe responder a una pregunta, no a conveniencia computacional.

### Ejemplo 8 — propagar incertidumbre de una transformación

Para $z=(x-\mu)/\sigma$ con parámetros fijos conocidos, un error pequeño $\delta x$ produce $\delta z=\delta x/\sigma$. Si $x=30\pm0.2$ °C y $\mu=25$, $\sigma=5$ °C, $z=1\pm0.04$. Si $\mu,\sigma$ se estiman con ruido, esta cuenta no incluye sus incertidumbres. Para un modelo inverso, interpreta siempre la salida en las unidades físicas originales.

| Problema | Síntoma | Solución |
|---|---|---|
| `KeyError` | Columna no encontrada | Revisar `df.columns`, espacios y encabezados |
| Columna `object` inesperada | Texto junto con números | Revisar separador, decimal y códigos de error |
| Filas multiplicadas | Merge con claves no únicas | Validar cardinalidad y procedencia |
| `ValueError` de dimensiones | X e y desalineados | Comprobar índices, máscaras y shapes |
| `SettingWithCopyWarning` | Asignación sobre selección | Copia explícita y `.loc` |
| Predicciones irreales | Unidades o escalamiento incompatibles | Revisar diccionario e inversas |
| Error de prueba muy bajo | Posible fuga o réplicas compartidas | Separar por experimento y ajustar pipeline después |
| Derivada errática | Ruido amplificado por h | Analizar frecuencia, resolución y filtro |

## 23. Formulario y glosario

| Concepto | Fórmula o comando |
|---|---|
| Media | $\bar x=\sum x_i/N$; `mean()` |
| Desviación estándar muestral | $s^2=\sum(x_i-\bar x)^2/(N-1)$ para varianza; raíz para s |
| Ausentes | `isna`, `dropna`, `fillna`, `SimpleImputer` |
| Integración de tablas | `merge(...,validate='many_to_one')` |
| Min–max | $(x-x_{min})/(x_{max}-x_{min})$ |
| Estandarización | $(x-\mu)/\sigma$ |
| Interpolación | $(1-\alpha)y_0+\alpha y_1$ |
| Derivada central | $(x_{i+1}-x_{i-1})/(2h)$ |
| Trapecio | $\sum \Delta x_i(F_i+F_{i+1})/2$ |
| Ajuste no lineal | `curve_fit` |
| MSE | $N^{-1}\sum(y_i-\hat y_i)^2$ |

Glosario: *data cleaning* (limpieza), *missing value* (valor faltante), *outlier* (valor atípico), *imputation* (imputación), *feature scaling* (escalamiento), *one-hot encoding* (codificación indicadora), *data leakage* (fuga de datos), *group split* (separación por grupo), *residual* (residuo), *smoothing* (suavizado), *interpolation* (interpolación), *extrapolation* (extrapolación), *quadrature* (cuadratura), *bias* (sesgo), *uncertainty* (incertidumbre), *pipeline* (secuencia reproducible de transformaciones).

## 24. Actividades, proyecto y evaluación

- [Laboratorio guiado](laboratorio.ipynb): ejecutar y justificar resultados.
- [Ejercicios propuestos](ejercicios.ipynb): resolver sin mirar soluciones.
- [Soluciones razonadas](soluciones.ipynb): comparar después de intentar.
- [Evaluación universitaria](evaluacion.md): 20 puntos, meta 14/20.
- [Referencias y páginas de lectura](referencias.md).

**Proyecto de la unidad.** Usa un conjunto simulado o propio con unidades, procedencia y permiso de uso. Define la unidad observacional; preserva el archivo crudo; registra cada corrección; construye un pipeline sin fuga; entrega una figura de datos y otra de residuos; aplica un método numérico con comprobación analítica o convergencia; explica limitaciones físicas. No publiques datos personales o sensibles. El resultado de un algoritmo no sustituye la justificación experimental.

Para cerrar la clase, escribe tres diferencias entre medición, imputación y predicción; explica por qué el escalador se ajusta solo en entrenamiento; y compara truncamiento numérico con amplificación del ruido. Si no puedes explicarlo sin ejecutar código, revisa las deducciones. La siguiente clase inicia la Unidad 3, Álgebra lineal: sistemas de ecuaciones, espacios vectoriales, independencia, bases y dimensión. No se adelanta aún la deducción completa de PCA.
