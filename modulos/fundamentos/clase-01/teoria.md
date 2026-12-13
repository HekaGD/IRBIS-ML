# Clase 01. Introducción a la IA y al aprendizaje automático

**Módulo I · Unidad 1 · 3 horas sugeridas.**

Objetivos: distinguir IA, ML y DL; formular un problema supervisado; interpretar modelos, parámetros, pérdidas y generalización; implementar un ajuste físico.

## 1. Motivación física

Para una caída libre desde el reposo, con sentido positivo hacia abajo, gravedad constante y sin resistencia del aire,

$$y(t)=y_0+v_0t+\frac12gt^2=\frac12gt^2.$$

Si conocemos $g$, podemos predecir el desplazamiento (problema directo). Si contamos con mediciones, podemos estimar $g$ (problema inverso). Si ignoramos la forma de la relación, identificar una ley requiere supuestos adicionales y validación independiente. Un modelo predictivo no constituye por sí solo una explicación causal.

| Tiempo (s) | Desplazamiento (m) |
|---:|---:|
| 0 | 0 |
| 0.2 | 0.20 |
| 0.4 | 0.78 |
| 0.6 | 1.77 |
| 0.8 | 3.14 |

Datos simulados para fines didácticos.

## 2. IA, ML y DL

La inteligencia artificial (IA) estudia sistemas capaces de realizar tareas de percepción, razonamiento, planificación y decisión. Algunos sistemas usan reglas explícitas. Machine Learning (ML) ajusta modelos a partir de datos o experiencia. Deep Learning (DL) emplea redes neuronales de múltiples capas. Es habitual representar la relación como $DL\subseteq ML\subseteq IA$. Data Science utiliza técnicas estadísticas y computacionales para extraer conocimiento de datos; Data Mining busca patrones; Scientific ML integra aprendizaje y conocimiento físico.

Una red profunda compone funciones:

$$f_\theta(x)=f_L\circ f_{L-1}\circ\cdots\circ f_1(x).$$

La composición es una anticipación del módulo III, no un requisito para resolver esta clase.

## 3. ¿Qué significa aprender?

La definición de Mitchell, presentada por Bhatia (§1.4), relaciona tarea $T$, experiencia $E$ y desempeño $P$: hay aprendizaje si el desempeño en la tarea mejora con la experiencia. En un experimento de enfriamiento, $T$ es predecir temperatura; $E$ son las mediciones de tiempo y temperatura; $P$ puede ser el error absoluto medio sobre datos nuevos.

Programación tradicional: datos + reglas → resultados. Aprendizaje supervisado: entradas y salidas observadas + procedimiento de ajuste → modelo; luego entrada nueva + modelo → predicción.

Ejemplo: si $F=ma$ y $m=5$ kg, una aceleración de 3 m/s² produce 15 N. Si tenemos pares $(a,F)$ iguales a $(1,5),(2,10),\ldots,(5,25)$, podemos ajustar $F_\theta(a)=\theta a$ y obtener $\theta=5$ kg. La forma lineal se eligió previamente; el algoritmo no descubrió la segunda ley de Newton.

## 4. Formulación matemática

Datos cuantitativos: continuos (temperatura), discretos (número de partículas). Datos cualitativos: categorías (fase, material), incluidas binarias. Una característica (feature) es una variable de entrada. Para $N$ observaciones con $d$ características:

$$\mathbf X=\begin{pmatrix}x_{11}&\cdots&x_{1d}\\\vdots&\ddots&\vdots\\x_{N1}&\cdots&x_{Nd}\end{pmatrix}\in\mathbb R^{N\times d}.$$

Ejemplo: un gas ideal de un mol. Entradas $T,V$, objetivo $p$:

| T (K) | V (m³) | p (Pa, aprox.) |
|---:|---:|---:|
|300|0.025|99768|
|320|0.025|106419|
|340|0.030|94225|
|360|0.030|99768|
|380|0.035|90266|

El conjunto supervisado es $\mathcal D=\{(\mathbf x_i,y_i)\}_{i=1}^N$. Modelo: $\hat y=f_\theta(\mathbf x)$; parámetros $\theta$, valores observados $y_i$, predicciones $\hat y_i$. Una familia lineal es $\hat y=wx+b$; distintas parejas $(w,b)$ generan distintas rectas. El laboratorio permite comparar esas rectas.

### Pérdida y optimización

Residuo $e_i=y_i-\hat y_i$. Pérdida cuadrática por observación $\ell=(y-\hat y)^2$; error cuadrático medio:

$$\mathcal L(\theta)=\frac1N\sum_{i=1}^N[y_i-f_\theta(\mathbf x_i)]^2.$$

Entrenar suele significar resolver $\theta^*=\operatorname{argmin}_\theta\mathcal L(\theta)$. El mínimo es el valor de la pérdida; argmin devuelve el parámetro que lo alcanza. La condición $\nabla\mathcal L=0$ es necesaria para un mínimo interior diferenciable, no suficiente en general. Se parece al uso del cálculo variacional en física ($\delta S=0$), aunque las cantidades y los problemas no son idénticos.

## 5. Paradigmas de aprendizaje

| Paradigma | Información disponible | Objetivo | Física |
|---|---|---|---|
| Supervisado | Entradas y objetivos | Predecir | Energía, conductividad, fases |
| No supervisado | Observaciones sin objetivos | Estructura y distribuciones | Agrupar configuraciones de Ising |
| Por refuerzo | Interacciones y recompensas | Decidir | Control de un péndulo |

Regresión: $f_\theta:\mathbb R^d\to\mathbb R^m$ con salida continua. Clasificación: salida discreta entre $K$ categorías o probabilidades de clase; una probabilidad predicha no implica calibración. Ejemplo: identificar conductores, semiconductores y aislantes a partir de conductividad, banda prohibida y temperatura.

Clustering agrupa observaciones similares; los grupos no son automáticamente fases físicas. Reducción dimensional: $\mathbb R^d\to\mathbb R^k$, $k<d$; un espectro de 1000 valores podría aproximarse por 3 componentes. Modelos generativos: aproximan $p_\theta(\mathbf x)$ y producen muestras $\mathbf x'\sim p_\theta$. También existen aprendizaje semisupervisado y autosupervisado.

En refuerzo, estado $s_t$, acción $a_t$, recompensa $r_{t+1}$ y política $\pi$; para horizonte infinito descontado:

$$J(\pi)=\mathbb E_\pi\left[\sum_{t=0}^\infty\gamma^t r_{t+1}\right],\qquad 0\le\gamma<1.$$

Para el péndulo invertido el estado puede ser $(x,\dot x,\theta,\dot\theta)$, la acción una fuerza y la recompensa una medida de estabilidad. Estos temas se desarrollarán en el módulo IV.

## 6. Entrenamiento, inferencia y generalización

Entrenamiento: ajustar parámetros con datos de entrenamiento. Inferencia predictiva: evaluar el modelo fijo en nuevas entradas. Validación: elegir arquitectura e hiperparámetros. Prueba: estimar desempeño final en datos no utilizados para ajustar ni seleccionar. Una división ilustrativa es 70/15/15, no una regla universal. Datos correlacionados por tiempo, instrumento o espécimen pueden exigir divisiones por grupos o cronológicas.

Subajuste: modelo incapaz de capturar la estructura relevante. Sobreajuste: adapta fluctuaciones de entrenamiento y falla fuera de ellos. Evaluar con datos independientes es indispensable. Un único dato de prueba, como en el ejemplo siguiente, no basta para demostrar generalización.

## 7. Ejercicio resuelto: gravedad

Se reservan los datos de $t=0.8$ s para prueba. Modelo $\hat y=wt^2$ con $g=2w$.

$$\mathcal L(w)=\frac14\sum_{i=1}^{4}(y_i-wt_i^2)^2.$$

Derivando:

$$\frac{d\mathcal L}{dw}=-\frac2N\sum_i t_i^2(y_i-wt_i^2)=0.$$

$$w^*=\frac{\sum_i t_i^2y_i}{\sum_i t_i^4},\qquad \frac{d^2\mathcal L}{dw^2}=\frac2N\sum_i t_i^4>0.$$

| t | y | t² | t²y | t⁴ |
|---:|---:|---:|---:|---:|
|0|0|0|0|0|
|0.2|0.20|0.04|0.0080|0.0016|
|0.4|0.78|0.16|0.1248|0.0256|
|0.6|1.77|0.36|0.6372|0.1296|
| | | |0.7700|0.1568|

$$w^*=4.910714\ \mathrm{m/s^2},\qquad \boxed{\hat g=9.821429\ \mathrm{m/s^2}}.$$

MSE de entrenamiento: $0.00001250\ \mathrm{m^2}$. Error relativo frente a 9.81 m/s²: 0.1165 %. Para 0.8 s, $\hat y=3.142857$ m; error absoluto frente al dato 3.14 m: 0.002857 m. El valor de referencia no es una medición local exacta de la gravedad.

## 8. Ejercicio resuelto: ley de Hooke

En equilibrio, magnitud $F=kx$. Datos simulados $(0.1,2.1),(0.2,3.9),(0.3,6.2),(0.4,7.8)$ en SI. Minimizar MSE conduce a

$$k^*=\frac{\sum x_iF_i}{\sum x_i^2}=\frac{5.97}{0.30}=19.9\ \mathrm{N/m}.$$

Para 0.25 m, $\hat F=4.975$ N. Verifica ambos ajustes en el laboratorio, implementados con NumPy y scikit-learn. Aunque la caída libre es cuadrática en el tiempo, es lineal respecto a $t^2$ y al parámetro.

## 9. Aplicaciones y formulario

Física estadística: Ising y transiciones de fase; estado sólido: dispersión y materiales; cuántica: $\hat H\psi=E\psi$; física matemática: ecuación del calor $\partial_tT=\alpha\nabla^2T$; experimental: señales, ruido, calibración; partículas: clasificación de eventos. En cada caso deben examinarse incertidumbre, unidades y validez fuera de entrenamiento.

Resumen: dataset $\mathcal D$; matriz $X$; predictor $f_\theta$; residuo $e$; MSE $N^{-1}\sum e_i^2$; argmin; ajuste sin intercepto $w^*=\sum x_i y_i/\sum x_i^2$; error relativo $100|\hat y-y|/|y|$ si $y\ne0$.

Glosario: feature = característica; target = objetivo; label = etiqueta; loss = pérdida; training = entrenamiento; inference = inferencia; weight = peso; bias = sesgo/intercepto según contexto; generalization = generalización; overfitting = sobreajuste; underfitting = subajuste; ground truth = referencia.

## 10. Actividades

[Laboratorio](laboratorio.ipynb) · [Ejercicios](ejercicios.ipynb) · [Evaluación](evaluacion.md) · [Soluciones](soluciones.ipynb) · [Referencias](referencias.md). Lee los capítulos seleccionados, ejecuta el laboratorio y redacta un resumen propio de una página.
