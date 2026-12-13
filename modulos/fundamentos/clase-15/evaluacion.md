# Clase 15 — Evaluación universitaria

**Puntaje:** 20 puntos · **Tiempo:** 90 minutos · **Modalidad:** individual, calculadora y papel; Python solo para comprobación posterior. Usa unidades, justifica las hipótesis y distingue resultados poblacionales de estimaciones muestrales. Meta sugerida de aprobación: 14/20. No se registra ninguna calificación automáticamente.

## Enunciados

**1. Ley conjunta discreta (4 puntos).** La matriz de masa de dos alarmas binarias (filas X, columnas Y) es

$$P=\begin{pmatrix}0.50&0.10\\0.15&0.25\end{pmatrix}.$$

(a) Calcula ambas marginales (1 p). (b) Calcula $P(X=1|Y=1)$ (1 p). (c) Calcula la covarianza (1 p). (d) Justifica si son independientes (1 p).

**2. Condicionamiento continuo (4 puntos).** Sean X e Y de densidad constante c sobre $0<x<y<2$ y cero fuera. (a) Normaliza c (1 p). (b) Encuentra $f_Y(y)$ y $f_{X|Y}(x|y)$ (1 p). (c) Halla $E[X|Y=y]$ (1 p). (d) Calcula la media de X usando la esperanza total (1 p).

**3. Variación entre sesiones (4 puntos).** Una tasa latente L vale 2 o 6 con igual probabilidad. Dos detectores producen conteos N y M condicionalmente independientes Poisson(L). (a) Deduce E[N] (1 p). (b) Deduce Var(N) mediante varianza total (1 p). (c) Deduce Cov(N,M) (1 p). (d) Explica por qué independencia condicional no implica independencia marginal (1 p).

**4. Incertidumbre gaussiana (4 puntos).** Sea una gaussiana bivariada de media cero con $C=\left(\begin{smallmatrix}4&1\\1&1\end{smallmatrix}\right)$. (a) Calcula la correlación (1 p). (b) Encuentra media y varianza de X dado Y=2 (1 p). (c) Calcula la probabilidad de la elipse $D_M^2\le 2$ (1 p). (d) Explica por qué el condicionamiento reduce varianza (1 p).

**5. Fusión física (4 puntos).** Dos sensores insesgados tienen $C=\left(\begin{smallmatrix}4&1\\1&3\end{smallmatrix}\right)$ en unidades cuadradas. (a) Deduce la restricción de insesgadez (1 p). (b) Halla los pesos óptimos mediante Lagrange (1 p). (c) Calcula su varianza y la del promedio (1 p). (d) Explica cómo validar la covarianza sin fuga de información (1 p).

## Clave de corrección (consultar después)

1. (a) PX=(0.6,0.4), PY=(0.65,0.35). (b) 0.25/0.35=5/7. (c) 0.25−0.4·0.35=0.11. (d) 0.25≠0.14, por tanto no independientes.
2. (a) Área 2, c=1/2. (b) $f_Y=y/2$ en (0,2); condicional 1/y en (0,y). (c) y/2. (d) $E[X]=\int_0^2(y/2)(y/2)dy=2/3$.
3. (a) 4. (b) Var(L)=4, Var(N)=4+4=8. (c) Cov=Var(L)=4. (d) las medias condicionales cambian juntas con L; conocer N aporta información sobre la tasa común y M.
4. (a) 1/2. (b) media 2, varianza 4−1=3. (c) $1-e^{-1}\approx0.63212$. (d) la resta del complemento de Schur es PSD; se utiliza información de Y.
5. (a) suma de pesos 1. (b) Cw proporcional a uno, de donde w=(2/5,3/5). (c) varianza óptima $11/5=2.2$, promedio $9/4=2.25$. (d) estimar pesos con sesiones de calibración/entrenamiento y evaluar con sesiones independientes; controlar sesgos y dependencia temporal.

**Rúbrica:** cada subapartado vale 1 punto. Otorga 0.5 si la estrategia y fórmula son correctas pero hay un error aritmético aislado; 0 si no hay justificación pertinente. No penalices dos veces el mismo error arrastrado si el procedimiento posterior es correcto. La explicación física y de hipótesis se evalúa en los incisos conceptuales. Registra la calificación de manera privada en tu progreso.
