# Evaluación universitaria · Clase 08

**Descomposiciones matriciales y SVD · 20 puntos · 100 minutos.** Resuelve a mano primero. Puedes comprobar cálculos con Python al final. La nota sugerida para aprobación es 14/20; registra tu resultado real en privado. No consultes la clave hasta terminar.

## Parte A · Conceptos y demostraciones (6 puntos)

**1. Opción múltiple (2 puntos, 0.5 por respuesta justificada).**

1a. La SVD real existe: A) solo para matrices invertibles; B) solo para simétricas; C) para toda matriz real; D) solo si tiene autovalores reales.

1b. Si $A$ es SPD, Cholesky produce: A) una triangular inferior de diagonal positiva; B) una matriz ortogonal; C) una diagonal con autovalores negativos; D) una inversa sin operaciones.

1c. En una SVD económica de una matriz de $3\times 10$, el vector de singulares tiene longitud: A) 10; B) 30; C) 1; D) 3.

1d. Con ruido de covarianza $s_e^2 I$, el error de una coordenada singular retenida por pseudoinversa tiene varianza: A) $s_e^2\sigma_i^2$; B) $s_e^2/\sigma_i^2$; C) $\sigma_i$; D) cero siempre.

**2. Demostración (2 puntos).** Prueba que $A^TA$ es PSD y que los vectores $u_i=Av_i/\sigma_i$ asociados a singulares positivos son ortonormales si los $v_i$ se eligen ortonormales. Explica por qué no divides por un singular nulo.

**3. Demostración (2 puntos).** Prueba la optimalidad espectral de $A_k$ usando la intersección del núcleo de cualquier matriz $B$ de rango a lo sumo $k$ con $\operatorname{span}(v_1,\ldots,v_{k+1})$. Especifica la hipótesis sobre $k$.

## Parte B · Cálculos (6 puntos)

**4. Cholesky (3 puntos).** Factoriza $A=\begin{pmatrix}4&2\\2&10\end{pmatrix}$, resuelve $Ax=(6,12)^T$ por sustituciones y demuestra que la matriz es SPD.

**5. SVD y pseudoinversa (3 puntos).** Para $A=\begin{pmatrix}1&0&0\\0&2&0\end{pmatrix}$, calcula la SVD completa, la pseudoinversa y la solución de mínima norma para $b=(3,4)^T$. Identifica el núcleo.

## Parte C · Aplicaciones (8 puntos)

**6. Compresión y PCA (4 puntos).** Una matriz de datos centrada de $5\times3$ tiene singulares 6, 2, 1. Determina los tres autovalores de la covarianza muestral, proporción de varianza explicada por dos componentes, error de Frobenius óptimo de rango dos y MSE por elemento. Explica cómo evitar fuga al transformar un conjunto de prueba. (1 punto autovalores, 1 proporción, 1 errores, 1 procedimiento).

**7. Problema inverso (4 puntos).** Considera $A=\operatorname{diag}(1,0.01)$, $b=(1.01,0.03)^T$, y un estado verdadero simulado $(1,1)^T$. Calcula pseudoinversa, TSVD de rango uno y Tikhonov con $\alpha=0.001$; calcula sus errores euclidianos de parámetros. Explica por qué el residuo de datos no permite conocer ese error en un experimento real y cómo podrías escoger una regularización sin conocer la verdad. (1 punto pseudoinversa, 1 TSVD, 1 Tikhonov, 1 interpretación).

---

## Clave y rúbrica (consulta después de finalizar)

1. C, A, D, B. Justificación: teorema de existencia, diagonal positiva de Cholesky, $p=\min(m,n)$, y división de la coordenada de ruido por $\sigma_i$. No otorgues puntaje completo por una opción sin justificación.

2. $x^TA^TAx=\|Ax\|^2\ge0$ (1 punto); $u_i^Tu_j=v_i^TA^TAv_j/(\sigma_i\sigma_j)=\delta_{ij}$ (1 punto, incluyendo por qué los singulares nulos implican $Av_i=0$).

3. Para $0\le k<r$, $\dim S=k+1$ y $\dim\ker B\ge n-k$, de modo que existe vector unitario $x$ en la intersección (1 punto). $\|A-B\|_2\ge\|(A-B)x\|=\|Ax\|\ge\sigma_{k+1}$, y $A_k$ alcanza esa cota (1 punto).

4. $L=\begin{pmatrix}2&0\\1&3\end{pmatrix}$. $Ly=b$ da $y=(3,3)^T$, $L^Tx=y$ da $x=(1,1)^T$. $L$ es invertible, luego $x^TLL^Tx=\|L^Tx\|^2>0$ para cualquier no nulo. Un punto por cada parte: factor, resolución, positividad.

5. Orden singular 2,1; $U=[e_2,e_1]$ en $\mathbb R^2$, $V=[e_2,e_1,e_3]$ en $\mathbb R^3$, $\Sigma=\begin{pmatrix}2&0&0\\0&1&0\end{pmatrix}$. $A^+=\begin{pmatrix}1&0\\0&1/2\\0&0\end{pmatrix}$; mínima norma $(3,2,0)^T$, núcleo generado por $e_3$. Acepta elecciones de signos consistentes. 1 punto SVD, 1 pseudoinversa, 1 núcleo y solución.

6. Covarianza: $(9,1,0.25)$ porque el denominador es 4; fracción $40/41\approx97.56\%$. Error Frobenius 1, MSE $1/15$. Media y direcciones calculadas solo en entrenamiento; prueba transformada con los mismos parámetros. No se selecciona el rango con prueba final.

7. Pseudoinversa $(1.01,3)$, error $\sqrt{4.0001}\approx2.000025$. TSVD $(1.01,0)$, error $\sqrt{1.0001}\approx1.00005$. Tikhonov $(1.01/1.001,0.0003/0.0011)\approx(1.008991,0.272727)$, error aproximadamente 0.72733. La verdad es desconocida en un experimento; elegir discrepancia con ruido esperado, validación independiente o criterio físico, sin consultar la verdad. No garantizar que el parámetro elegido minimice el error real.

**Autoevaluación:** si obtienes menos de 14/20, repite los ejercicios 2, 4, 6, 7 y 9 del [cuaderno](ejercicios.ipynb) y las demostraciones de la [teoría](teoria.md). Registra la nota obtenida, no la esperada.
