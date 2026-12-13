# Evaluación · Clase 06

**Tiempo sugerido:** 100 minutos. **Total:** 20 puntos. Meta 14/20. Realiza la parte escrita sin consultar el notebook de soluciones. Puedes usar NumPy en la sección C únicamente. Justifica todas las respuestas; indica unidades si corresponde. Los datos son ficticios y se han diseñado con fines pedagógicos.

## A. Conceptos (6 puntos)

Cada pregunta vale 1 punto: 0.5 por seleccionar correctamente, 0.5 por justificar.

1. ¿Cuál de las siguientes funciones es necesariamente lineal en espacios reales?
   - A. $x\mapsto Ax+b$ para cualquier $b$.
   - B. $x\mapsto Ax$ con matriz fija.
   - C. $x\mapsto\|x\|$.
   - D. $x\mapsto x^2$ sobre la recta.
2. Si $P_B$ tiene las columnas de una base oblicua de $\mathbb R^n$, ¿cómo obtienes coordenadas de $x$ en B?
   - A. $P_Bx$.
   - B. $P_B^Tx$ siempre.
   - C. Resolviendo $P_B\xi=x$.
   - D. Sumando las columnas de $P_B$.
3. Si $x,y$ son no nulos y $|x^Ty|=\|x\|_2\|y\|_2$, entonces:
   - A. Son ortogonales.
   - B. Son linealmente independientes.
   - C. Tienen la misma norma.
   - D. Son linealmente dependientes.
4. Una matriz real $P$ es un proyector ortogonal euclidiano si:
   - A. $P^2=P$ y $P^T=P$.
   - B. $P^2=I$.
   - C. $P^T=P$ únicamente.
   - D. Es invertible y no es identidad.
5. ¿Qué relación cumple el residuo $r=b-A\hat\theta$ de mínimos cuadrados ordinarios?
   - A. $r=0$ siempre.
   - B. $A^Tr=0$.
   - C. $Ar=0$ siempre.
   - D. $\|r\|=1$.
6. Si $A$ tiene rango columna completo y está mal condicionada, ¿qué es preferible para mínimos cuadrados?
   - A. Calcular explícitamente $(A^TA)^{-1}$.
   - B. Redondear todas las columnas a enteros.
   - C. Usar QR o una rutina `lstsq` y analizar condición.
   - D. Suponer que un residuo pequeño implica parámetros exactos.

## B. Desarrollo matemático (8 puntos)

### B1. Cambio de base (3 puntos)

Sea $A=\begin{pmatrix}1&2\\0&1\end{pmatrix}$, $B=((1,1),(0,1))$ y $x=(2,3)$. Calcula $[x]_B$ (1), deduce y calcula $A_B=P_B^{-1}AP_B$ (1), verifica que la reconstrucción produce $Ax$ (1).

### B2. Demostración (3 puntos)

Dado $u\ne0$, deriva el coeficiente que minimiza $\|x-\alpha u\|^2$ (1), demuestra que el residuo es ortogonal a $u$ (1) y utiliza Pitágoras para demostrar que el minimizador es único (1).

### B3. Norma y métrica (2 puntos)

Para $G=\begin{pmatrix}2&0\\0&3\end{pmatrix}$, calcula la proyección ponderada de $v=(3,1)$ sobre $u=(1,1)$ (1); verifica la ortogonalidad en métrica G y explica por qué la proyección euclidiana puede diferir (1).

## C. Aplicación computacional (6 puntos)

Un sensor entrega las observaciones sintéticas $t=(0,1,2,3)$ s, $y=(1,2,5,7)$ m. El modelo de calibración es $y=b+at$.

- Construye la matriz de diseño, comprueba rango y dimensiones (1).
- Calcula $\hat\theta$ usando QR y `solve`, sin invertir matrices (2).
- Calcula residuos y MSE; comprueba $A^Tr\approx0$ (1).
- Grafica observaciones y ajuste con unidades (1).
- Explica por qué el MSE de ajuste no es una evaluación de generalización y propone una medición adicional para validación (1).

## Respuestas justificadas (consultar después de rendir)

**A.** 1 B, distributividad y ausencia de offset. 2 C, las columnas reconstruyen el vector; la transpuesta es inversa solo para bases ortonormales. 3 D, la igualdad de Cauchy–Schwarz implica dependencia. 4 A, idempotencia y simetría caracterizan un proyector ortogonal. 5 B, el residuo óptimo pertenece al complemento del espacio columna. 6 C, formar el Gram puede cuadrar el condicionamiento; QR evita ese producto y `lstsq` puede gestionar rango deficiente.

**B1.** $P_B=[[1,0],[1,1]]$ y $P_B^{-1}=[[1,0],[-1,1]]$. Resolver $P_B\xi=x$ da $(2,1)$. $AP_B=[[3,2],[1,1]]$, luego $A_B=[[3,2],[-2,-1]]$. $A_B(2,1)=(8,-5)$; $P_B(8,-5)=(8,3)=Ax$. Se conserva el operador aunque cambia su representación.

**B2.** La función es $\|x\|^2-2\alpha u^Tx+\alpha^2u^Tu$; su mínimo único por curvatura positiva está en $\alpha_*=u^Tx/(u^Tu)$. Entonces $u^T(x-\alpha_*u)=0$. Para cualquier $\beta$, $\|x-\beta u\|^2=\|x-\alpha_*u\|^2+(\alpha_* -\beta)^2\|u\|^2$; la igualdad exige $\beta=\alpha_*$. Se concede el punto de minimización si se demuestra mediante completar cuadrados en vez de derivar.

**B3.** $u^TGv=2(3)+3(1)=9$, $u^TGu=5$. $p=(9/5,9/5)$. $r=(6/5,-4/5)$; $u^TGr=12/5-12/5=0$. La proyección ordinaria vale $(2,2)$ y minimiza otra norma.

**C.** $A$ tiene columnas de unos y de tiempos; como los tiempos no son constantes, el rango es 2. Las sumas dan $A^TA=[[4,6],[6,14]]$, $A^Ty=(15,33)$; el coeficiente de pendiente es $(4\cdot33-6\cdot15)/(4\cdot14-36)=42/20=2.1$, y el offset $(15-6\cdot2.1)/4=0.6$. Predicciones $(0.6,2.7,4.8,6.9)$, residuos $(0.4,-0.7,0.2,0.1)$; MSE $0.70/4=0.175$ m². Se deben verificar ambas condiciones de ortogonalidad (suma de residuos y suma de residuos por tiempo), que son cero. El conjunto se usó para ajustar, no para medir error fuera de muestra. Una medición nueva, por ejemplo en 1.5 s, sin reajustar parámetros, ayuda a validar el modelo dentro del intervalo; una sola medición no basta para cuantificar robustamente la generalización.

```python
import numpy as np
import matplotlib.pyplot as plt
t=np.arange(4.); y=np.array([1.,2.,5.,7.])
A=np.column_stack([np.ones(4),t])
assert A.shape==(4,2) and np.linalg.matrix_rank(A)==2
Q,R=np.linalg.qr(A,mode='reduced')
theta=np.linalg.solve(R,Q.T@y)
r=y-A@theta
assert np.allclose(theta,[.6,2.1])
assert np.allclose(A.T@r,0)
print(theta,np.mean(r*r))
plt.scatter(t,y,label='Datos'); plt.plot(t,A@theta,label='Ajuste QR')
plt.xlabel('Tiempo (s)'); plt.ylabel('Posición (m)'); plt.legend(); plt.show()
```

**Registro:** nota ___ / 20. Anota tus errores conceptuales, qué identidad has demostrado sin ayuda y qué ejercicio repetirás. No publiques información personal en el repositorio público.
