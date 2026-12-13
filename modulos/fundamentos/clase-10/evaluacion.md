# Clase 10 · Evaluación universitaria

**Puntaje: 20. Duración sugerida: 90 minutos.** Resuelve sin consultar la clave; justifica las respuestas, incluye dimensiones y unidades cuando corresponda. La aprobación de referencia es 14/20. El registro de avance se actualiza con tus resultados, no con los resultados de los notebooks.

## Parte A. Conceptos (5 puntos, 1 por pregunta)

1. ¿Cuál es la diferencia esencial entre diferenciación automática y diferencias finitas?
   - A. AD siempre calcula expresiones simbólicas.
   - B. AD aplica la regla de la cadena sobre operaciones ejecutadas; no usa un paso finito para aproximar la derivada.
   - C. AD elimina todo error de redondeo.
   - D. Ambas son necesariamente idénticas.
2. Para $F:\mathbb R^{10000}\to\mathbb R$, ¿qué método es normalmente más conveniente para obtener todas las derivadas de la pérdida, suponiendo primitivas con adjuntos eficientes?
   - A. Una única pasada directa con una semilla arbitraria.
   - B. Construir explícitamente cada matriz Jacobiana intermedia.
   - C. Modo inverso con semilla 1.
   - D. Evaluar la función una sola vez sin derivar.
3. Si $Z=A+b$ replica un vector b sobre N filas, ¿qué operación realiza el adjunto respecto de b?
   - A. Suma los adjuntos sobre las filas.
   - B. Selecciona la primera fila.
   - C. Promedia siempre las filas.
   - D. Multiplica por N una única entrada.
4. Para $u=x^2$, $L=u x$, si se usa `detach()` en u, ¿qué ocurre?
   - A. El valor de L cambia a cero.
   - B. El valor de L no cambia, pero se elimina la contribución a la derivada a través de u.
   - C. El gradiente sigue siendo necesariamente $3x^2$.
   - D. El valor de u se divide por x.
5. ¿Cuál es una afirmación correcta sobre la ReLU en cero?
   - A. Su derivada clásica es uno.
   - B. Su derivada clásica es cero.
   - C. No existe la derivada clásica; una biblioteca puede usar una convención.
   - D. Su derivada clásica es infinito.

## Parte B. Desarrollo matemático (9 puntos)

**6. Diferencial de una matriz (3 puntos).** Sea $R=\begin{pmatrix}1&0\\2&1\end{pmatrix}$ y $L(R)=\frac12\|R^TR-I\|_F^2$. Deduce $\nabla_R L$ utilizando la traza, evalúa el gradiente y comprueba el diferencial en la dirección $E=I$.

**7. Grafo y cadena (3 puntos).** Para $u=xy$, $v=x^2$, $L=(u+v)^2$, en $(x,y)=(1,2)$, dibuja el grafo, anota los valores intermedios y calcula ambos adjuntos acumulando las contribuciones. Verifica por derivación directa.

**8. Retropropagación por lotes (3 puntos).** Dada $Z=XW^T+b$, $Y_{pred}=\tanh Z$ y $L=\|Y_{pred}-Y\|_F^2/(2N)$, deduce $D=\nabla_Z L$, $\nabla_W L$ y $\nabla_b L$. Explica las dimensiones para $N=4,d=2,m=3$.

## Parte C. Aplicación física y verificación (6 puntos)

**9. Sensibilidad de un oscilador estático (4 puntos).** Dos grados de libertad con $K=\begin{pmatrix}k+2&-2\\-2&6\end{pmatrix}$ N/m y $f=(1,0)^T$ N. En $k=4$ N/m se mide $u_2$. Calcula u, deriva $du/dk$ a partir de la ecuación de equilibrio y calcula la sensibilidad de $u_2$ con el método adjunto. Comprueba el resultado con una diferencia central de paso $10^{-4}$ N/m. Interpreta el signo.

**10. Diagnóstico de código (2 puntos).** Una red tiene una salida vectorial `y` de forma `(3,)`. Un estudiante llama `y.backward()` sin semilla y posteriormente calcula otra pérdida con `y.detach()`. Explica ambos problemas y escribe una corrección para calcular $J^T(1,2,3)^T$ respecto de una entrada hoja x. Si PyTorch no está instalado, explica el procedimiento mediante la regla de la cadena.

---

## Clave de corrección (consulta al finalizar)

1. B. La AD utiliza derivadas locales; conserva errores de aritmética (1).
2. C. Una salida escalar requiere una semilla inversa; evita una pasada por entrada (1).
3. A. El adjunto del operador de réplica es la suma (1).
4. B. La rama desprendida se trata como constante (1).
5. C. Las derivadas laterales son 0 y 1 (1).

6. Sea $S=R^TR-I$, simétrica. $dL=\operatorname{tr}(S^T(dR^TR+R^TdR))$ (1). Al agrupar $dR$, $G=2RS$ (1). $S=\begin{pmatrix}4&2\\2&0\end{pmatrix}$, $G=\begin{pmatrix}8&4\\20&8\end{pmatrix}$; en dirección I la derivada es 16 (1).

7. $u=2,v=1,w=3,L=9$ y grafo correcto (1). $\bar w=6$, $\bar u=\bar v=6$ (1). $\bar x=6y+12x=24$, $\bar y=6x=6$, iguales a las derivadas de $(xy+x^2)^2$ (1).

8. $D=((Y_{pred}-Y)/N)\odot(1-Y_{pred}^2)$ (1), $G_W=D^TX$ y $G_b=D^T\mathbf1$ (1), formas $D:(4,3)$, $G_W:(3,2)$, $G_b:(3,)$ (1).

9. $u=(0.1875,0.0625)^T$ m (1). $du/dk=-K^{-1}B u$, $B=\operatorname{diag}(1,0)$; $du/dk=(-0.03515625,-0.01171875)^T$ m/(N/m) (1). $p=K^{-T}e_2=(0.0625,0.1875)^T$; $-p^TBu=-0.01171875$ m/(N/m) (1). La diferencia central aplicada a `solve(K, f)[1]` coincide aproximadamente; el signo indica que aumentar k reduce el desplazamiento observado en este modelo (1).

10. La salida vectorial requiere semilla o contracción escalar; `detach` impide diferenciar a través de la salida original (1). Ejemplo `g, = torch.autograd.grad(y, x, grad_outputs=torch.tensor([1.,2.,3.], dtype=y.dtype, device=y.device))` con y todavía conectado y x hoja (1). Equivalente matemático: multiplicar el Jacobiano traspuesto por v. No es el Jacobiano completo.
