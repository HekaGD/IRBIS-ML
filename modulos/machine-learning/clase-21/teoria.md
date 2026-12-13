# Clase 21 — Regresión lineal simple y múltiple

**Módulo II · Unidad 6 · Regresión.** Tiempo orientativo: 12–14 horas. Prerrequisitos: álgebra lineal (05–08), cálculo y optimización (09–12), covarianza (15), estimación e inferencia (17–19). Esta clase inicia el estudio sistemático de algoritmos supervisados. Las gráficas se generan en el [laboratorio](laboratorio.ipynb); todos los datos son sintéticos y no constituyen mediciones reales.

## 0. Ruta de estudio

Al terminar podrás construir una matriz de diseño a partir de una hipótesis física, deducir los mínimos cuadrados por tres caminos diferentes, ajustar modelos con NumPy y Scikit-learn, interpretar coeficientes en sus unidades, calcular incertidumbre, detectar residuos estructurados y diseñar una evaluación sin contaminación entre entrenamiento y prueba. No basta con obtener un número mediante `fit`: debes poder justificar qué problema resolvió el algoritmo, qué información necesitó y en qué condiciones fallaría. Dedica tres horas a los fundamentos algebraicos, tres a la inferencia, cuatro a los laboratorios y dos a ejercicios y evaluación. Repite las deducciones sin consultar la solución. Las referencias principales son Deisenroth, capítulo 9, y Bishop, §3.1; las aplicaciones y actividades son desarrollos originales.

## 1. El aprendizaje supervisado como problema físico

En mecánica se plantea una ley a partir de principios físicos; en aprendizaje supervisado se dispone además de ejemplos de entradas y salidas, y se busca una función capaz de predecir una salida todavía desconocida. Una regresión predice cantidades numéricas: fuerza, temperatura, energía, concentración o una tasa. La etiqueta no tiene que ser una clase discreta. Sea un conjunto de datos $D=\{(\mathbf x_i,y_i)\}_{i=1}^n$. La entrada contiene variables observadas y la respuesta contiene aquello que se desea predecir. El modelo $f_{\theta}$ pertenece a una familia de funciones con parámetros ajustables. El aprendizaje minimiza una medida de discrepancia entre observaciones y predicciones.

Distingue parámetros de entradas: la elongación de un resorte puede cambiar entre observaciones mientras que la constante elástica caracteriza el resorte. Distingue además el modelo de un procedimiento para estimarlo. Dos algoritmos distintos pueden encontrar el mismo mínimo de una misma función objetivo. Por último, distinguir interpolación de predicción fuera del dominio de entrenamiento es crucial: una recta puede describir muy bien una respuesta en un intervalo estrecho y dejar de ser válida cuando aparece deformación plástica. El modelo no conoce estas fronteras salvo que se incorporen o se verifiquen físicamente.

**Ejemplo 1.** Se miden fuerzas de un resorte para distintas elongaciones. Si $x$ está en metros y $F$ en newtons, una recta $F=b+kx$ tiene pendiente $k$ en N/m e intercepto $b$ en N. Un intercepto distinto de cero puede indicar precarga, cero instrumental desplazado o una elección distinta del origen. No demuestra automáticamente que la ley de Hooke sea falsa. El ajuste se realiza a partir de datos; la explicación de $b$ requiere conocimiento del montaje.

## 2. Regresión simple y riesgo cuadrático

Un modelo de regresión simple con intercepto es

$$y_i=b+wx_i+\varepsilon_i,$$

donde $w$ es la pendiente y $\varepsilon_i$ representa discrepancias con el modelo. El residuo observado $e_i=y_i-\hat y_i$ no es idéntico al error latente $\varepsilon_i$: depende de los parámetros estimados y satisface restricciones algebraicas. La suma de cuadrados residual es $RSS=\sum_i e_i^2$. Usaremos $J(b,w)=RSS/(2n)$ para la optimización; el MSE convencional es $RSS/n$, sin factor 1/2. Minimizar cualquiera de ellos produce los mismos coeficientes. La división por $n$ permite comparar gradientes entre conjuntos de distinto tamaño, mientras que el factor 1/2 cancela el dos de la derivada.

¿Por qué cuadrados? Si el objetivo es estimar la media condicional, sea $m(x)=E[Y\mid X=x]$. Al expandir $Y-f(x)=(Y-m(x))+(m(x)-f(x))$ y tomar la esperanza condicional, desaparece el término cruzado. Resulta

$$E[(Y-f(x))^2\mid X=x]=\operatorname{Var}(Y\mid X=x)+(m(x)-f(x))^2.$$

El primer término no depende de $f$. El predictor óptimo bajo pérdida cuadrática es $m(x)$; el modelo lineal lo aproxima si la verdadera media no pertenece a la familia. Bajo pérdida absoluta, en cambio, la mediana condicional es óptima. La elección de pérdida define el objetivo, no solo la forma de una curva. Esta distinción vincula la Clase 15 con el aprendizaje supervisado.

## 3. Deducción de la recta de mínimos cuadrados

Derivamos respecto a ambos parámetros:

$$\frac{\partial J}{\partial b}=-\frac1n\sum_i(y_i-b-wx_i),\quad
\frac{\partial J}{\partial w}=-\frac1n\sum_i x_i(y_i-b-wx_i).$$

Al igualar la primera derivada a cero se obtiene $\hat b=\bar y-\hat w\bar x$. Sustituir en la segunda produce $\sum_i(x_i-\bar x)(y_i-\bar y)=\hat w\sum_i(x_i-\bar x)^2$. Definiendo $S_{xx}$ y $S_{xy}$ como esas sumas,

$$\boxed{\hat w=S_{xy}/S_{xx},\qquad \hat b=\bar y-\hat w\bar x.}$$

Si $S_{xx}=0$, todas las entradas son iguales y no se puede identificar la pendiente y el intercepto por separado. El ajuste con intercepto atraviesa el centroide $(\bar x,\bar y)$. El signo de $S_{xy}$ determina el signo de la pendiente. Cuando las dos desviaciones son positivas, $\hat w=r_{xy}s_y/s_x$ usando desviaciones estándar con el mismo denominador; la correlación no lleva unidades y la pendiente sí.

**Ejemplo 2.** Para $x=(0,1,2,3)$ y $y=(1,3,4,6)$, $\bar x=1.5$, $\bar y=3.5$, $S_{xx}=5$, $S_{xy}=8$. Resultan $\hat w=1.6$, $\hat b=1.1$. Las predicciones son $(1.1,2.7,4.3,5.9)$ y los residuos $(-0.1,0.3,-0.3,0.1)$. La suma es cero y el producto escalar con $x$ también es cero. El RSS es 0.20 y el MSE 0.05. La regla es exacta para estos datos, no una aproximación obtenida por iteraciones.

![Ajuste de Hooke y residuos](figuras/01-hooke.png)

La figura muestra un ajuste sintético con incertidumbre en fuerza y la estructura de sus residuos. No se fuerza la recta a pasar por el origen.

## 4. Intercepto, centrado y restricciones físicas

Centrar $u_i=x_i-\bar x$ no altera el espacio de funciones: $b+wx=(b+w\bar x)+wu$. Ahora el intercepto corresponde a la predicción en el centro de los datos y es igual a $\bar y$. En las ecuaciones normales, la columna de unos y la columna centrada son ortogonales. Centrar mejora a menudo la interpretación y la estabilidad. Estandarizar también cambia la escala de los coeficientes; para convertir de vuelta desde $z=(x-m)/s$ se usa $w_x=w_z/s$ y $b_x=b_z-w_z m/s$.

Si la teoría física obliga a pasar por el origen y el cero instrumental está calibrado, el modelo restringido $y=wx$ puede ser apropiado. Su derivada da $\hat w_0=\sum_i x_i y_i/\sum_i x_i^2$. No se puede aplicar la fórmula centrada al modelo sin intercepto. Bajo un modelo verdadero con intercepto omitido, $E[\hat w_0\mid x]=w+b\sum_i x_i/\sum_i x_i^2$. Aunque la restricción reduzca la varianza, puede introducir sesgo. Una restricción física debe justificarse antes de examinar las métricas, no imponerse para hacer que una gráfica parezca más convincente.

**Ejemplo 3.** En los datos anteriores, la recta por el origen tiene pendiente $29/14\approx2.0714$, distinta de 1.6. Si se espera una proporcionalidad perfecta, la diferencia sugiere investigar el intercepto y la calibración, no descartar arbitrariamente el dato en $x=0$.

## 5. Regresión múltiple y matriz de diseño

Generalizamos a $p$ parámetros, incluido el intercepto. Definimos $X\in\mathbb R^{n\times p}$, $\beta\in\mathbb R^p$ y $y\in\mathbb R^n$. Cada fila contiene las características de una observación; cada columna, una característica evaluada en todo el conjunto. Si tenemos $d$ entradas y un intercepto, $p=d+1$.

$$X=\begin{pmatrix}1&x_{11}&\cdots&x_{1d}\\ \vdots&\vdots&&\vdots\\1&x_{n1}&\cdots&x_{nd}\end{pmatrix},\qquad y=X\beta+\varepsilon.$$

La predicción para una entrada nueva se obtiene mediante un producto escalar. Una ecuación lineal en parámetros no exige linealidad en las variables originales: se pueden construir columnas $t^2$, $\sin(\omega t)$ con frecuencia conocida o $1/T$. La Clase 22 estudiará más profundamente las funciones de base y la regularización; aquí las introducimos mediante modelos físicos.

**Ejemplo 4.** Una partícula con aceleración constante obedece $s(t)=s_0+v_0t+gt^2/2$. Construye las columnas $1,t,t^2/2$. Aunque $s$ sea cuadrática en tiempo, el vector $\beta=(s_0,v_0,g)^T$ aparece linealmente. Usando metros y segundos, las unidades de los tres parámetros son m, m/s y m/s². Si en cambio usas $t^2$, el último coeficiente representa $g/2$. Una confusión entre estas dos matrices de diseño introduce un factor dos que ningún algoritmo detecta automáticamente.

## 6. Ecuaciones normales, convexidad y solución

El objetivo matricial es

$$J(\beta)=\frac{1}{2n}(y-X\beta)^T(y-X\beta).$$

Expandimos $2nJ=y^Ty-2\beta^TX^Ty+\beta^TX^TX\beta$. Por simetría de $X^TX$,

$$\nabla J=\frac1n X^T(X\beta-y),\qquad \nabla^2J=\frac1n X^TX.$$

Para cualquier $v$, $v^TX^TXv=\|Xv\|^2\ge0$. El Hessiano es semidefinido positivo; el problema es convexo. Si $\operatorname{rank}(X)=p$, el Hessiano es definido positivo y existe un único mínimo:

$$X^TX\hat\beta=X^Ty,\qquad \hat\beta=(X^TX)^{-1}X^Ty.$$

Esta expresión es una deducción, no una recomendación de invertir matrices en código. En rango deficiente puede haber infinitos minimizadores. Si $v\in\ker(X)$, entonces $X(\hat\beta+v)=X\hat\beta$. Las predicciones sobre los datos de entrenamiento son iguales, pero los parámetros individuales pueden ser no identificables y las predicciones nuevas podrían diferir fuera del subespacio de filas de $X$.

**Ejemplo 5.** Para $X$ con filas $(1,0,0),(1,1,0),(1,0,1),(1,1,1)$ y $y=(2,5,6,9)^T$, $\beta=(2,3,4)^T$ satisface todas las ecuaciones. Si se agrega una columna idéntica a la segunda, cualquier reparto de 3 entre esos dos coeficientes predice lo mismo. No hay información que distinga sus contribuciones individuales.

## 7. Geometría de los mínimos cuadrados

Cada columna de $X$ es un vector en el espacio de observaciones $\mathbb R^n$. El vector de predicciones debe pertenecer al espacio columna $\mathcal C(X)$. La mejor aproximación euclídea a $y$ es su proyección ortogonal sobre ese espacio. La condición de ortogonalidad $X^Te=0$ coincide con las ecuaciones normales. Para rango completo, $P=X(X^TX)^{-1}X^T$ es la matriz de proyección: $P^T=P$, $P^2=P$. Así, $\hat y=Py$ y $e=(I-P)y$. Se verifica $(\hat y)^Te=0$.

Una demostración alternativa: para cualquier perturbación $v$, $\|y-X(\hat\beta+v)\|^2=\|e-Xv\|^2=\|e\|^2+\|Xv\|^2$, porque el término cruzado es cero. La pérdida jamás disminuye al alejarse del mínimo. Con intercepto, el vector constante pertenece al espacio columna y por ello $\sum e_i=0$. Sin intercepto, no se garantiza. La perspectiva geométrica será útil para PCA y métodos kernel: los algoritmos pueden interpretarse como aproximaciones en espacios de características.

![Proyección y paisaje cuadrático de la pérdida](figuras/02-geometria.png)

**Ejemplo 6.** Si $x=(0,1,2)$ e $y=(1,3,2)$, se obtiene $\hat b=1.5$, $\hat w=0.5$, $\hat y=(1.5,2,2.5)$ y $e=(-0.5,1,-0.5)$. Comprueba los productos escalares con ambos vectores columna. El residuo es una dirección ortogonal al plano de predicciones; el vector de salida original no está en ese plano.

## 8. Solución numérica: QR, SVD y rango

Las ecuaciones normales elevan al cuadrado el número de condición espectral: si $X=U\Sigma V^T$ tiene rango completo, los autovalores de $X^TX$ son los cuadrados de los valores singulares. Por tanto $\kappa_2(X^TX)=\kappa_2(X)^2$. Una matriz con condición $10^8$ puede conducir a un sistema normal con condición $10^{16}$, comparable a la inversa de la precisión relativa de float64. No implica siempre pérdida completa de precisión, pero es una advertencia importante.

QR expresa $X=QR$ con columnas ortonormales de $Q$ y $R$ triangular superior. La minimización se reduce a resolver $R\hat\beta=Q^Ty$ si el rango es completo. SVD permite además una solución de norma mínima $\hat\beta=X^+y$, donde $X^+=V\Sigma^+U^T$ invierte solo valores singulares considerados no nulos. El umbral numérico depende de la escala y precisión; el rango numérico no es una propiedad absoluta independiente de tolerancia. En NumPy usa `np.linalg.lstsq(X,y,rcond=None)`, que devuelve estimación, residuos (si procede), rango y valores singulares. Para una comprobación didáctica se puede comparar con `solve(X.T@X,X.T@y)`, pero no tomarla como método universal.

![Colinealidad y sensibilidad de los coeficientes](figuras/03-colinealidad.png)

**Ejemplo 7.** Dos columnas de temperatura, una expresada en °C y otra en K, son afínmente dependientes con intercepto: $T_K=T_C+273.15$. Agregarlas no añade información. Si hay pequeñas diferencias de calibración, el rango podría ser completo pero las estimaciones individuales muy inestables. Es mejor conservar una sola representación y declarar las unidades.

## 9. Descenso del gradiente y escalado de características

El mismo mínimo se puede encontrar iterativamente:

$$\beta_{k+1}=\beta_k-\eta X^T(X\beta_k-y)/n.$$

Restando una solución óptima, $\delta_{k+1}=(I-\eta H)\delta_k$ con $H=X^TX/n$. En la base de autovectores de $H$, cada componente se multiplica por $1-\eta\lambda_j$. Para rango completo la convergencia requiere $0<\eta<2/\lambda_{\max}$. Cuando el cociente entre autovalores es grande, las direcciones de menor curvatura evolucionan lentamente. Escalar las columnas puede aliviar el problema, aunque no elimina dependencias lineales. La Clase 11 ya demostró este resultado para cuadráticas generales; ahora se aplica a una pérdida supervisada real.

El gradiente por lotes tiene costo proporcional a $np$ por iteración. Una factorización directa densa puede costar aproximadamente $np^2$ para $n\ge p$; su conveniencia depende del tamaño, dispersidad y condición. En el caso pequeño de física experimental, la factorización suele ser preferible. SGD permite actualizar con minibatches cuando el conjunto es grande; el mínimo ya no se alcanza exactamente en cada paso. El conjunto de prueba nunca debe intervenir en la actualización de parámetros.

![Descenso del gradiente antes y después de escalar](figuras/04-descenso.png)

**Ejemplo 8.** Si $H$ tiene autovalores 1 y 100, usar $\eta=0.01$ anula en un paso la componente rápida, pero multiplica la lenta por 0.99. Después de cien iteraciones queda aproximadamente 36.6 % de esa componente. La mala condición explica por qué la pérdida puede descender rápidamente al inicio y luego parecer estancada. En dos columnas ortogonales y normalizadas, el Hessiano puede ser la identidad y una tasa unitaria resuelve el problema en un paso ideal.

## 10. Interpretación probabilística: MLE y Gauss–Markov

Si $\varepsilon_i\mid X$ son independientes y gaussianos de media cero y varianza común $\sigma^2$, la verosimilitud condicional es

$$p(y\mid X,\beta,\sigma^2)=(2\pi\sigma^2)^{-n/2}\exp[-RSS/(2\sigma^2)].$$

Su logaritmo negativo es $n\ln(2\pi\sigma^2)/2+RSS/(2\sigma^2)$. Para $\sigma^2>0$ fija, minimizarlo equivale a mínimos cuadrados. Si se estima también $\sigma^2$, la derivada conduce a $\hat\sigma^2_{MLE}=RSS/n$ cuando RSS es positivo. Para inferencia lineal clásica se usa $s^2=RSS/(n-p)$, con rango completo y $n>p$. La pérdida de $p$ grados de libertad se explica por la proyección $I-P$, de rango $n-p$: $E[RSS\mid X]=\sigma^2\operatorname{tr}(I-P)=(n-p)\sigma^2$.

La normalidad no es necesaria para que OLS sea insesgado ni para el teorema de Gauss–Markov. Si $E[\varepsilon\mid X]=0$, $\operatorname{Cov}(\varepsilon\mid X)=\sigma^2 I$ y rango completo, OLS es el estimador lineal insesgado de menor covarianza en sentido semidefinido. Demostración: sea $A=(X^TX)^{-1}X^T$ y cualquier estimador lineal insesgado $By$ con $BX=I$. Entonces $B=A+C$ con $CX=0$. Como $AC^T=(X^TX)^{-1}X^TC^T=0$, $\operatorname{Cov}(By)-\operatorname{Cov}(Ay)=\sigma^2 CC^T\succeq0$. No afirma optimalidad frente a todos los estimadores sesgados o no lineales, ni protege frente a un modelo incorrecto.

**Ejemplo 9.** Si $n=10,p=2,RSS=0.8$ N², la varianza MLE es 0.08 N², mientras que la estimación insesgada es 0.10 N². La raíz de esta última es 0.3162 N. El RMSE de entrenamiento es 0.2828 N; ambas magnitudes responden a preguntas diferentes.

## 11. Covarianza de los coeficientes e intervalos

De $\hat\beta=\beta+(X^TX)^{-1}X^T\varepsilon$ obtenemos $E[\hat\beta\mid X]=\beta$ y

$$\operatorname{Cov}(\hat\beta\mid X)=\sigma^2(X^TX)^{-1}.$$

Para regresión simple con intercepto, $\operatorname{Var}(\hat w)=\sigma^2/S_{xx}$, $\operatorname{Var}(\hat b)=\sigma^2(1/n+\bar x^2/S_{xx})$ y $\operatorname{Cov}(\hat b,\hat w)=-\sigma^2\bar x/S_{xx}$. Centrar en $\bar x$ elimina esta última covarianza en la parametrización centrada. El diseño experimental influye directamente en la información de Fisher $X^TX/\sigma^2$. Si todos los valores de $x$ están concentrados, la pendiente se estima con gran incertidumbre incluso con numerosos puntos.

Con errores normales, $RSS/\sigma^2\sim\chi^2_{n-p}$ y es independiente de $\hat\beta$ por ortogonalidad de las proyecciones gaussianas. De ahí surge el intervalo t para el coeficiente $j$:

$$\hat\beta_j\pm t_{1-\alpha/2,n-p}\,s\sqrt{[(X^TX)^{-1}]_{jj}}.$$

**Ejemplo 10.** Para el ejemplo 2, $s^2=0.20/(4-2)=0.10$. El error estándar de la pendiente es $\sqrt{0.10/5}=0.1414$. Con dos grados de libertad y un cuantil 4.303, el intervalo del 95 % es aproximadamente $(0.9915,2.2085)$. Cuatro observaciones pueden dar una recta visualmente convincente y, sin embargo, una pendiente imprecisa. Los intervalos son frecuentistas, no probabilidades posteriores de un parámetro fijo.

## 12. Predicción media frente a observación futura

Para una fila nueva $x_*^T$ (incluido el intercepto), $\hat m_*=x_*^T\hat\beta$. Su varianza de estimación es $\sigma^2 h_*$ con $h_*=x_*^T(X^TX)^{-1}x_*$. La nueva medición independiente $Y_*=x_*^T\beta+\varepsilon_*$ agrega la varianza $\sigma^2$. Los intervalos del 95 % (bajo normalidad y los supuestos anteriores) son

$$\hat m_*\pm t_{.975,n-p}s\sqrt{h_*},\qquad
\hat m_*\pm t_{.975,n-p}s\sqrt{1+h_*}.$$

El segundo es más ancho porque incluso conocer perfectamente la recta no elimina el ruido de una nueva lectura. En regresión simple, $h_*=1/n+(x_*-\bar x)^2/S_{xx}$. Fuera del intervalo de entrenamiento, la incertidumbre estimada aumenta, pero las bandas no incluyen automáticamente el error debido a extrapolar una ley falsa. Esta diferencia es crucial cuando se reporta una constante calibrada o una predicción para otro montaje. No deben confundirse intervalos puntuales con bandas simultáneas para todos los valores de entrada.

![Intervalo de confianza de la media e intervalo predictivo](figuras/05-intervalos.png)

**Ejemplo 11.** Con los datos del ejemplo 2 y $x_*=1.5$, $h_*=1/4$, $\hat m_*=3.5$. El semiancho del intervalo de la media es $4.303\sqrt{0.1/4}=0.6804$; el predictivo es $4.303\sqrt{0.1(1.25)}=1.5213$. Una predicción individual necesita considerar tanto la incertidumbre de la recta como la dispersión de una lectura futura.

## 13. Heterocedasticidad, mínimos cuadrados ponderados y GLS

En instrumentos reales, la incertidumbre puede cambiar con el rango de medición. Si las observaciones siguen siendo independientes pero tienen varianzas conocidas $\sigma_i^2$, la log-verosimilitud gaussiana pondera el cuadrado de cada residuo por $1/\sigma_i^2$. En notación matricial, $W=\operatorname{diag}(1/\sigma_i^2)$ y se minimiza $(y-X\beta)^TW(y-X\beta)$. Las ecuaciones normales ponderadas producen $\hat\beta_W=(X^TWX)^{-1}X^TWy$. Si las varianzas son exactas, su covarianza es $(X^TWX)^{-1}$. En código basta dividir cada fila y respuesta por su desviación estándar y aplicar `lstsq`. Ponderar por el inverso de la desviación en vez de su cuadrado en el objetivo da otra función.

Si hay correlaciones entre errores, sustituimos la matriz diagonal por $R=\operatorname{Cov}(\varepsilon\mid X)\succ0$. GLS minimiza $e^TR^{-1}e$. Con Cholesky $R=LL^T$, el sistema blanqueado usa $L^{-1}X$ y $L^{-1}y$; resolver sistemas triangulares evita invertir $R$. Una matriz de ruido mal especificada puede empeorar la eficiencia. Si las varianzas son desconocidas, deben estimarse o emplearse métodos de incertidumbre robusta; no se puede asumir que los intervalos clásicos conservan cobertura.

![Ajuste gravitatorio ponderado y dispersión del estimador](figuras/06-ponderados.png)

**Ejemplo 12.** Dos lecturas de una magnitud constante son 10 y 14, con desviaciones 1 y 2. La media ordinaria es 12; la ponderada es $(10+14/4)/(1+1/4)=10.8$. Su varianza teórica es $1/1.25=0.8$, frente a 1.25 de la media simple. Las ponderaciones se justifican por la incertidumbre instrumental, no por el deseo de acercar el resultado a una referencia.

## 14. Métricas de ajuste y de predicción

El MAE es $n^{-1}\sum |e_i|$, el RMSE es $\sqrt{n^{-1}\sum e_i^2}$ y ambos tienen las mismas unidades que la respuesta. El MSE tiene unidades cuadradas. El coeficiente $R^2=1-RSS/TSS$ usa $TSS=\sum(y_i-\bar y)^2$. En entrenamiento con intercepto y respuesta no constante, $TSS=RSS+\sum(\hat y_i-\bar y)^2$, porque el residuo es ortogonal a las predicciones centradas. Por ello $0\le R^2\le1$ allí, pero no en prueba ni necesariamente sin intercepto. En prueba, $R^2<0$ indica peor suma cuadrática que predecir la media de esas etiquetas de prueba (referencia descriptiva, no modelo que deba aprenderse de prueba). Si TSS es cero, la fórmula es indefinida; algunas bibliotecas aplican convenciones.

El $R^2$ ajustado, $1-(1-R^2)(n-1)/(n-p)$, penaliza el número de parámetros cuando $p$ incluye intercepto y $n>p$. No reemplaza la evaluación fuera de muestra ni garantiza inferencia válida después de seleccionar variables. Una métrica alta puede deberse a un intervalo de entradas amplio o a una tendencia compartida y no implica causalidad.

**Ejemplo 13.** Para el ejemplo 2, $TSS=13$, $RSS=0.20$, de modo que $R^2=0.984615$. MAE=0.20 y RMSE=0.223607. Un nuevo conjunto con valores verdaderos $(3,4,5)$ y predicciones $(6,7,8)$ tiene $RSS=27$, $TSS=2$, $R^2=-12.5$. Esto es posible aunque el modelo se haya ajustado bien a otro conjunto.

## 15. Diagnóstico de residuos, apalancamiento e influencia

Antes de interpretar coeficientes hay que investigar qué quedó sin explicar. En una gráfica de residuos contra predicciones, una curvatura sistemática sugiere una media mal especificada; un embudo puede indicar varianza creciente; oscilaciones ordenadas por tiempo pueden sugerir dependencia. Una gráfica Q–Q compara cuantiles observados con cuantiles de una normal, pero no demuestra independencia. Un valor atípico puede provenir de un error de adquisición o de un régimen físico distinto; no debe eliminarse solo por empeorar el ajuste.

El apalancamiento de la observación $i$ es $h_{ii}=P_{ii}$. Tiene valores entre cero y uno y suma $p$. Mide qué tan singular es la configuración de sus entradas respecto al diseño. Un punto de alto apalancamiento no necesariamente presenta un residuo grande; si arrastra la recta hacia sí, el residuo puede ser pequeño. El residuo internamente studentizado es $e_i/(s\sqrt{1-h_{ii}})$ cuando $h_{ii}<1$. La distancia de Cook $D_i=e_i^2 h_{ii}/[ps^2(1-h_{ii})^2]$ cuantifica la influencia sobre el conjunto de predicciones, bajo rango completo y las condiciones usuales. Se utiliza como diagnóstico, no como prueba automática de descarte. Comparar el ajuste con y sin un punto debe documentarse y justificarse físicamente.

![Residuos de un modelo mal especificado y observación influyente](figuras/07-diagnostico.png)

**Ejemplo 14.** En un ajuste con $p=2$, $s^2=1$ y un punto con $e_i=1$ y $h_{ii}=0.8$, $D_i=10$. Otro punto con el mismo residuo y $h_{ii}=0.1$ tiene $D_i\approx0.0617$. La misma discrepancia vertical puede alterar mucho o poco los parámetros dependiendo de dónde se observó.

## 16. Regresión física múltiple y variables omitidas

Los coeficientes de un modelo múltiple expresan cambios de la respuesta al variar una característica manteniendo fijas las demás. No siempre es físicamente posible variar una característica por separado; las interpretaciones deben respetar las relaciones experimentales. Si el modelo real es $Y=b+\beta_1 X_1+\beta_2 X_2+\varepsilon$ y ajustamos solamente $X_1$ con intercepto, la pendiente poblacional es $\beta_1+\beta_2\operatorname{Cov}(X_1,X_2)/\operatorname{Var}(X_1)$ cuando el error es exógeno. Se deduce sustituyendo $Y$ en la identidad $\operatorname{Cov}(X_1,Y)/\operatorname{Var}(X_1)$. Una variable omitida correlacionada confunde el efecto de interés. Incluirla puede corregir el sesgo si el modelo causal y las mediciones son adecuados; incluir cualquier variable indiscriminadamente no asegura causalidad.

**Ejemplo 15.** Un modelo ilustrativo de intensidad acústica es $Y=2+3H+0.5T+\varepsilon$, con humedad adimensional $H$ y temperatura centrada $T$ en °C. Si $\operatorname{Cov}(H,T)/\operatorname{Var}(H)=4$ °C, una regresión simple atribuye a la humedad una pendiente $3+0.5(4)=5$. No es evidencia de una relación causal más fuerte. En una investigación con plantas, controlar o registrar temperatura, sensor y sesión ayuda a formular modelos, pero deben mantenerse identificadas las unidades experimentales.

## 17. Evaluación honesta y particiones de datos

El error de entrenamiento estima qué tan bien se adapta el modelo a los datos que ya vio. El error de prueba busca estimar el riesgo en datos nuevos del dominio objetivo. Separa entrenamiento, validación y prueba antes de escoger transformaciones o hiperparámetros. Ajusta media y desviación estándar solo en entrenamiento; aplica las mismas estadísticas a validación y prueba. Elige variables y modelos con entrenamiento y validación, y reserva prueba para una evaluación final. La fuga de datos puede producir métricas excelentes sin capacidad de generalizar.

Cuando hay repetición por dispositivo, planta o sujeto, dividir aleatoriamente filas puede dejar registros de la misma unidad en ambos conjuntos. Si el objetivo es predecir una planta nueva, separa por planta. Si se quiere predecir el futuro de una serie, usa particiones temporales. Una división aleatoria de filas sí puede ser pertinente para un objetivo más limitado, como interpolar dentro de unidades ya conocidas, pero no responde la pregunta de generalización a unidades nuevas. La elección depende de qué datos habrá disponibles en producción. La Clase 18 ya mostró las consecuencias inferenciales de la pseudorreplicación; aquí aparece su consecuencia predictiva.

![Comparación entre partición aleatoria y por unidades](figuras/08-generalizacion.png)

**Ejemplo 16.** Supón 30 plantas con 20 registros cada una y una variable indicadora de identidad. Si la identidad tiene un efecto propio, el modelo aprende el intercepto de cada planta presente en entrenamiento. La prueba aleatoria puede reutilizar ese efecto; para una planta no vista, no hay coeficiente estimado. El laboratorio F compara estas tareas manteniendo la respuesta y las características principales iguales. Los datos son simulados y no demuestran ningún efecto real en plantas.

## 18. Implementación reproducible en Python

Para múltiples variables, construye `X = np.column_stack([np.ones(len(y)), x1, x2])`. Después `beta, rss, rank, singular = np.linalg.lstsq(X, y, rcond=None)`. Verifica dimensiones, rango y el residuo con `np.linalg.norm(X.T @ (y-X@beta))` relativo a las escalas del problema. Si trabajas con `LinearRegression` de Scikit-learn, pasa las características sin columna constante y usa `fit_intercept=True`; o pasa la matriz completa y usa `fit_intercept=False`. Evita duplicar el intercepto. Compara predicciones, no solo coeficientes: si hay rango deficiente pueden elegir distintas soluciones equivalentes en entrenamiento.

Para un flujo real, una `Pipeline` con transformador y estimador permite aplicar el mismo procesamiento a los datos nuevos. Los resultados se deben acompañar del conjunto de entrenamiento, dominio de validez, unidades, versiones y semilla cuando hay simulación. El MSE y RMSE no son suficientes: inspecciona residuos y estabilidad de coeficientes. Si el objetivo es un parámetro físico, examina el modelo de ruido y la incertidumbre; si es predecir, examina generalización. A veces ambos objetivos coinciden y a veces no: una combinación de variables altamente correlacionadas puede predecir muy bien sin identificar sus efectos individuales.

## 19. Límites y decisión sobre el siguiente modelo

OLS supone que la matriz de diseño se conoce; el error de medición en las entradas puede generar sesgo. Por ejemplo, con $X_{obs}=X+U$, $Y=b+wX+\varepsilon$, errores independientes centrados y varianza de $X$ positiva, la pendiente poblacional estimada con $X_{obs}$ es $w\operatorname{Var}(X)/(\operatorname{Var}(X)+\operatorname{Var}(U))$. Este sesgo de atenuación no desaparece aumentando el número de observaciones bajo ese modelo. Para entradas inciertas se requieren modelos de errores en variables, calibración independiente o regresión ortogonal con escalas apropiadas. Si las colas son pesadas, los cuadrados dan mucho peso a residuos extremos; la pérdida de Huber o absoluta puede ser más adecuada. Si aparecen curvaturas, puede ser necesario un modelo de base no lineal o una ley física diferente. Si los coeficientes son inestables, Ridge o Lasso pueden ayudar a la predicción, pero no crean identificabilidad física. Estas alternativas se desarrollarán en clases posteriores.

## 20. Laboratorios y proyecto integrador

Realiza las seis prácticas de [laboratorio](laboratorio.ipynb) en orden. A: ajusta Hooke y verifica condiciones normales. B: analiza colinealidad y compara soluciones NumPy, QR y SVD. C: compara descenso en escalas distintas. D: ajusta caída libre, estima parámetros y bandas de incertidumbre. E: contrasta OLS y WLS, observa residuos e influencia. F: evalúa generalización a nuevas unidades con particiones por grupo. Los códigos incluyen aserciones de identidades exactas o tolerancias de simulación razonables.

Proyecto: diseña una calibración de aceleración constante. Genera al menos tres diseños temporales diferentes con igual número de observaciones y un modelo de ruido declarado. Ajusta los parámetros de posición inicial, velocidad y aceleración; reporta sus unidades, matriz de diseño, rango, condición, estimaciones, covarianza, bandas de predicción y error de prueba. Compara con una recta sin término cuadrático. Repite el experimento con incertidumbre creciente y contrasta OLS con WLS. Explica qué diseño escogerías para medir aceleración y cuál sería su límite físico. Entrega código, figuras y una discusión que separe simulación de evidencia real. No uses prueba para elegir el diseño. Como extensión, añade ruido compartido por sesión y justifica una división por sesiones. Usa la rúbrica de [evaluación](evaluacion.md) y los [ejercicios](ejercicios.ipynb) antes de mirar las [soluciones](soluciones.ipynb).

## 21. Formulario y errores frecuentes

| Concepto | Expresión |
|---|---|
| Recta simple | $\hat w=S_{xy}/S_{xx}$, $\hat b=\bar y-\hat w\bar x$ |
| Pérdida | $J=\|y-X\beta\|^2/(2n)$ |
| Gradiente | $X^T(X\beta-y)/n$ |
| Ecuaciones normales | $X^TX\hat\beta=X^Ty$ |
| Proyección | $P=XX^+$ |
| Covarianza OLS clásica | $\sigma^2(X^TX)^{-1}$ |
| Varianza residual insesgada | $RSS/(n-p)$ |
| WLS/GLS | $\min e^TR^{-1}e$ |
| Leverage nuevo | $h_*=x_*^T(X^TX)^{-1}x_*$ |
| $R^2$ | $1-RSS/TSS$ |

Errores frecuentes: invertir matrices innecesariamente; olvidar el intercepto; confundir coeficiente con correlación; asumir causalidad por un $R^2$ alto; usar desviaciones en lugar de varianzas como pesos; confundir un intervalo de la media con uno predictivo; dividir por $n$ para estimar insesgadamente la varianza residual; interpretar los residuos como errores independientes; calcular escalado con toda la muestra; utilizar una división por filas para evaluar unidades nuevas; confundir interpolación con extrapolación. Antes de pasar de clase, verifica que sabes explicar cada error con un ejemplo físico.

## 22. Glosario y cierre

**Característica:** entrada evaluada por el modelo. **Etiqueta:** respuesta medida. **Matriz de diseño:** matriz de características. **Residuo:** diferencia observada menos predicha. **Identificabilidad:** capacidad de distinguir parámetros por la distribución de observaciones. **Apalancamiento:** posición de una observación respecto al espacio de diseño. **Heterocedasticidad:** varianza de error no constante. **Generalización:** rendimiento en nuevos datos del dominio de interés. **Fuga de datos:** uso indebido de información que no estaría disponible al predecir. **Exogeneidad:** en este contexto, media condicional cero del error. **OLS:** mínimos cuadrados ordinarios. **WLS:** mínimos cuadrados ponderados. **GLS:** mínimos cuadrados generalizados.

La regresión lineal constituye un modelo de referencia, no una solución universal. Conecta directamente los fundamentos de álgebra, cálculo, probabilidad e inferencia con un algoritmo entrenable. La siguiente clase ampliará la familia de características mediante regresión polinomial y funciones de base, estudiando sobreajuste, regularización Ridge y Lasso, y validación para controlar la complejidad. Consulta las [referencias](referencias.md) para profundizar.
