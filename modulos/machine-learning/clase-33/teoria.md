# Clase 33 — Mezclas gaussianas y algoritmo EM

**Módulo II · Unidad 10 · Aprendizaje no supervisado.** Prerrequisitos: clases 13–20, 24, 31–32. Tiempo orientativo: 12–14 horas entre lectura, deducciones, programación y evaluación. Material original de enseñanza basado en Bishop, capítulo 9, y ESL, sección 14.3.7; las ampliaciones sobre diseño experimental, regularización y selección de modelos se distinguen en [referencias](referencias.md).

## 0. Ruta de aprendizaje

Al terminar podrás escribir un modelo generativo con variables latentes discretas, deducir sus momentos y sus responsabilidades, implementar EM con operaciones matriciales estables, demostrar bajo qué condiciones aumenta la verosimilitud y diagnosticar degeneraciones. Aprenderás a seleccionar el número de componentes sin utilizar etiquetas, a interpretar la incertidumbre de pertenencia y a distinguir una densidad marginal de una probabilidad posterior. Estas capacidades serán necesarias en los modelos generativos y la inferencia aproximada de los siguientes módulos.

Primero reproduce las deducciones en papel. Después ejecuta [el laboratorio](laboratorio.ipynb) en orden, completa [los ejercicios](ejercicios.ipynb) antes de consultar [las soluciones](soluciones.ipynb) y resuelve [la evaluación](evaluacion.md). No confundas la ejecución de un notebook con el dominio conceptual. Registra los resultados y explica qué supuestos físicos o estadísticos se requieren para interpretarlos.

## 1. De las distancias a los modelos generativos

K-means asigna cada punto al centro más próximo y minimiza distorsión cuadrática. DBSCAN construye componentes de núcleos conectados a partir de una escala de densidad local. Ambos permiten explorar estructuras sin conocer etiquetas, pero no representan explícitamente la distribución que pudo producir los datos. Un modelo de mezcla gaussiana, o GMM, propone un mecanismo probabilístico de generación de observaciones. Cada medición proviene de una componente latente; cada componente describe una población mediante una media y una covarianza. No se conoce de antemano cuál produjo una medición concreta.

Imagina dos regímenes de vibración que se superponen en frecuencia, pero difieren en amplitud y en la relación entre ambas variables. Una frontera de asignación rígida oculta cuán difícil resulta distinguir un pulso situado entre los regímenes. Un GMM entrega probabilidades relativas para cada componente. La palabra componente es deliberada: una componente matemática puede representar un mecanismo físico, una aproximación local de una distribución no gaussiana, un instrumento o incluso un artefacto experimental. Su interpretación exige evidencia independiente. No hace falta que la mezcla tenga tantos máximos como componentes.

## 2. Densidad de mezcla y proceso latente

Sea $x\in\mathbb R^d$ una observación y $z\in\{1,\dots,K\}$ su indicador latente. Definimos $P(z=k)=\pi_k$, con $\pi_k\geq0$, $\sum_k\pi_k=1$. Condicionalmente,

$$p(x\mid z=k)=\mathcal N(x\mid\mu_k,\Sigma_k).$$

Con covarianza simétrica definida positiva, la densidad normal multivariada es

$$\mathcal N(x\mid\mu,\Sigma)=(2\pi)^{-d/2}|\Sigma|^{-1/2}\exp[-\tfrac12(x-\mu)^T\Sigma^{-1}(x-\mu)].$$

Por probabilidad total, la densidad observada es

$$p(x\mid\theta)=\sum_{k=1}^K\pi_k\mathcal N(x\mid\mu_k,\Sigma_k).$$

Es una densidad válida porque cada sumando es no negativo y la integral vale $\sum_k\pi_k=1$. Para simular una observación, primero extraemos una categoría con los pesos de mezcla y después una normal correspondiente a esa categoría. No se extrae una observación de cada normal para sumarlas. Una combinación lineal de normales independientes vuelve a ser normal, pero una mezcla puede ser multimodal, asimétrica o presentar colas más pesadas que una normal ajustada a sus dos primeros momentos.

**Ejemplo 1.** Un detector registra el 70 % de sus pulsos en un régimen cuya amplitud sigue $\mathcal N(2,1)$ y el 30 % en otro de distribución $\mathcal N(6,4)$ (segundo parámetro: varianza). La densidad en 2 es $0.7/\sqrt{2\pi}+0.3e^{-2}/\sqrt{8\pi}\approx0.28735$ por unidad de amplitud. Esa cantidad no es una probabilidad puntual; para obtener la probabilidad de una banda se integra la densidad sobre el intervalo. Las unidades de una densidad continua son las inversas de las unidades de las variables.

![Densidad de mezcla y aportes ponderados de dos componentes](figuras/01-mezcla.png)

## 3. Momentos y descomposición de incertidumbre

Por esperanza total, $m=E[X]=\sum_k\pi_k\mu_k$. Aplicando la ley de covarianza total obtenemos

$$\operatorname{Cov}(X)=\sum_k\pi_k\Sigma_k+\sum_k\pi_k(\mu_k-m)(\mu_k-m)^T.$$

El primer término describe la dispersión interna de cada régimen; el segundo, la dispersión entre sus medias. Para deducirlo, expandimos $X-m=(X-\mu_k)+(\mu_k-m)$ condicionado a $z=k$. Los términos cruzados tienen esperanza nula porque $E[X-\mu_k\mid z=k]=0$. Quedan la covarianza condicional y el producto exterior de la diferencia de medias. En una dimensión recuperamos la ley de varianza total. Esta identidad no exige gaussianidad; solo momentos finitos.

**Ejemplo 2.** Para la mezcla del ejemplo anterior, $m=0.7(2)+0.3(6)=3.2$. La varianza interna es $0.7(1)+0.3(4)=1.9$; la externa, $0.7(2-3.2)^2+0.3(6-3.2)^2=3.36$. La varianza total vale 5.26. Ajustar una única normal puede reproducir media y varianza, pero perder estructura de mezcla. No es lícito identificar una varianza total grande con ruido instrumental sin investigar variación entre estados.

## 4. Responsabilidades: Bayes y asignación suave

Dados los parámetros, la probabilidad de que la componente $k$ haya generado $x_i$ se obtiene por Bayes:

$$r_{ik}=P(z_i=k\mid x_i,\theta)=\frac{\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(x_i\mid\mu_j,\Sigma_j)}.$$

La matriz $R$ tiene tamaño $n\times K$, entradas no negativas y filas de suma uno. En notación one-hot, $r_{ik}=E[\mathbf1_{z_i=k}\mid x_i,\theta]$. La suma por columna $N_k=\sum_i r_{ik}$ es una ocupación efectiva, no necesariamente entera. Las responsabilidades dependen de los pesos, distancias de Mahalanobis y determinantes. El máximo posterior define una etiqueta rígida si los costos de clasificación son iguales y queremos decidir entre componentes del modelo; sin embargo, perderemos información sobre la ambigüedad.

**Ejemplo 3.** Dos componentes equiprobables con medias −1 y 1 y desviación 1. Para $x=0.5$, las distancias cuadradas son 2.25 y 0.25. El cociente posterior de la segunda respecto de la primera vale $\exp(1)=2.71828$; por tanto, $r_2=0.731059$. Aunque se elija la segunda, la primera conserva probabilidad 0.268941. No es una confianza sobre la existencia real del estado físico, sino un posterior condicionado al modelo y parámetros fijados.

![Responsabilidades como función de la medición](figuras/02-responsabilidades.png)

## 5. Máxima verosimilitud con datos incompletos

Para observaciones independientes e idénticamente distribuidas, la log-verosimilitud es

$$\ell(\theta)=\sum_{i=1}^n\log\left[\sum_{k=1}^K\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)\right].$$

La dificultad consiste en que el logaritmo envuelve una suma. No podemos separar las contribuciones como en la estimación supervisada de gaussianas por clase. Si observáramos las variables latentes $z_i$, la log-verosimilitud completa sería

$$\ell_c(\theta)=\sum_{i,k}\mathbf1_{z_i=k}\left[\log\pi_k+\log\mathcal N(x_i\mid\mu_k,\Sigma_k)\right].$$

La separación permite ajustar cada componente mediante sus estadísticas suficientes. Pero los indicadores no son observables. EM reemplaza los indicadores desconocidos por sus esperanzas condicionales, utilizando parámetros actuales, y optimiza el promedio de la log-verosimilitud completa. No maximiza la esperanza de los parámetros ni inventa etiquetas verdaderas.

**Ejemplo 4.** Tres observaciones con responsabilidades de la primera componente $0.8,0.4,0.1$. La ocupación esperada es 1.3 y la segunda 1.7; las proporciones estimadas son 0.433333 y 0.566667. Redondear antes de estimar produciría ocupaciones 1 y 2 y cambiaría el problema de optimización.

## 6. Paso E y paso M

EM (Expectation–Maximization) alterna dos operaciones. En el paso E, con $\theta^{(t)}$ fijo, calcula las responsabilidades $r_{ik}^{(t)}$. En el paso M maximiza

$$Q(\theta\mid\theta^{(t)})=E_{Z\mid X,\theta^{(t)}}[\ell_c(\theta)]=\sum_{ik}r_{ik}^{(t)}[\log\pi_k+\log\mathcal N(x_i\mid\mu_k,\Sigma_k)].$$

Los nuevos parámetros alimentan el paso E siguiente. El algoritmo se inicia con pesos positivos, covarianzas definidas positivas y medias razonables. Puede emplearse K-means como inicialización, no como sustituto de la estimación posterior. Se controla el aumento de log-verosimilitud, la condición de las covarianzas y las ocupaciones. En un problema difícil conviene repetir la optimización con varias semillas y elegir según una regla de entrenamiento previamente fijada. En evaluación, las responsabilidades para observaciones reservadas se calculan con parámetros congelados.

## 7. Deducción de pesos y medias

En el paso M, las responsabilidades son constantes. Para maximizar $\sum_k N_k\log\pi_k$ con la restricción de suma uno, introducimos el multiplicador $\lambda$:

$$\mathcal L=\sum_kN_k\log\pi_k+\lambda(1-\sum_k\pi_k).$$

Al derivar, $N_k/\pi_k-\lambda=0$. Sumando $N_k=\lambda\pi_k$ sobre $k$ obtenemos $\lambda=n$, de donde $\pi_k=N_k/n$. La función es cóncava en los pesos positivos, por lo que se alcanza el máximo interior si todos los $N_k$ son positivos. Si una ocupación es cero, el máximo puede estar en el borde, donde esa componente no aporta información.

La dependencia en $\mu_k$ está contenida en el término $-\tfrac12\sum_i r_{ik}(x_i-\mu_k)^T\Sigma_k^{-1}(x_i-\mu_k)$. Su gradiente es $\Sigma_k^{-1}\sum_i r_{ik}(x_i-\mu_k)$. Igualando a cero y usando la invertibilidad de $\Sigma_k$ obtenemos

$$\mu_k=\frac{\sum_i r_{ik}x_i}{N_k}.$$

El Hessiano es $-N_k\Sigma_k^{-1}$, negativo definido si $N_k>0$. La media es el máximo único para la covarianza fijada. Las observaciones más compatibles con una componente contribuyen más a su centro.

**Ejemplo 5.** Para $x=(0,2,5)$ y pesos de pertenencia $(0.9,0.6,0.1)$, la ocupación es 1.6. La media ponderada es $(0+1.2+0.5)/1.6=1.0625$. La segunda componente recibe los pesos complementarios $(0.1,0.4,0.9)$, su ocupación es 1.4 y su media vale $5.3/1.4=3.785714$.

## 8. Deducción de la covarianza

Con la media actualizada, definimos $A_k=\sum_i r_{ik}(x_i-\mu_k)(x_i-\mu_k)^T$. La parte relevante del objetivo es

$$Q_k=-\frac{N_k}{2}\log|\Sigma_k|-\frac12\operatorname{tr}(\Sigma_k^{-1}A_k).$$

Para simplificar derivamos respecto a la precisión $P_k=\Sigma_k^{-1}$. Usando $\partial\log|P|/\partial P=P^{-T}$, y matrices simétricas, la condición estacionaria es $N_k P_k^{-1}-A_k=0$. En el cono de matrices positivas definidas, el log-determinante es cóncavo y el segundo término lineal en $P_k$; si $A_k$ es positiva definida, el máximo está en

$$\boxed{\Sigma_k=\frac{1}{N_k}\sum_i r_{ik}(x_i-\mu_k)(x_i-\mu_k)^T.}$$

El denominador es la ocupación efectiva, no $N_k-1$. Es máxima verosimilitud, no una estimación insesgada de covarianza. Con pesos blandos ni siquiera una corrección simple de grados de libertad tiene la misma interpretación que en una muestra independiente con pertenencia conocida.

**Ejemplo 6.** Continuando el ejemplo 5, $\Sigma_1=(0.9(0-1.0625)^2+0.6(2-1.0625)^2+0.1(5-1.0625)^2)/1.6=1.933594$. Puede comprobarse como $\sum r_i x_i^2/N_k-\mu_k^2$. La forma centrada es preferible numéricamente cuando la media es grande respecto a la dispersión.

## 9. Demostración de monotonía: Jensen, ELBO y KL

Para cualquier distribución auxiliar $q_i(k)$ sobre la variable latente, escribimos la descomposición

$$\ell(\theta)=\mathcal F(q,\theta)+\sum_i D_{KL}(q_i\Vert p(z_i\mid x_i,\theta)),$$

$$\mathcal F(q,\theta)=\sum_{ik}q_i(k)\log\frac{p(x_i,z_i=k\mid\theta)}{q_i(k)}.$$

La identidad se obtiene sumando y restando el logaritmo del posterior y usando que las probabilidades auxiliares suman uno. Dado que KL es no negativa, $\mathcal F$ es una cota inferior. En el paso E elegimos el posterior exacto bajo los parámetros actuales, haciendo que KL sea cero y que la cota toque a $\ell$. En el paso M, con $q$ fijo, la entropía de $q$ es constante y maximizar la cota equivale a maximizar $Q$. Entonces

$$\ell(\theta^{(t+1)})\geq\mathcal F(q^{(t)},\theta^{(t+1)})\geq\mathcal F(q^{(t)},\theta^{(t)})=\ell(\theta^{(t)}).$$

Es una demostración de no disminución, no de convergencia al máximo global. Si la secuencia de verosimilitudes está acotada, converge en valor; para garantizar convergencia de los parámetros o estacionariedad se requieren hipótesis adicionales. En mezclas gaussianas sin restricciones puede faltar incluso la cota superior. EM generalizado solo requiere que aumente la función auxiliar, mientras que añadir una perturbación arbitraria a una covarianza no garantiza monotonía de la verosimilitud original.

**Ejemplo 7.** Supongamos que el posterior actual es $(0.8,0.2)$ y elegimos $q=(0.5,0.5)$. La diferencia entre log-verosimilitud y cota vale $0.5\log(0.5/0.8)+0.5\log(0.5/0.2)=0.223144$ nats. Al elegir $q$ igual al posterior se anula la diferencia. Recuperamos de manera concreta la identidad variacional estudiada en la clase 20.

![Implementación exacta de EM y trayectoria de log-verosimilitud](figuras/03-em.png)

En la práctica B se generan 600 observaciones bidimensionales. Con la inicialización especificada, la log-verosimilitud total pasa de −2345.290441 a −1878.282028 tras 16 actualizaciones. La mejora es de 467.008413 nats. Scikit-learn, usando la misma inicialización y sin regularización, reproduce el valor final. Los pesos estimados son 0.583421 y 0.416579, y las medias son aproximadamente (−2.0112, −0.0522) y (2.0156, 1.0583). La coincidencia numérica de dos algoritmos comprueba consistencia del cálculo, no optimalidad global. La comparación con el generador, que solo se realiza a posteriori, da ARI 0.98005. Repite con centros iniciales muy próximos: analiza si necesitas más iteraciones o reinicios.

## 10. Implementación estable y diagnóstico

La evaluación directa de densidades en dimensión alta puede dar cero por subdesbordamiento. Sea $a_{ik}=\log\pi_k+\log\mathcal N(x_i\mid\mu_k,\Sigma_k)$. Si $m_i=\max_k a_{ik}$, calculamos

$$\log p(x_i)=m_i+\log\sum_k\exp(a_{ik}-m_i),\quad r_{ik}=\exp(a_{ik}-\log p(x_i)).$$

Este es logsumexp. Para la normal multivariada, factorizamos $\Sigma_k=L_k L_k^T$ con Cholesky. Resolvemos el sistema triangular $L_ku=x_i-\mu_k$; la distancia de Mahalanobis cuadrada es $u^Tu$ y el log-determinante $2\sum_j\log (L_k)_{jj}$. No calculamos una inversa explícita en cada observación. El coste por iteración de un GMM completo es del orden de $O(Kd^3+nKd^2)$; el almacenamiento de responsabilidades cuesta $O(nK)$. Las restricciones diagonales reducen el coste de evaluación a $O(nKd)$.

**Ejemplo 8.** Para puntuaciones logarítmicas −1000 y −1002, la exponenciación directa puede devolver cero en ambas y la normalización $0/0$. El desplazamiento por el máximo da $\log p=-1000+\log(1+e^{-2})=-999.873072$ y responsabilidades $(0.880797,0.119203)$. Esto no modifica el posterior. Comprueba filas de suma uno, valores finitos y covarianzas positivas definidas después de cada paso.

## 11. Tipos de covarianza y geometría

En Scikit-learn `GaussianMixture` permite cuatro estructuras: completa (una matriz simétrica por componente), compartida (una matriz común), diagonal (varianzas por dimensión sin términos cruzados) y esférica (una varianza por componente). La matriz completa describe elipses rotadas; la diagonal solo permite elipses alineadas con los ejes; la esférica genera contornos circulares en dos dimensiones. Las superficies de equiprobabilidad posterior incluyen determinantes y priors. Si las covarianzas son compartidas, al restar dos log-densidades se anulan los términos cuadráticos comunes, como en LDA. Con covarianzas distintas, la frontera puede ser cuadrática, como en QDA.

**Ejemplo 9.** Dos componentes con media cero, pesos iguales y matrices $\Sigma_1=[[1,0.8],[0.8,1]]$ y $\Sigma_2=[[1,-0.8],[-0.8,1]]$. Las marginales son idénticas. Para $x=(1,1)$, las distancias cuadradas son $2/1.8$ y $2/0.2$. Los determinantes son iguales, así que el log-odds de la primera es $(10-1.111111)/2=4.444444$, con posterior cercano a 0.9884. Las componentes solo se distinguen por correlación. Un modelo diagonal no puede representar esa diferencia real con una sola componente por estado.

![Comparación de K-means y GMM completa para correlaciones opuestas](figuras/04-covarianzas.png)

En C, las dos poblaciones de sensores tienen media cero y correlaciones de magnitud 0.88 con signos opuestos. El ARI de prueba para K-means es 0.00455, mientras que GMM completa obtiene 0.47615. Esto no es exactitud: ARI mide acuerdo de particiones descontando coincidencias por azar. Las gaussianas se superponen cerca del origen, por lo que incluso con parámetros conocidos no se recupera la identidad latente de todos los puntos. Entre los GMM comparados, el de covarianza completa obtiene log-densidad media −2.43382 frente a −2.72166 del diagonal. Las dos métricas aportan evidencia complementaria en esta simulación.

## 12. K-means como límite de un modelo de mezcla

Si todas las componentes tienen igual covarianza $\sigma^2 I$ y pesos uniformes fijos, las responsabilidades se reducen a un softmax de $-\|x-\mu_k\|^2/(2\sigma^2)$. Cuando $\sigma^2\to0$, para una observación con centro más cercano único, el peso de cualquier otro centro tiende a cero. La actualización de las medias se convierte entonces en el promedio de puntos asignados. Así se recupera la alternancia de Lloyd bajo estas condiciones. En empates, el límite conserva masa sobre los centros igualmente próximos. Si la varianza o pesos se ajustan libremente, la equivalencia con K-means deja de ser exacta.

**Ejemplo 10.** Para centros 0 y 2, consulta 0.5, la diferencia de distancias cuadradas es 2. Con varianza común 1, el posterior del centro 0 es $1/(1+e^{-1})=0.731059$. Para varianza 0.1 es $1/(1+e^{-10})=0.999955$. Para varianza 10 es 0.524979. La anchura de las componentes actúa como escala de suavidad, pero no es una temperatura termodinámica sin un modelo físico que la relacione con energía.

## 13. Singularidades, regularización y máximos locales

La máxima verosimilitud de una mezcla libre de al menos dos gaussianas no siempre tiene un máximo finito. Fijemos una componente de peso positivo que cubra todas las observaciones con densidad positiva. Centremos otra componente de peso $\eta>0$ en una observación $x_j$ y reduzcamos su covarianza a $\varepsilon^2 I$. En $x_j$, su densidad vale $(2\pi)^{-d/2}\varepsilon^{-d}$, que diverge al acercarse $\varepsilon$ a cero. Las demás observaciones conservan densidades positivas por la primera componente. Por consiguiente, $\ell\to+\infty$. Un incremento de verosimilitud puede significar colapso, no descubrimiento de una población.

Para prevenirlo se puede imponer un suelo de autovalores, reducir la estructura de covarianza, añadir penalización o utilizar priors adecuados. `reg_covar` de sklearn agrega un término diagonal no negativo en el cálculo de covarianza. Es una estabilización numérica y modifica el estimador; no es automáticamente el paso M exacto de un MAP específico ni un certificado de monotonía del objetivo sin penalizar. El ejemplo de EM propio no añade regularización porque los datos de esa práctica son bien condicionados. En problemas reales se deben controlar las ocupaciones efectivas, los menores autovalores y las soluciones de reinicios. Un mínimo autovalor debe relacionarse con la resolución física si las variables están escaladas.

**Ejemplo 11.** En una dimensión, si una componente estrecha domina en una observación, reducir su desviación estándar por un factor diez incrementa aproximadamente su contribución a $\ell$ en $\log 10$. Repetir el proceso aumenta el ajuste sin aprender una distribución útil. El laboratorio C ilustra este mecanismo manteniendo otra componente ancha que garantiza densidad no nula para las demás observaciones.

![Crecimiento de la verosimilitud cuando una componente colapsa](figuras/05-colapso.png)

## 14. Selección del número de componentes: AIC y BIC

El log-likelihood en entrenamiento favorece modelos flexibles. Los criterios de información penalizan el número de parámetros libres $q$:

$$AIC=2q-2\ell(\hat\theta),\qquad BIC=q\log n-2\ell(\hat\theta).$$

Menor valor es preferible dentro de los candidatos comparados sobre las mismas observaciones y coordenadas. AIC se motiva mediante riesgo predictivo de log-verosimilitud y BIC mediante una aproximación asintótica regular a la evidencia. En mezclas hay no identificabilidad por permutación, pesos de borde y singularidades, así que las justificaciones asintóticas regulares no se trasladan automáticamente. Usamos ambos criterios como heurísticas de selección, no como pruebas del número real de fases. Para covarianza completa $q=K-1+Kd+K d(d+1)/2$; para compartida, reemplazamos el último término por $d(d+1)/2$; para diagonal por $Kd$; para esférica por $K$. Estos conteos corresponden al modelo sin restricciones adicionales.

**Ejemplo 12.** Con $d=2$, $K=3$, covarianza completa, $q=2+6+9=17$. Para $n=200$, $\ell=-520$, AIC=1074 y BIC≈1130.0714. Si una componente adicional agrega seis parámetros y mejora $\ell$ en 10, AIC disminuye 8, mientras BIC aumenta $6\log200-20\approx11.7899$. Los criterios pueden discrepar sin que ninguno esté mal calculado. Si los datos son ventanas dependientes, usar su número como $n$ independiente puede sobrestimar la información; el criterio debe considerarse con cautela y complementarse con validación agrupada.

![AIC, BIC y densidad en observaciones reservadas](figuras/06-criterios.png)

En D se utilizan 780 observaciones de entrenamiento y 420 reservadas. Los dos criterios prefieren K=3 entre uno y siete candidatos de covarianza completa. AIC vale 5029.934 y BIC 5109.142 para tres componentes. Con cuatro, BIC sube a 5147.658. La log-densidad media de prueba para tres componentes es −3.18028. El ARI externo es uno. Este resultado se explica por la fuerte separación de las poblaciones simuladas; no es una garantía general de recuperación del número de mecanismos.

## 15. Identificabilidad, evaluación y permutación de etiquetas

Intercambiar los nombres de dos componentes no modifica $p(x)$. Comparar el número de etiqueta sin alinear las componentes produce métricas engañosas. El ARI (clase 31) es invariante a las permutaciones y sirve si conocemos etiquetas externas para un análisis posterior. No deben emplearse para seleccionar hiperparámetros si queremos evaluar descubrimiento no supervisado. Evaluamos densidad fuera de muestra mediante la media de $\log p(x_i)$, que es una regla de puntuación propia para distribuciones predictivas bajo condiciones de integrabilidad. Una densidad mayor en prueba indica mejor rendimiento según esa métrica, no mejor clasificación necesariamente.

**Ejemplo 13.** Las particiones $(0,0,1,1)$ y $(1,1,0,0)$ poseen ARI igual a uno aunque la exactitud numérica directa sea cero. Dos mezclas con parámetros permutados son exactamente la misma densidad. Para comparar medias o covarianzas entre reinicios, alinea componentes mediante una correspondencia adecuada o informa cantidades invariantes. Si dos componentes son casi idénticas, una alineación puede ser ambigua y no debe interpretarse como evidencia física.

## 16. Ambigüedad frente a rareza y eventos acústicos

La entropía de las responsabilidades $H_i=-\sum_k r_{ik}\log r_{ik}$ mide ambigüedad relativa entre las componentes. Para $K$ categorías está entre cero y $\log K$. Una observación alejada de todas las poblaciones puede tener posterior cercano a uno si una densidad es muy pequeña pero las otras son todavía menores. Por ello deben examinarse separadamente la log-densidad marginal y la entropía posterior. Una puntuación de rareza debe calibrarse con datos representativos de referencia, considerando error de medición y distribución de las señales; una densidad baja no es por sí sola evidencia de fallo o fenómeno anómalo.

**Ejemplo 14.** Si las contribuciones ponderadas son $10^{-30}$ y $10^{-35}$, el posterior de la primera vale aproximadamente 0.99999, pero la densidad total es apenas $1.00001\times10^{-30}$ en las unidades apropiadas. Si otro evento tiene aportes 0.1 y 0.1, su posterior es $(0.5,0.5)$ con mayor entropía y densidad 0.2. Un clasificador que rechaza solo observaciones ambiguas podría aceptar el evento extremadamente raro con confianza alta. La práctica E simula frecuencias en kHz y amplitudes en mV y reproduce la diferencia. No utiliza registros reales de plantas.

![Entropía de responsabilidades frente a log densidad de eventos simulados](figuras/07-acustica.png)

El punto de prueba artificial (80 kHz, 65 mV) obtiene responsabilidad máxima 0.99935555 y log-densidad −146.13217 en coordenadas estandarizadas. Por contraste, el punto (30 kHz, 12 mV) tiene log-densidad −1.19535. Ambos reciben una asignación aparentemente segura, pero el primero está muy lejos del soporte típico aprendido. El diagnóstico de rareza puede ayudar a detectar cambios de ganancia o ruido, pero debe contrastarse con la forma de onda y el contexto instrumental.

## 17. Unidades físicas, dependencia y generalización

Al estandarizar con $u=D^{-1}(x-m)$, donde $D$ es diagonal positiva, la densidad original cumple $p_X(x)=p_U(u)/|D|$. La log-densidad original es $\log p_U(u)-\log|D|$. Aunque las responsabilidades se conservan si todas las componentes se transforman exactamente de manera coherente, las log-densidades cambian con las coordenadas. Para comparar modelos con escaladores distintos hay que recuperar una misma unidad de referencia. Una covarianza completa permite transformaciones afines invertibles si se transforman parámetros y no hay restricciones incompatibles; inicialización, regularización y optimización pueden romper esa equivalencia en la práctica.

**Ejemplo 15.** Si frecuencia se expresa en Hz en lugar de kHz, la transformación multiplica esa coordenada por 1000. La densidad respecto a Hz y la misma unidad de amplitud se divide por 1000, y su logaritmo disminuye en $\log1000\approx6.907755$. El posterior relativo no cambia. No compares directamente dos puntuaciones de densidad en unidades diferentes.

En mediciones acústicas sucesivas de una misma planta, un GMM puede representar una huella individual en lugar de un estado de estrés. Una división aleatoria por ventanas puede colocar casi todas las unidades tanto en entrenamiento como en prueba. La verosimilitud fuera de muestra parecerá buena aunque el modelo no generalice a plantas nuevas. Define unidades independientes, reserva grupos completos con `GroupShuffleSplit`, ajusta preprocesamiento y GMM solo en entrenamiento y conserva un conjunto de prueba externo. Si quieres analizar cambios de estado a través del tiempo, un GMM i.i.d. no modela transiciones ni duración: un modelo de Markov oculto sería una extensión natural.

![Densidad de prueba por ventanas frente a unidades reservadas](figuras/08-grupos.png)

En F se obtienen log-densidades medias en coordenadas originales de −2.09441 al reservar ventanas y −74.09731 al reservar unidades completas. Los dos ajustes usan el mismo número de componentes pero diferentes muestras y escaladores. La corrección jacobiana permite comparar las puntuaciones en las mismas coordenadas; la caída no se debe únicamente a unidades de escala. Los ARI con tratamientos aleatorios son bajos en ambos casos. No se debe concluir que el tratamiento cause agrupamiento a partir del rendimiento sobre ventanas.

Un protocolo de análisis debe declarar antes de entrenar si el objetivo es reconstruir la densidad de unidades conocidas o predecir observaciones de unidades nuevas. Para estimar incertidumbre de la puntuación agregada, considera remuestrear unidades enteras y no ventanas aisladas. Si se usa el modelo como detector de anomalías, selecciona el umbral con unidades de validación representativas y reporta por separado cuántas observaciones y cuántas unidades fueron rechazadas.

## 18. Laboratorios y proyecto integrador

Prácticas: A, mezcla y responsabilidades; B, EM desde cero; C, tipos de covarianza y singularidad; D, selección de componentes; E, señales acústicas sintéticas y rareza; F, evaluación por unidades independientes. Cada práctica usa semilla reproducible y operaciones numéricas verificadas. Para reproducir ejecuta [laboratorio](laboratorio.ipynb); vuelve a generar datos con otra semilla y compara los resultados, sin ajustar tu modelo según el conjunto de prueba. Comprueba la forma de los arrays antes de cada multiplicación y las unidades de la densidad.

**Ejemplo 16.** Proyecto guiado: construye un generador con tres poblaciones gaussianas de dos sensores y un grupo de pulsos espurios uniformes. Reserva al menos seis unidades experimentales completas antes de ajustar. En entrenamiento compara K entre 1 y 6 y dos estructuras de covarianza, usa reinicios y regularización positiva; selecciona por BIC y verifica sensibilidad mediante log-densidad de validación agrupada. Congela el modelo, calcula log-densidad y entropía de posterior de las unidades reservadas, y compara con etiquetas simuladas solo al final. No fuerces la interpretación de la componente que captura pulsos espurios como una fase física. Presenta un gráfico de responsabilidades, una tabla de criterios y una discusión de unidades y dependencia. La rúbrica se incluye en la evaluación.

## 19. Formulario y errores frecuentes

- Densidad: suma ponderada de normales; posterior: aportes normalizados por esa suma.
- Paso E: $r_{ik}=\operatorname{softmax}_k(a_{ik})$. Paso M: $N_k=\sum_i r_{ik}$, $\pi_k=N_k/n$, media y covarianza ponderadas.
- Monotonía: válida para EM exacto o mejora de la cota con el posterior antiguo fijo, no para cualquier modificación heurística.
- Covarianza: usa Cholesky y logsumexp, evita invertir matrices y productos de probabilidades pequeñas.
- Selección: AIC/BIC menor es mejor para mismos datos y unidades; densidad de prueba mayor es mejor bajo esa métrica.
- Error común: llamar posterior de parámetros a las responsabilidades; son posteriores de variables latentes con parámetros estimados fijos. La inferencia bayesiana completa integra también la incertidumbre paramétrica.
- Error común: equiparar componente, modo y fase; no son sinónimos. El modelo puede tener más componentes que modos o aproximar una sola población asimétrica con varias gaussianas.
- Error común: interpretar convergencia como optimalidad global o tomar una componente casi singular como nueva población. Revisa autovalores, ocupación y estabilidad entre reinicios.

## 20. Cierre y autoevaluación

Explica sin código por qué el paso E hace ajustada la cota y el paso M la eleva. Deduce el conteo de parámetros de una mezcla diagonal y razona cuándo es suficiente. Distingue una observación de alta entropía posterior de otra con densidad extremadamente baja. Justifica por qué una mezcla entrenada con registros de una planta puede no generalizar a otra. Si puedes responder estos puntos, completa los diez ejercicios y la evaluación; registra tu nota únicamente después de resolverla.

La siguiente clase será **PCA y reducción de dimensionalidad**, recuperando las descomposiciones espectrales y SVD del Módulo I para estudiar representaciones de datos, varianza explicada, reconstrucción y pérdida de información. Posteriormente cerraremos el módulo con evaluación y selección de modelos.
