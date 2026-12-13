# Clase 29 — Bagging y Random Forest

Módulo II · Unidad 9: Árboles y ensambles. Tiempo orientativo: 12–14 horas. Requisitos: clases 15 (covarianza), 16 (ley de grandes números), 18 (remuestreo y contrastes), 22 (validación), 28 (CART). Trabaja primero la teoría, reproduce el [laboratorio](laboratorio.ipynb), resuelve los [ejercicios](ejercicios.ipynb) sin mirar las [soluciones](soluciones.ipynb) y realiza la [evaluación](evaluacion.md). Las figuras son resultados del laboratorio con semillas fijas; los datos son sintéticos.

## 0. Objetivos y ruta de aprendizaje

Al terminar podrás deducir la varianza de un promedio correlacionado, construir un conjunto de árboles con bootstrap, explicar la aleatorización por nodo, programar las predicciones fuera de bolsa y distinguir importancia predictiva de causalidad. También podrás identificar cuándo OOB no representa el objetivo científico, seleccionar hiperparámetros sin consultar la prueba y evaluar un bosque para regresión y clasificación. No se trata de memorizar nombres de librerías: el objetivo es entender qué aleatoriedad se integra, qué incertidumbre permanece y qué hipótesis justifican las métricas. Reserva tres horas para deducciones, cuatro para experimentar, tres para ejercicios, dos para el proyecto y hasta dos para evaluación y corrección.

## 1. Por qué combinar árboles

En la clase anterior comprobamos que una pequeña perturbación de una muestra puede cambiar el umbral del nodo raíz, y con ello todas las divisiones descendientes. Este comportamiento es consecuencia de elegir un máximo discreto entre ganancias competidoras. Si dos divisiones presentan mejoras parecidas, el ruido de medición puede invertir su orden. Cada árbol individual resulta interpretable como reglas, pero puede ser un estimador inestable. En lugar de intentar encontrar el árbol único correcto, Bagging aproxima un promedio sobre árboles entrenados con perturbaciones de los datos. Random Forest añade perturbaciones de las características candidatas en cada nodo. Ambas técnicas son ensambles homogéneos: todos los miembros pertenecen a una misma familia. No son Boosting, donde el modelo siguiente depende de los errores del conjunto construido hasta entonces.

Supongamos que deseamos predecir una magnitud física continua $Y=f_*(X)+\varepsilon$, con $E(\varepsilon\mid X)=0$. La predicción de un árbol $T(x;D,\Theta)$ depende de la muestra $D$ y de su aleatoriedad $\Theta$. Promediamos $B$ árboles:

$$\hat f_B(x)=\frac1B\sum_{b=1}^B T(x;D,\Theta_b).$$

Aumentar $B$ reduce la fluctuación de este promedio respecto a las semillas. No aumenta el número de experimentos físicos independientes. La incertidumbre inducida por disponer de pocas mediciones permanece.

**Ejemplo 1.** Tres árboles predicen 19, 21 y 20 N/m para una constante elástica. El promedio es 20 N/m. Si todos tuvieran un sesgo sistemático de +2 N/m, promediar no eliminaría ese sesgo. Un ensamble no sustituye una calibración metrológica.

## 2. Bootstrap no paramétrico

Sea $D=(z_1,\ldots,z_n)$ una muestra de unidades independientes. La distribución empírica asigna masa $1/n$ a cada índice. Una muestra bootstrap $D_b^*$ consiste en $n$ extracciones independientes con reemplazo de dicha distribución. Un mismo índice puede aparecer varias veces y otro no aparecer. El vector de multiplicidades $M=(M_1,\ldots,M_n)$ satisface

$$M\sim\operatorname{Multinomial}(n;1/n,\ldots,1/n),\quad \sum_i M_i=n.$$

Cada $M_i$ tiene distribución binomial con media 1 y varianza $1-1/n$. Dos multiplicidades distintas presentan covarianza $-1/n$: aunque las extracciones son independientes, sus conteos no lo son, pues suman un total fijo. Entrenar un CART sobre la muestra repetida equivale, matemáticamente, a minimizar sus criterios ponderando cada fila por su multiplicidad. Algunas restricciones de implementación basadas en número de filas pueden diferir de las basadas en pesos, así que no supongas equivalencia exacta de todas las opciones de software.

**Ejemplo 2.** Para cinco observaciones, una extracción posible de índices es $(2,2,4,1,4)$. Sus multiplicidades, en orden 1 a 5, son $(1,2,0,2,0)$. Las observaciones 3 y 5 no participaron en este árbol. No se deben borrar definitivamente: servirán para validar ese miembro.

## 3. Probabilidad de quedar fuera de bolsa

Un índice fijo tiene probabilidad $1-1/n$ de no aparecer en una extracción. Como se extrae $n$ veces,

$$q_n=P(M_i=0)=(1-1/n)^n\longrightarrow e^{-1}\approx0.367879.$$

El número $U$ de índices distintos incluidos puede expresarse como suma de indicadores $U=\sum_i\mathbf1_{M_i>0}$. La linealidad de esperanza da $E(U)=n(1-q_n)$ sin requerir independencia de los indicadores. La proporción esperada de filas distintas se acerca a 63.2 %. Esto no significa que cada árbol use exactamente 63.2 % ni que el resto se elija mediante una partición fija. Si se extraen $m$ filas en lugar de $n$, la probabilidad de exclusión es $(1-1/n)^m$. El muestreo sin reemplazo de $m$ filas produciría $1-m/n$, una fórmula distinta. Con $B$ bootstraps independientes, el número de árboles OOB de una fila sigue una binomial $(B,q_n)$ condicionalmente a los índices de entrenamiento. La probabilidad de no disponer de ningún árbol OOB es $(1-q_n)^B$.

**Ejemplo 3.** Con $n=100$, $q_n=0.366032$. Esperamos 63.397 índices diferentes y 36.603 ausentes. Con 100 árboles cada fila recibe en promedio 36.603 predicciones OOB. Con solo cinco árboles, la probabilidad de no recibir ninguna es aproximadamente 0.1024. Por ello hay que contar las predicciones disponibles antes de informar un error.

![Frecuencia empírica de exclusión y cobertura bootstrap](figuras/01-bootstrap.png)

La figura contrasta la fórmula exacta con una simulación. El error de Monte Carlo disminuye al aumentar las repeticiones; no es una modificación de la probabilidad teórica.

## 4. Algoritmo Bagging y agregación

Para $b=1,\ldots,B$, genera un vector de índices con reemplazo, entrena un árbol con todas las características candidatas y conserva el árbol y sus índices OOB. En regresión predice el promedio de las salidas de los árboles. En clasificación se puede usar voto duro (la clase más frecuente) o voto suave (promedio de probabilidades de las hojas, seguido de argmax). Los dos procedimientos no son equivalentes. En Scikit-learn RandomForestClassifier emplea el promedio de probabilidades de los árboles, no necesariamente el voto duro descrito en el algoritmo clásico. La implementación didáctica del laboratorio usa voto suave. Conviene fijar el conjunto y orden de clases global; si una muestra bootstrap pierde una clase rara, debe asignarse una columna de ceros a esa clase al alinear probabilidades.

**Ejemplo 4.** Tres árboles estiman probabilidades de clase 1 de 0.51, 0.51 y 0.01. El voto duro asigna clase 1 por mayoría 2 contra 1, pero el promedio es 0.3433 y el voto suave asigna clase 0 con umbral 0.5. La fracción de votos no constituye por sí sola una estimación calibrada de probabilidad.

La convexidad ofrece una justificación complementaria. Para valores $t_b$ y una respuesta fija $y$, por Jensen,

$$(y-\bar t)^2\leq B^{-1}\sum_b(y-t_b)^2.$$

De hecho la diferencia es exactamente $B^{-1}\sum_b(t_b-\bar t)^2$. Esta desigualdad compara el conjunto con la media del error de sus miembros sobre el mismo dato; no garantiza superar al mejor árbol ni al modelo físico. Para entropía cruzada también es válida la desigualdad de Jensen en la probabilidad asignada a la clase observada, siempre que sea positiva; en los extremos se interpreta por límite.

## 5. Deducción de la reducción de varianza

Fija una entrada $x$ y considera árboles $T_b$ aleatorios bajo repetición del proceso de muestreo y entrenamiento. Supongamos iguales varianzas $\sigma_T^2$ y covarianza común $\rho\sigma_T^2$ para cualquier par distinto. A partir de la fórmula general de covarianza de la clase 15:

$$\begin{aligned}\operatorname{Var}(\hat f_B)&=\frac1{B^2}\sum_{b,c}\operatorname{Cov}(T_b,T_c)\\&=\frac1{B^2}[B\sigma_T^2+B(B-1)\rho\sigma_T^2]\\&=\sigma_T^2\left[\rho+\frac{1-\rho}{B}\right].\end{aligned}$$

La fórmula no requiere normalidad. Requiere el supuesto de varianza y correlación comunes; si son diferentes se debe usar la matriz de covarianzas completa. Para árboles independientes $\rho=0$ aparece $\sigma_T^2/B$. Si todos son idénticos $\rho=1$ y la varianza no cambia. Para $0<\rho<1$ permanece un suelo de varianza $\rho\sigma_T^2$. En general, una matriz equicorrelacionada de dimensión $B$ es positiva semidefinida cuando $-1/(B-1)\le\rho\le1$. Para una secuencia intercambiable infinita no se admite una correlación negativa fija; no extrapoles esa fórmula más allá de su dominio.

**Ejemplo 5.** Para varianza 4, $\rho=0.25$ y $B=100$, la varianza del promedio es $4(0.25+0.75/100)=1.03$, no 0.04. Reducir $\rho$ a 0.1 manteniendo la varianza individual fija reduce el resultado a 0.436. No basta con aumentar el número de árboles: su diversidad debe aportar información útil.

![Varianza de un promedio y límite de correlación](figuras/02-varianza.png)

## 6. La aleatoriedad del conjunto y la de los datos

La correlación anterior no se obtiene calculando una correlación entre dos vectores de predicciones a lo largo de un conjunto de entradas de un único bosque. Esa operación mezcla el cambio de la señal física con el error de los estimadores. El análisis teórico fija $x$ y repite la adquisición de $D$ y la generación de árboles. Escribe $m_D=E_\Theta[T(x;D,\Theta)\mid D]$ y $v_D=\operatorname{Var}_\Theta(T\mid D)$. Si las semillas son independientes condicionalmente a $D$, la ley de varianza total da

$$\operatorname{Var}_{D,\Theta}(\hat f_B)=\operatorname{Var}_D(m_D)+\frac1B E_D(v_D).$$

La covarianza incondicional entre dos miembros es $\operatorname{Var}_D(m_D)$ por la ley de covarianza total. Así se obtiene la interpretación del suelo de varianza de ESL §15.4. El promedio convergente $m_D$ sigue siendo aleatorio entre distintos experimentos. Esta separación es importante cuando se evalúan barras de error: dispersión de árboles, error estándar de Monte Carlo e incertidumbre de un futuro dato son magnitudes diferentes. La desviación entre árboles no proporciona automáticamente un intervalo predictivo del 95 %.

**Ejemplo 6.** Si $\operatorname{Var}_D(m_D)=0.16$ y $E_D(v_D)=0.64$, un bosque de 16 árboles tiene varianza total 0.20. Al usar 64 árboles baja a 0.17. La contribución debida a la muestra no cambia. Para reducirla se necesita mejorar la adquisición, el estimador o ambos.

## 7. Random Forest: aleatorización por nodo

Bagging permite que un predictor muy dominante aparezca en casi todos los nodos raíz. Los árboles terminan pareciéndose, a pesar de los bootstraps. Un bosque aleatorio selecciona $m$ de las $p$ características al azar en cada nodo y busca la mejor división entre ellas. El subconjunto se redibuja en nodos descendientes; no equivale a seleccionar una única lista fija de variables por árbol. La probabilidad de incluir una característica concreta es $m/p$ si se muestrea uniformemente sin reemplazo. Para $r$ características informativas, la probabilidad de que al menos una esté disponible es

$$1-\frac{\binom{p-r}{m}}{\binom{p}{m}},$$

tomando el numerador como cero si $m>p-r$. Reducir $m$ puede reducir correlación pero aumentar el sesgo o la varianza individual al ocultar información relevante. Por eso el rendimiento debe medirse. Cuando $m=p$, el procedimiento recupera el Bagging de CART (salvo diferencias de implementación y desempates).

**Ejemplo 7.** Para $p=10,r=2,m=3$, la probabilidad de ofrecer una variable informativa es $1-56/120=0.53333$. Con $m=1$ es solo 0.2. Si ambas variables contienen información complementaria, una elección demasiado pequeña puede impedir cortes útiles. No hay un valor universalmente óptimo de $m$.

## 8. Fronteras y superficies de predicción

Cada árbol representa una función constante a trozos sobre regiones rectangulares. El promedio de muchos árboles es constante sobre el refinamiento común de las regiones, potencialmente mucho más fino. Una frontera puede parecer suave cuando se visualiza con resolución limitada, pero no se ha convertido en una función diferenciable. Las interacciones se representan por caminos que condicionan una variable a las divisiones anteriores. Un modelo puede aproximar una frontera radial sin añadir explícitamente $x_1^2+x_2^2$, aunque necesita suficientes regiones para hacerlo. En un conjunto finito, hay regiones no observadas; la salida allí deriva de las hojas alcanzadas, no de una ley extrapolada.

![Fronteras comparadas del árbol, Bagging y Random Forest](figuras/03-fronteras.png)

**Ejemplo 8.** Supón que tres árboles tienen umbrales en 0.9, 1.0 y 1.1 para una magnitud de transición. El voto suave con hojas puras produce escalones de 0, 1/3, 2/3 y 1 al recorrer la entrada. La transición agregada es menos abrupta que cada árbol, pero sus escalones siguen siendo discretos. En física, una transición real puede requerir una forma funcional continua o una discontinuidad con justificación experimental.

## 9. Predicciones Out-of-Bag

Para cada fila $i$ define $\mathcal B_i=\{b:M_{ib}=0\}$. La predicción OOB se forma solo con esos miembros:

$$\hat f_{-i}^{OOB}(x_i)=\frac{\sum_{b\in\mathcal B_i}T_b(x_i)}{|\mathcal B_i|}.$$

En clasificación se promedian las probabilidades alineadas por clase. Calcula la pérdida únicamente sobre filas con al menos una predicción. Un error OOB no es el error de entrenamiento del bosque completo; es una aproximación interna de generalización a observaciones intercambiables. Cada fila utiliza una colección diferente de árboles, y el número de árboles disponibles es menor que $B$. No es una validación independiente después de seleccionar repetidamente hiperparámetros con OOB. Reserva un conjunto de prueba final y utiliza OOB como diagnóstico o criterio de selección dentro del entrenamiento. Si los datos tienen estructuras de grupos, ventanas superpuestas o dependencia temporal, excluir una fila no evita incluir observaciones correlacionadas.

**Ejemplo 9.** Una observación de clase 1 queda fuera de los árboles 2, 5 y 8; sus probabilidades son 0.4, 0.7 y 0.9. La probabilidad OOB es $2/3$, su pérdida logarítmica $-\ln(2/3)=0.4055$. No deben incluirse los otros cinco árboles aunque su predicción parezca mejor.

![Evolución del error OOB y prueba frente al número de árboles](figuras/04-oob.png)

## 10. Selección de hiperparámetros

El número `n_estimators` controla el error de Monte Carlo y el tiempo/memoria. El aumento suele estabilizar el rendimiento de un bosque con los demás parámetros fijos; no impide sobreajuste a datos filtrados ni corrige un objetivo mal definido. `max_features` controla el número de variables candidatas por nodo. `max_depth`, `min_samples_leaf` y `min_samples_split` controlan la resolución local. Una hoja muy pequeña puede asignar probabilidad extrema a una observación aislada; aumentar el mínimo de hoja suaviza las estimaciones. `bootstrap` permite activar el muestreo con reemplazo; OOB requiere que esté activado. `max_samples` modifica el número de extracciones por árbol. `class_weight` altera el criterio de entrenamiento para enfatizar clases, pero puede cambiar la interpretación de las probabilidades.

**Ejemplo 10.** Si hay 16 características, `max_features='sqrt'` utiliza cuatro candidatas en cada división en un caso habitual de clasificación. Usar `max_features=1.0` permite todas. El valor predeterminado depende del estimador y versión de biblioteca; para una práctica reproducible especifica explícitamente estos argumentos. La validación debe comparar combinaciones de $m$ y tamaño mínimo de hoja y no solamente aumentar $B$.

![Selección de hiperparámetros exclusivamente con datos de desarrollo](figuras/05-validacion.png)

## 11. Regresión, ruido y extrapolación

En regresión CART con pérdida cuadrática, cada hoja produce la media de los valores de entrenamiento que llegan a ella. Para un bosque de árboles con pesos no negativos, cada predicción puede escribirse como $\sum_i a_i(x)y_i$, con $a_i(x)\ge0$ y $\sum_i a_i(x)=1$. Para un árbol, $a_i(x)$ es su multiplicidad dividida por el número de extracciones de la hoja, o cero si no pertenece a ella. Promediar los árboles conserva esas propiedades. Se deduce

$$\min_i y_i\leq\hat f_B(x)\leq\max_i y_i.$$

Esto es una restricción matemática para las medias de hojas, no una garantía de predicciones físicamente correctas. Una ley de crecimiento puede salir de ese intervalo en una nueva región experimental. Random Forest no aprende automáticamente condiciones de frontera ni conservación de energía. Si se dispone de una ley física aproximada, se puede aprender el residuo respecto a ella, con validación independiente. La predicción final será la ley más la corrección; la corrección queda limitada por los residuos observados, no por los valores originales de la magnitud.

**Ejemplo 11.** Para una ley $F=20x+0.3$ entrenada hasta $x=0.2$ m, la fuerza verdadera a $0.35$ m es 7.3 N. Si el máximo observado en entrenamiento es 4.5 N, el bosque tendrá un error de al menos 2.8 N allí. El promedio de más árboles no soluciona esta limitación. Ajustar una ley de Hooke o aprender una corrección sobre ella sería físicamente más razonable si el régimen elástico continúa.

![Regresión y extrapolación de una ley física](figuras/06-regresion.png)

## 12. Probabilidades, calibración y decisión

El promedio de proporciones de hojas es un vector de números no negativos que suma uno. Esto permite utilizar log-loss y Brier, no implica calibración. Una probabilidad calibrada de 0.8 debería corresponder aproximadamente a 80 % de positivos entre casos con pronóstico similar, bajo la población de aplicación. El desequilibrio de clases afecta la exactitud; usa también exactitud balanceada, sensibilidad, especificidad, precisión, AUC cuando sea pertinente, y registra prevalencia. Seleccionar el umbral para minimizar costos es una decisión distinta de entrenar el bosque. Con costos de falso positivo $C_{FP}$ y falso negativo $C_{FN}$ y probabilidad calibrada $p$, se elige positivo cuando $p>C_{FP}/(C_{FP}+C_{FN})$ (costos de acierto cero). La calibración debe ajustarse con predicciones no usadas para entrenar el modelo base, por ejemplo folds agrupados. No calibrar sobre la prueba final.

**Ejemplo 12.** Si perder una señal física relevante cuesta cinco veces más que una falsa alarma, el umbral óptimo teórico es $1/6$ bajo los supuestos anteriores. Una salida de 0.3 activaría el detector aun cuando la clase negativa sea más probable. Si la probabilidad no está calibrada, se debe validar empíricamente el umbral.

## 13. Importancia por disminución de impureza (MDI)

Sea $N_t$ la masa de entrenamiento del nodo y $I_t$ su impureza. Una división aporta $\Delta_t=(N_tI_t-N_LI_L-N_RI_R)/N_{raíz}$. La importancia de la característica $j$ suma estas contribuciones sobre nodos que la utilizan, y luego agrega los árboles; las bibliotecas suelen normalizar las importancias. Al telescopar la suma sobre el árbol, se obtiene la reducción total entre raíz y hojas. MDI favorece variables con muchos umbrales posibles, porque la búsqueda del máximo sobre muchos candidatos puede capturar ruido. También reparte o concentra importancia entre predictores correlacionados según los desempates y la aleatorización. No es una estimación causal ni tiene unidades de efecto físico.

**Ejemplo 13.** Un nodo raíz de 100 muestras tiene Gini 0.5. Dos hijos de 50 tienen Gini 0.18 y 0.32. La reducción es 0.25. Si un sensor se utilizó en ese nodo, se le atribuye esa reducción, independientemente de si una variable oculta es la causa física de la señal. Una variable de identificación puede ser muy importante para memorizar una muestra sin utilidad fuera de ella.

## 14. Importancia por permutación y características redundantes

Con un modelo fijo y un conjunto de evaluación independiente, calcula una pérdida $L_0$. Permuta aleatoriamente los valores de la característica $j$ entre observaciones, conserva las demás columnas y recalcula $L_j$. La diferencia $L_j-L_0$ mide el daño predictivo al romper esa relación. Para una métrica en que mayor es mejor, invierte el signo. Repite varias permutaciones para medir variabilidad numérica. La versión OOB clásica usa el subconjunto OOB de cada árbol; una versión moderna evalúa el conjunto completo sobre validación o prueba. No son exactamente la misma cantidad. Variables redundantes pueden sustituirse entre sí y mostrar importancia individual pequeña; permutar un bloque permite evaluar la dependencia conjunta. La permutación marginal también puede fabricar combinaciones fuera de la distribución física, por lo que debe interpretarse con cautela. En grupos, la unidad de permutación debe corresponder a la hipótesis y al diseño.

**Ejemplo 14.** Dos canales casi idénticos codifican la misma frecuencia. El bosque usa ambos. La exactitud balanceada baja de 0.90 a 0.88 al permutar A y a 0.87 al permutar B, pero a 0.51 al permutar ambos conjuntamente. La suma de importancias individuales no mide la contribución colectiva. La diferencia conjunta de 0.39 no prueba causalidad: mide dependencia del modelo en esa evaluación.

![Importancia MDI y permutación en sensores redundantes](figuras/07-importancia.png)

## 15. Evaluación científica y unidades experimentales

En un experimento de acústica vegetal, una planta puede aportar múltiples ventanas de un mismo registro. Un bosque entrenado con ventanas aleatorias aprende características estables de cada planta, sensor o sesión, incluso cuando no guardan relación con el tratamiento. OOB por filas padece el mismo problema: dejar una ventana fuera mientras sus vecinas participan en entrenamiento no representa predecir una planta nueva. Define primero el objetivo: nueva ventana de una planta conocida, nueva planta, nuevo día o nuevo lugar. Cada objetivo induce una partición diferente. Usa `GroupKFold` o `StratifiedGroupKFold` para unidades experimentales independientes si corresponde; para series temporales, separa bloques cronológicos y considera ventanas superpuestas. La estratificación no sustituye el agrupamiento. Para generalización a nuevas plantas, ninguna planta de prueba puede aparecer en entrenamiento ni en la selección de hiperparámetros. Si se pretende un bootstrap por grupos, muestrea grupos completos con reemplazo y define OOB por grupo; decide si el objetivo pondera plantas por igual o ventanas por igual.

**Ejemplo 15.** Con 40 plantas y 20 ventanas por planta existen 800 filas pero solo 40 unidades independientes si el tratamiento se asignó a planta y las plantas son independientes. Un OOB por fila puede excluir unas 294 ventanas en un árbol, pero casi todas las plantas seguirán representadas. La probabilidad de excluir las 20 ventanas de una planta en 800 extracciones es $(1-20/800)^{800}\approx1.59\times10^{-9}$. Este diseño hace inadecuado OOB ordinario para validar nuevas plantas.

![Comparación de OOB por filas y validación por unidades](figuras/08-grupos.png)

## 16. Implementación y costo computacional

El laboratorio construye un bosque didáctico con `DecisionTreeClassifier`, un generador NumPy para los índices y acumuladores de probabilidades OOB. Conserva los índices y alinea clases. Verifica que el promedio de probabilidades suma uno y que ningún árbol contribuye a una fila incluida en su bootstrap. Después compara con `RandomForestClassifier` y `RandomForestRegressor`. La comparación es de rendimiento y principios, no igualdad exacta de coeficientes o árboles, porque difieren las secuencias de aleatoriedad. Se fijan semillas para reproducibilidad. Las semillas no son parámetros que deban seleccionarse por rendimiento de prueba.

El costo depende del número de árboles, cantidad de muestras, características candidatas y forma del árbol. Para un árbol aproximadamente balanceado, con búsqueda de umbrales eficiente, se suele expresar un costo aproximado $O(mn\log n)$ bajo supuestos específicos sobre ordenamiento y reutilización. No es un límite universal para todos los algoritmos de construcción. Un árbol muy desequilibrado puede ser más costoso. La predicción de un bosque visita un camino por árbol: el costo por consulta es proporcional a la suma de profundidades visitadas. Almacenar $B$ árboles exige espacio proporcional a su número total de nodos. Como los árboles se construyen de manera independiente condicionalmente a los datos, se pueden entrenar en paralelo; el ancho de banda de memoria y la sobrecarga limitan la aceleración. No paralelices simultáneamente todos los niveles de validación sin controlar los recursos.

**Ejemplo 16.** Con 200 árboles y profundidad media visitada 12 se realizan aproximadamente 2400 decisiones binarias por consulta. Si se requieren 1000 consultas por segundo, se necesitan unos 2.4 millones de comparaciones por segundo, además de gestión de memoria y software. Esto no es una medida de latencia real: debe cronometrarse el sistema de destino.

## 17. Límites y conexión con otros ensambles

Bagging disminuye la inestabilidad de estimadores a través de remuestreo y promedio. Random Forest combina esa estrategia con selección de características por nodo. Extra Trees añade umbrales aleatorios, produciendo diversidad adicional, con variantes que no usan bootstrap. Boosting construye modelos secuencialmente para corregir errores o gradientes de pérdida; lo estudiaremos en la siguiente clase. No hay un método dominante para todos los problemas. Un bosque puede funcionar muy bien en tablas con interacciones y escalas distintas; un modelo lineal puede ser superior para una ley física bien especificada. La importancia no mide incertidumbre causal, OOB no sustituye una prueba externa y el promedio de árboles no es una posterior bayesiana. Si se necesitan intervalos predictivos, utiliza un método diseñado y evaluado para cobertura (por ejemplo regresión de cuantiles o predicción conforme bajo sus supuestos). Nunca presentes la dispersión de miembros como intervalo de confianza sin justificar su validez.

## 18. Laboratorios y proyecto integrador

A: estima exclusión bootstrap para varios tamaños y verifica multiplicidades. B: simula promedios equicorrelacionados y compara con la identidad de varianza. C: implementa el bosque y las predicciones OOB; compara fronteras y curvas de error. D: selecciona hiperparámetros mediante validación, mide calibración y compara con una referencia. E: ajusta una ley física y un bosque, estudia extrapolación e importancia por permutación. F: simula ventanas de plantas, contrasta OOB por filas con validación agrupada. Ejecuta las celdas en orden y modifica las semillas después de reproducir la referencia. Anota qué resultados son estables y cuáles dependen de una realización concreta.

Proyecto: diseña un clasificador de dos estados físicos con al menos 40 unidades sintéticas y una característica realmente informativa, dos redundantes y ruido. Define primero el generador y la unidad experimental. Separa 25 % de las unidades para prueba; en las restantes selecciona `max_features` y `min_samples_leaf` con validación agrupada. Compara CART, Bagging y Random Forest usando idénticos folds y una métrica principal preespecificada. Reporta matriz de confusión, Brier, importancia por permutación y limitaciones. Incluye una comparación deliberadamente incorrecta por filas, etiquetada como tal, para cuantificar el sesgo. No modifiques hiperparámetros tras consultar prueba. Guarda semillas, versiones y resultados. Rúbrica en la evaluación.

## 19. Formulario y errores frecuentes

| Concepto | Fórmula |
|---|---|
| Exclusión bootstrap | $q_n=(1-1/n)^n$ |
| Índices distintos esperados | $n(1-q_n)$ |
| Varianza equicorrelacionada | $\sigma_T^2[\rho+(1-\rho)/B]$ |
| Varianza total | $\operatorname{Var}_D(m_D)+E_D(v_D)/B$ |
| Probabilidad de candidato útil | $1-\binom{p-r}{m}/\binom{p}{m}$ |
| OOB | promedio de árboles que excluyeron la fila |
| Importancia por permutación | pérdida permutada menos pérdida original |

Errores que debes detectar: confundir extracciones con unidades distintas; usar la prueba para ajustar el bosque; correlacionar vectores de predicción y llamar a eso el $\rho$ de la teoría; ignorar filas sin OOB; usar la fracción de votos como probabilidad calibrada; seleccionar variables basándose en MDI como prueba causal; evaluar por ventanas en vez de por plantas; aumentar el número de árboles para resolver extrapolación; asumir que un buen resultado sintético demuestra eficacia clínica, agrícola o experimental real. Todos requieren distinguir el estimador, el mecanismo físico y el diseño de evaluación.

## 20. Cierre y autoevaluación

Antes de continuar, comprueba si puedes deducir las fórmulas de bootstrap y varianza sin consultar los apuntes, justificar el efecto de `max_features`, reconstruir la predicción OOB de una fila y explicar por qué la importancia por permutación no equivale a causalidad. Resuelve la evaluación sobre 20 y registra tu resultado real en progreso. La clase siguiente tratará Boosting, AdaBoost y Gradient Boosting: allí la construcción secuencial dará una función objetivo distinta del promedio de estimadores independientes. Las [referencias](referencias.md) delimitan qué contenido proviene de los textos y qué constituye una ampliación propia.
