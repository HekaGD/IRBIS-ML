# Evaluación — Clase 27

**Duración sugerida:** 90 minutos · **Puntaje:** 20. Resuelve sin consultar la clave; justifica los supuestos. Calculadora y NumPy permitidos para comprobaciones, no sustituyen la deducción. Registra por tu cuenta el resultado en el progreso del curso.

## Parte A. Álgebra y geometría (6 puntos)

1. (2 puntos) Deduce un mapa explícito para $k(x,z)=(x^Tz)^2$ en dos dimensiones. Calcula $k((2,-1),(1,3))$ de ambas maneras. Explica por qué aparece la raíz de dos.
2. (2 puntos) Determina si $K=\begin{pmatrix}1&1.5\\1.5&1\end{pmatrix}$ puede ser una Gram. Demuestra la respuesta usando una forma cuadrática o autovalores. ¿Alcanza verificar PSD en un solo conjunto para demostrar validez global?
3. (2 puntos) Deduce la distancia inducida por RBF y calcula su valor para dos puntos separados por 2 unidades con $\gamma=\ln 2/4$. ¿Qué ocurre al cambiar gamma hacia cero?

## Parte B. SVM y regularización (8 puntos)

4. (4 puntos) Sean dos puntos con etiquetas opuestas, $k(x_1,x_1)=k(x_2,x_2)=1$, $k(x_1,x_2)=0.25$ y $C=2$. Deriva el dual escalar, encuentra los multiplicadores óptimos, intercepto, norma y objetivo primal. Comprueba la factibilidad y explica cómo se usan soportes libres.
5. (2 puntos) Con una Gram de tres filas, $K=I_3$, $y=(2,-1,1)^T$, $\lambda=1$, calcula los coeficientes de Kernel Ridge y predicciones sobre entrenamiento. Explica la diferencia entre esta lambda y una penalización con pérdida promedio.
6. (2 puntos) Una SVM precomputada se entrena con 80 observaciones y recibe 12 consultas. ¿Qué forma tiene la matriz de entrenamiento y la de consulta? ¿Qué sucede si permutas solo las columnas de consulta?

## Parte C. Diseño experimental (6 puntos)

7. (3 puntos) Tienes 30 plantas, con 100 ventanas acústicas cada una, y deseas predecir una planta nueva. Describe partición exterior, validación de C y gamma y preprocesamiento sin fuga. Justifica la métrica y el papel de los grupos.
8. (3 puntos) Calcula memoria de una Gram float64 de 30000 puntos en GB y GiB; compara con un modelo primal de características explícitas. Explica por qué no se puede usar únicamente el margen para afirmar generalización física o interpretar probabilidad posterior.

## Clave razonada y rúbrica

1. Mapa $(x_1^2,\sqrt2 x_1x_2,x_2^2)$ (1 punto); producto original $2-3=-1$, cuadrado 1, producto explícito $4-12+9=1$ (0.5); factor de dos en término cruzado (0.5).
2. Autovalores 2.5 y −0.5, o forma cuadrática para $(1,-1)$ igual a −1 (1.5); un contraejemplo refuta pero un conjunto no prueba validez universal (0.5).
3. $d_k^2=2-2e^{-\gamma r^2}$ por expansión de norma (1); $k=1/2$, $d_k=1$ (0.5); tiende a cero cuando gamma tiende a cero (0.5).
4. La igualdad dual implica multiplicadores iguales a $a$. $W=2a-0.75a^2$ (1); derivada $2-1.5a=0$, $a=4/3$, dentro de caja (1); ambos soportes libres fijan $b=0$, los márgenes valen 1 (1); norma cuadrada $2a^2(1-0.25)=8/3$, holguras cero y $P=D=4/3$ (1).
5. $a=y/2=(1,-0.5,0.5)^T$, predicción $Ka=a$ (1.5); pérdida promedio cambia la penalización matricial de lambda a $n\lambda$ bajo la convención de la clase (0.5).
6. Entrenamiento 80×80, consulta 12×80 (1); columnas en orden original, una permutación inconsistente asocia similitudes a soportes incorrectos (1).
7. Test de plantas completas antes de selección (1); validación agrupada de C y gamma, escalador dentro de pipeline (1); métrica balanceada si interesa dar igual peso a ambas clases, reportar además incertidumbre por unidad y mantener test intacto (1).
8. $8(30000)^2=7.2$ GB, aproximadamente 6.706 GiB (1); una representación explícita pequeña permite evitar la Gram densa, tiempo y memoria adicionales dependen de implementación (1); margen depende de geometría y no garantiza transferencia ni es probabilidad (1).

Proyecto adicional: aplicar la rúbrica del apartado 19 de [teoría](teoria.md). Compara tu razonamiento con [soluciones](soluciones.ipynb) y repite los ejercicios que no puedas justificar.
