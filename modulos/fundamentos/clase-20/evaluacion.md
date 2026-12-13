# Evaluación — Clase 20

**Duración:** 100 minutos. **Puntaje:** 20. Meta sugerida: 14/20. Utiliza logaritmos naturales, salvo donde se soliciten bits. Justifica las hipótesis y no consultes la clave antes de terminar. Calculadora y Python permitidos para verificar, no para sustituir demostraciones.

## Problema 1. Entropía y soporte (4 puntos)

Un dispositivo emite símbolos con probabilidades p=(1/2,1/4,1/8,1/8).

1. Calcula H en bits (1 punto).
2. Demuestra $H(p)\leq\log_2 K$ mediante KL respecto a la uniforme e identifica cuándo hay igualdad (1.5 puntos).
3. Si un modelo q asigna probabilidad cero al cuarto símbolo, ¿qué valor tiene KL(p||q)? ¿Qué implicación tiene para la pérdida de un clasificador? (1.5 puntos).

## Problema 2. Comunicación y dependencia (4 puntos)

Un bit uniforme atraviesa un canal simétrico de probabilidad de error e=0.1. Después, la lectura atraviesa otro canal independiente de probabilidad de error 0.2.

1. Construye la tabla conjunta entrada/salida del primer canal y calcula su MI en bits (1.5 puntos).
2. Obtén el error equivalente y la MI tras los dos canales (1.5 puntos).
3. Justifica mediante la regla de la cadena por qué la MI no aumenta (1 punto).

## Problema 3. Pérdida de clasificación (4 puntos)

En una muestra de 100 unidades independientes hay 80 positivos. Dos modelos predicen siempre 0.8 y 0.99 de probabilidad positiva.

1. Calcula la exactitud de ambos con umbral 0.5 y la entropía cruzada empírica (1.5 puntos).
2. Deriva la pérdida binaria en función del logit z y su gradiente (1.5 puntos).
3. Explica por qué usar solo exactitud puede ser insuficiente y cómo evitar desbordamiento numérico (1 punto).

## Problema 4. Física estadística (4 puntos)

Un sistema en equilibrio canónico tiene dos microestados no degenerados con energías 0 y ε. El parámetro adimensional βε vale 1.

1. Deriva la distribución canónica a partir de máxima entropía con energía media fija (1.5 puntos).
2. Calcula la población excitada, S/kB y C/kB (1.5 puntos).
3. Demuestra que para T positiva la energía libre funcional de una distribución q supera o iguala la del equilibrio y expresa la diferencia mediante KL (1 punto).

## Problema 5. Inferencia variacional y diseño experimental (4 puntos)

La posterior exacta de dos parámetros es normal de media cero, varianzas unitarias y correlación 0.9. Buscamos una normal q de covarianza diagonal.

1. Deriva la varianza óptima de campo medio para minimizar KL(q||p) (1.5 puntos).
2. Calcula el valor de KL y relaciona con ELBO y evidencia (1.5 puntos).
3. Explica qué puede salir mal al estimar MI de señales acústicas de muchas ventanas provenientes de una misma unidad experimental y propone un procedimiento válido de evaluación independiente (1 punto).

## Clave y rúbrica (consulta al finalizar)

**1.** H=1.75 bits. Para uniforme u, $D_{KL}(p\Vert u)=\ln K-H(p)\geq0$ en nats; igualdad solo en p=u. Si q₄=0 y p₄>0, la KL y entropía cruzada son infinitas. Un modelo que excluye un evento posible sufre pérdida logarítmica infinita cuando este ocurre.

**2.** Tabla [[.45,.05],[.05,.45]]. I=1−Hb(.1)/ln2=0.531004 bits. Error equivalente .1+.2−2(.1)(.2)=.26; I=0.173254 bits. Para X→Y→Z, $I(X;Y,Z)=I(X;Y)=I(X;Z)+I(X;Y\mid Z)\geq I(X;Z)$.

**3.** Ambos tienen 80 % de exactitud. Pérdidas 0.500402 y 0.929074 nats. $\ell(z,y)=\ln(1+e^z)-yz$, derivada $\sigma(z)-y$. La pérdida distingue confianza y penaliza errores muy seguros. Usar logaddexp(0,(1−2y)z) o log-softmax en multiclase.

**4.** Lagrangiano de H con normalización y energía: $-\ln p_i-1-\alpha-\beta E_i=0$, p proporcional a e^(−βE), normalizar. p excitado=.268941; S/kB=.582203; C/kB=.196612. Sustituir $\ln p_i=-\beta E_i-\ln Z$ en KL da $F[q]-F[p]=k_BT D(q\Vert p)\geq0$.

**5.** Para Λ=Σ⁻¹, derivar KL respecto a cada varianza: $(\Lambda_{ii}-1/v_i)/2=0$, segunda derivada positiva. v=.19 para ambas. KL=.830366 nats. ELBO=log evidencia−KL, de modo que la brecha mínima es esa cantidad. Agrupar por unidad experimental, partir entrenamiento y prueba por unidad, fijar características y bins en entrenamiento y respetar asignación al permutar. No confundir dependencia con causalidad ni datos simulados con validación empírica.

**Corrección:** aplica los puntos por inciso. Da crédito parcial por deducción correcta con un error aritmético aislado; no des puntaje completo por una respuesta numérica sin justificar. Una conclusión físicamente incorrecta que contradiga hipótesis pierde la parte interpretativa. Registra la nota solo después de evaluar tus respuestas.

## Repaso integrador del Módulo I

Como práctica adicional sin nota automática: ajusta una constante elástica a datos ruidosos con mínimos cuadrados, justifica el gradiente y la Hessiana, contrasta incertidumbre mediante Fisher o posterior gaussiana, y compara predicciones por pérdida logarítmica en datos independientes. Explica las limitaciones de independencia, normalidad y diseño. Usa las clases 03, 05–12 y 13–20 como referencia. Este proyecto no sustituye las evaluaciones previas.
