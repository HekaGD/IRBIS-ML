# Clase 14 — Evaluación universitaria

**Tiempo sugerido: 75 minutos. Puntaje: 20 puntos.** Resuelve a mano los cinco problemas; se permite calculadora o SciPy para evaluar sumas y cuantiles después de plantear las ecuaciones. No consultes las soluciones antes de terminar. Justifica cada elección de distribución y explicita unidades e hipótesis. La nota se registra por el estudiante, nunca automáticamente. Meta sugerida: 14/20; revisa los conceptos en los que hayas perdido puntos.

## Enunciados

**1. CDF y momentos (4 puntos).** Una variable $X$ toma valores $-1,0,2$ con masas $0.2,0.3,0.5$. Escribe su CDF por tramos (1 punto), calcula $P(-1<X\le2)$ (1 punto), media (1 punto) y varianza (1 punto).

**2. Muestreo y conteos (4 puntos).** Hay 40 sensores, 8 defectuosos; se seleccionan 10 uniformemente sin reemplazo. Justifica la ley (1 punto), obtiene $P(X=0)$ (1 punto), media y varianza (1 punto), y explica por qué no es exacta la binomial con $p=0.2$ (1 punto).

**3. Eventos y tiempos de espera (4 puntos).** Un proceso de Poisson homogéneo tiene tasa $5\,\mathrm{s}^{-1}$. Encuentra el parámetro de conteo en 0.4 s y $P(N\ge2)$ (1 punto); deriva la supervivencia del tiempo hasta el primer evento (1 punto); calcula su mediana (1 punto); indica cómo afecta un tiempo muerto fijo de 0.03 s a la distribución de separaciones observadas y a la tasa (1 punto).

**4. Densidad y transformación (4 puntos).** $X\sim U(-2,2)$ V, y $Y=X^2$ V$^2$. Calcula CDF de Y en todo su soporte y fuera de él (1 punto), densidad (1 punto), esperanza (1 punto), y explica por qué la densidad no acotada cerca de 0 no constituye masa puntual (1 punto).

**5. Ruido y modelos de conteo (4 puntos).** Un contador tiene por ventana intensidad Poisson 1 con probabilidad 1/2 y 7 con probabilidad 1/2. Deduce media y segundo momento (1 punto), varianza (1 punto), probabilidad de cero y compárala con una Poisson de igual media (1 punto). Propón dos comprobaciones con datos independientes para evaluar el modelo y una precaución al interpretar mediciones de una misma adquisición (1 punto).

## Clave y rúbrica de corrección

Consulta esta sección únicamente después de resolver el examen. Otorga el puntaje indicado por cada paso correcto; acepta procedimientos equivalentes. Un resultado numérico sin planteamiento puede recibir como máximo la mitad del puntaje del paso. Las probabilidades deben estar entre 0 y 1; tolerancia de redondeo razonable de tres cifras significativas.

1. CDF: 0 para $x<-1$; 0.2 para $-1\le x<0$; 0.5 para $0\le x<2$; 1 para $x\ge2$. Probabilidad 0.8. $E[X]=-0.2+1=0.8$. $E[X^2]=0.2+2=2.2$, varianza $2.2-0.64=1.56$.
2. Hipergeométrica $(N,K,n)=(40,8,10)$ porque se eligen subconjuntos uniformes sin reemplazo. $P(0)=\binom{32}{10}/\binom{40}{10}$. Media 2; varianza $10(0.2)(0.8)(30/39)=1.23077$. Las extracciones no son independientes, por lo que la binomial sobreestima la varianza (1.6).
3. $\lambda=5(0.4)=2$, $P(N\ge2)=1-3e^{-2}\approx0.593994$. $S_T(t)=P(N(t)=0)=e^{-5t}$, $t\ge0$. Mediana $\ln2/5\approx0.138629$ s. En el modelo no paralizable ideal, separaciones observadas $0.03+T$, tasa $1/(0.03+0.2)\approx4.34783$ s$^{-1}$; el soporte comienza en 0.03 s.
4. $F_Y(y)=0$ para $y<0$, $\sqrt y/2$ para $0\le y<4$, 1 desde 4 (valores numéricos en las unidades dadas). Derivada $1/(4\sqrt y)$ en $(0,4)$. $E[Y]=E[X^2]=4/3$ V$^2$. $P(Y=0)=P(X=0)=0$; la integral de densidad en $(0,\epsilon)$ tiende a 0 al reducir $\epsilon$.
5. Media 4; segundo momento $(1+1^2+7+7^2)/2=29$; varianza $29-16=13$. $P(0)=(e^{-1}+e^{-7})/2\approx0.184396$ frente a $e^{-4}\approx0.018316$. Aceptar comparación de CDF, frecuencias de cero y cola, dispersión o dependencia temporal, con tasa ajustada solo en entrenamiento y comprobación en prueba. Evitar tratar ventanas solapadas o con ruido compartido como independientes.

## Autoevaluación

Si obtuviste menos de 14, repasa los apartados 2–4 (masa, CDF, momentos), 6–9 (conteos), 11 (tiempos) y 14 (transformaciones). Repite los ejercicios correspondientes con otros parámetros; registra tus resultados reales en `progreso.md`. Una simulación exitosa del notebook no equivale a haber aprobado esta evaluación.
