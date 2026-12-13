# Clase 13 · Evaluación universitaria

**20 puntos · 90 minutos · Meta de dominio: 14/20.** Resuelve sin consultar la clave; justifica cada hipótesis y expresa los cálculos intermedios. Puedes comprobar los resultados con Python después del desarrollo.

## Parte A. Conceptos (4 puntos)

Cada ítem vale 1 punto: 0.5 por respuesta y 0.5 por justificación.

1. Dos eventos disjuntos de probabilidad estrictamente positiva son: (a) independientes; (b) dependientes; (c) equiprobables; (d) de probabilidad nula.
2. Si conocemos solo $P(A)=0.4$ y $P(B)=0.6$, la probabilidad de intersección: (a) es necesariamente .24; (b) es necesariamente cero; (c) está entre 0 y .4; (d) es necesariamente .4.
3. ¿Cuál es el denominador del posterior $P(D\mid+)$? (a) $P(D)$; (b) $P(+)$; (c) $P(+\mid D)$; (d) $P(D\cap+)$.
4. Si dos sensores son independientes condicionados a un ambiente latente, ¿son necesariamente independientes marginalmente? (a) Sí; (b) no; (c) solo si el ambiente tiene dos estados; (d) solo si sus probabilidades marginales son iguales.

## Parte B. Desarrollo (10 puntos)

5. (3 puntos) Demuestra inclusión–exclusión a partir de los axiomas y deriva las cotas de Fréchet. Para $P(A)=.7$, $P(B)=.6$, halla el intervalo admisible de $P(A\cap B)$ y $P(A\cup B)$.
6. (3 puntos) Una población contiene 20 muestras, 5 alteradas. Seleccionas 4 uniformemente sin reemplazo. Calcula la probabilidad de exactamente 2 alteradas y de al menos una. Explica por qué dividir casos favorables por posibles es válido aquí.
7. (4 puntos) En un sistema con prior .03, sensibilidad .85 y tasa de falsos positivos .04, calcula la evidencia positiva, los posteriores ante positivo y negativo, y el posterior de dos positivos condicionalmente independientes. Deriva este último mediante la forma de odds. Indica qué supuesto debe verificarse antes de combinar las evidencias.

## Parte C. Aplicación física (6 puntos)

8. Un detector sintético tiene prior de alteración .1 y sensibilidad por ventana .8, con independencia condicional en el estado alterado. En el estado normal, las ventanas comparten un ambiente tranquilo (probabilidad .75, FPR .02) o ruidoso (.25, FPR .30); condicionadas al ambiente son independientes. (a, 2 puntos) Deduce la falsa alarma marginal y la conjunta de dos positivos; calcula el posterior correcto ante dos positivos y el que se obtiene si se supone independencia marginal incorrectamente. (b, 2 puntos) Simula 200 000 pares con semilla fija y ambiente compartido; reporta conjunta normal, posterior empírico y comparación con la teoría. (c, 2 puntos) Con costo de falso positivo 2 y de falso negativo 5, deriva el umbral de decisión y decide para el caso de dos positivos. Explica qué medidas de un experimento real serían necesarias para estimar las verosimilitudes y evitar fuga de datos.

## Clave y rúbrica (consultar después)

1. b: su intersección es cero y el producto de las masas es positivo. 2. c: cotas de Fréchet; no puede suponerse independencia. 3. b: evidencia marginal. 4. b: una causa común puede introducir dependencia al marginalizar.

5. Descomposición disjunta $A\cup B=A\cup(B\setminus A)$ y $B=(A\cap B)\cup(B\setminus A)$; sustracción da la fórmula (1 punto). Monotonía y $P(A\cup B)\le1$ dan las cotas (1). Intersección entre .3 y .6, unión entre .7 y 1 (1).

6. Total $\binom{20}4=4845$ (1 punto). Exactamente dos $\binom52\binom{15}2/4845=1050/4845\approx.21672$ (1). Al menos una $1-\binom{15}4/4845=3480/4845\approx.71827$; uniformidad sobre subconjuntos de tamaño cuatro (1).

7. $P(+)=.03(.85)+.97(.04)=.0643$ (1 punto). Posterior positivo $.0255/.0643\approx.39658$, negativo $.0045/.9357\approx.004809$ (1). Odds previas $.03/.97$; cada positivo multiplica por $.85/.04=21.25$, odds finales $(.03/.97)(21.25)^2$, posterior $.03(.85)^2/[.03(.85)^2+.97(.04)^2]\approx.93318$ (1). Independencia de las ventanas dado cada estado, no simplemente ausencia de correlación medida (1).

8. (a) $f=.75(.02)+.25(.30)=.09$; $f_2=.75(.02)^2+.25(.30)^2=.0228$, no $.0081$ (1). Posterior correcto $.064/(.064+.9(.0228))\approx.75722$; ingenuo $.064/(.064+.9(.0081))\approx.89774$ (1). (b) Generación correcta del estado y del ambiente una vez por par (1), cálculo de frecuencias y comparación cuantitativa, con semilla reproducible (1). No se exige coincidencia exacta; debe analizarse fluctuación de Monte Carlo. (c) Riesgos $2(1-p)$ y $5p$; umbral $2/7$, decisión alterado para dos positivos (1). Calibración con estado independiente conocido, condiciones de adquisición controladas, separación por muestra o sesión y estimación de dependencia; datos sintéticos no validan el detector (1).

Registra la nota real en el progreso privado. Si no alcanzas 14, repasa probabilidad condicional, independencia y Bayes antes de estudiar distribuciones.
