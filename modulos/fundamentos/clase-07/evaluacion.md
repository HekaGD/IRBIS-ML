# Evaluación universitaria · Clase 07

**Autovalores, autovectores y diagonalización · 20 puntos · 100 minutos.** Resuelve a mano antes de comprobar con código. Puedes usar calculadora y Python al final; justifica cada paso, indica el cuerpo de escalares y las unidades de las magnitudes físicas. No consultes la clave hasta finalizar. Meta orientativa del curso: 14/20; registra tu nota real en `progreso.md` de manera privada. Material disponible no equivale a aprobación.

## Parte A · Conceptos y demostraciones (6 puntos)

**1. Opción múltiple (2 puntos, 0.5 cada una).** Marca y justifica brevemente.

1a. Si $Av=0$ y $v\ne0$, entonces: A) no existe autovalor; B) $v$ es un autovector de 0; C) A debe ser nula; D) A es invertible.

1b. Si una matriz real tiene tres valores propios distintos reales en dimensión tres: A) puede ser defectiva; B) necesariamente es simétrica; C) es diagonalizable sobre los reales; D) sus autovectores son necesariamente ortonormales.

1c. Para una matriz real simétrica definida positiva: A) todos los autovalores son positivos; B) todos son iguales; C) la traza es cero; D) la base propia no puede ser ortonormal.

1d. Para $K v=\omega^2 Mv$ con $M$ definida positiva, dos modos de frecuencias positivas distintas son: A) siempre iguales; B) siempre ortogonales euclidianamente; C) ortogonales en la métrica M; D) no pueden normalizarse.

**2. Demostración (2 puntos).** Demuestra que autovectores de tres autovalores distintos son linealmente independientes. Especifica por qué cada vector debe ser no nulo.

**3. Demostración (2 puntos).** Para A real simétrica y $Au=\lambda u, Av=\mu v,\lambda\ne\mu$, demuestra $u^Tv=0$. Explica qué cambia si $\lambda=\mu$.

## Parte B · Cálculo (6 puntos)

**4. Espectro exacto (3 puntos).** Sea $A=\begin{pmatrix}7&2\\2&4\end{pmatrix}$. Obtén el polinomio característico, los valores propios, una base propia ortonormal y $A^2$ mediante la descomposición espectral. Comprueba por multiplicación directa.

**5. Matriz defectiva (3 puntos).** Sea $J=\begin{pmatrix}1&2\\0&1\end{pmatrix}$. Calcula ambas multiplicidades de 1, decide si es diagonalizable y deduce $J^{10}$. Explica por qué radio espectral uno no basta para que las potencias estén acotadas.

## Parte C · Aplicaciones (8 puntos)

**6. Modos normales (5 puntos).** Dos masas de 1 kg con tres resortes iguales de 9 N/m, extremos fijos, sin amortiguamiento. Escribe $M,K$ (1 punto), encuentra autovalores generalizados y frecuencias angulares (1 punto), formas propias normalizadas en masa (1 punto), deduce los dos desplazamientos para $x(0)=(0.1,0)^T\,\mathrm m$ y velocidad inicial cero (1 punto), calcula y explica la conservación de energía (1 punto).

**7. PCA y diagnóstico (3 puntos).** Dada $C=\begin{pmatrix}5&4\\4&5\end{pmatrix}$, calcula la primera componente principal, la proporción de varianza que explica y reconstruye el dato centrado $(2,0)^T$ con ella (2 puntos). Explica por qué un autovector individual puede cambiar notablemente ante una perturbación pequeña cuando dos valores propios casi coinciden, aunque su residuo sea pequeño (1 punto).

---

## Clave y rúbrica (consulta después de entregar)

1. B, C, A, C. Justificación: el cero puede ser autovalor, los valores distintos implican independencia, la positividad se comprueba en autovectores, y la simetría generalizada implica ortogonalidad en M. Otorga 0.5 por respuesta con justificación.

2. Partiendo de $\sum c_i v_i=0$, aplica $(A-\lambda_2 I)(A-\lambda_3 I)$: queda $c_1(\lambda_1-\lambda_2)(\lambda_1-\lambda_3)v_1=0$. Luego $c_1=0$ porque factores y vector son no nulos. Repite para cada índice. 1 punto por operador, 1 por argumento de independencia.

3. $\lambda u^Tv=(Au)^Tv=u^TAv=\mu u^Tv$. La diferencia no nula obliga a ortogonalidad. Si coinciden, la igualdad no impone ortogonalidad; se puede ortonormalizar dentro del autoespacio. 1 punto identidad, 1 consecuencia y caso repetido.

4. Traza 11, determinante 24; $p(t)=t^2-11t+24=(t-3)(t-8)$. Para 3: $(1,-2)^T/\sqrt5$; para 8: $(2,1)^T/\sqrt5$. $A^2=9q_1q_1^T+64q_2q_2^T=\begin{pmatrix}53&22\\22&20\end{pmatrix}$. 1 punto polinomio/valores, 1 base, 1 potencia y verificación.

5. $p(t)=(t-1)^2$; algebraica 2, geométrica 1 porque $J-I$ exige $y=0$. No diagonalizable. Escribe $J=I+N$, $N^2=0$, entonces $J^{10}=I+10N=\begin{pmatrix}1&20\\0&1\end{pmatrix}$. Las potencias crecen en la dirección del segundo vector estándar. 1 punto multiplicidades, 1 criterio, 1 potencia e interpretación.

6. $M=I$ kg y $K=\begin{pmatrix}18&-9\\-9&18\end{pmatrix}$ N/m. Valores 9 y 27 s⁻²; $\omega=3,3\sqrt3$ rad/s. Modos $(1,1)^T/\sqrt2$ y $(1,-1)^T/\sqrt2$. $x_{1,2}=0.05[\cos(3t)\pm\cos(3\sqrt3 t)]$ m. Energías iniciales $0.0225$ y $0.0675$ J, total 0.09 J. En cada modo, $\dot E=q'(q''+\lambda q)=0$. Acepta signos de base distintos si las reconstrucciones son equivalentes.

7. Espectro 9 y 1; PC1 $(1,1)^T/\sqrt2$, explica 90%. Proyección de $(2,0)$: $(1,1)$; residuo $(1,-1)$. Si el salto espectral es pequeño, una perturbación comparable al salto mezcla las direcciones; residuo pequeño indica que se satisface aproximadamente la ecuación propia pero no la estabilidad del autovector individual. Se pueden comparar subespacios completos.

**Autoevaluación:** registra errores por separado: cálculo, definiciones, demostraciones, interpretación y unidades. Si obtienes menos de 14, repite los problemas 2, 5, 6 y 9 del [cuaderno de ejercicios](ejercicios.ipynb) y revisa la [teoría](teoria.md). No sumes una nota que todavía no hayas obtenido.
