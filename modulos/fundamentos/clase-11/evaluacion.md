# Clase 11 · Evaluación universitaria (/20)

**Tiempo sugerido: 90 minutos.** Primero resuelve sin consultar la clave. Explica las hipótesis, muestra los procedimientos y conserva unidades físicas. Puedes usar Python para verificar, no para sustituir las demostraciones. Meta sugerida: 14/20. El material disponible no equivale a una clase aprobada.

## Parte A · Comprensión conceptual (5 puntos)

Cada pregunta vale 1 punto: 0.5 por elegir la alternativa y 0.5 por justificarla.

1. Si $F$ es diferenciable y convexa sobre $\mathbb R^d$ y $\nabla F(x^*)=0$, ¿qué se garantiza? A) mínimo global; B) mínimo estricto y único siempre; C) máximo local; D) que el Hessiano es definido positivo en todo punto.
2. En GD con gradiente $L$-Lipschitz, ¿qué intervalo garantiza descenso estricto cuando el gradiente es no nulo? A) cualquier paso positivo; B) $0<\eta<2/L$; C) $\eta>2/L$; D) $\eta=0$.
3. ¿Qué afirmación sobre Newton es correcta? A) siempre reduce el objetivo; B) nunca necesita Hessiano; C) en una cuadrática SPD con sistema resuelto exactamente llega al óptimo en un paso; D) siempre cuesta menos que GD.
4. En un minibatch iid con reemplazo de tamaño B, en un punto fijo, ¿cómo cambia la covarianza de la media respecto a una muestra? A) se multiplica por B; B) es idéntica; C) se divide por B; D) se anula siempre.
5. Momentum estable en una cuadrática SPD: A) implica descenso de pérdida en cada paso; B) puede presentar sobrepasos transitorios; C) equivale siempre a GD con la misma tasa; D) es insensible al condicionamiento.

## Parte B · Desarrollo matemático (8 puntos)

6. (4 puntos) Sea $F(x,y)=x^2+4y^2-2x-8y$.
   - (1) Deriva el gradiente y Hessiano, calcula el mínimo y demuestra unicidad.
   - (1) Determina el intervalo de estabilidad de GD fijo y el paso minimax.
   - (1) Desde $(0,0)$, calcula el primer paso con la tasa minimax y la norma del error tras dos iteraciones.
   - (1) Demuestra el descenso suficiente usando el lema de descenso y explica las hipótesis.
7. (4 puntos) En un punto fijo, los gradientes individuales son $(-2,0,2,8)$.
   - (1) Calcula media y varianza poblacional.
   - (1) Calcula la varianza de un minibatch iid de tamaño 2.
   - (1) Calcula la varianza de un minibatch uniforme sin reemplazo de tamaño 2.
   - (1) Con paso 0.1, explica si es posible que una actualización de SGD aumente el objetivo completo y por qué insesgadez no garantiza descenso de cada realización. Usa un argumento de primer orden.

## Parte C · Aplicación física y programación (7 puntos)

8. (7 puntos) Una estructura de dos grados de libertad tiene $K=\begin{pmatrix}8&-2\\-2&4\end{pmatrix}$ N/m y $f=(6,2)^T$ N. Utiliza $U(q)=q^TKq/2-f^Tq$.
   - (2) Deducir el equilibrio y calcular el mínimo de energía, con unidades.
   - (1) Determinar un paso estable usando el espectro.
   - (2) Implementar 50 iteraciones GD desde cero, registrar energía y comprobar que el residuo de fuerza es menor que $10^{-6}$ N con el paso $1/L$. Verificar contra `numpy.linalg.solve`.
   - (1) Comparar con un paso de Newton desde cero. Explicar su costo y exactitud en esta cuadrática.
   - (1) Interpretar GD como relajación sobreamortiguada y distinguirla de una dinámica inercial conservativa.

---

## Clave razonada (consulta después de resolver)

**Parte A:** 1-A: por la desigualdad de soporte, no necesariamente único. 2-B: el lema de descenso proporciona un coeficiente positivo. 3-C: el modelo de Taylor es exacto en la cuadrática SPD. 4-C: se cancelan las covarianzas cruzadas por independencia. 5-B: la estabilidad exige raíces dentro del disco unidad, no monotonicidad transitoria.

**6.** $g=(2x-2,8y-8)^T$, $H=\operatorname{diag}(2,8)$ SPD; $x^*=(1,1)^T$. Mínimo $-5$. Estabilidad $0<\eta<1/4$; tasa minimax $2/(2+8)=0.2$. Desde cero $x_1=(0.4,1.6)$; el error inicial es $(-1,-1)$, los factores modales son $0.6,-0.6$, tras dos pasos el error es $(-0.36,-0.36)$ y su norma $0.36\sqrt2$. Por Lipschitz con $L=8$, $F(x-\eta g)\le F(x)-\eta(1-L\eta/2)\|g\|^2$. Para $\eta=0.2$, el coeficiente es $0.04$. Requiere diferenciabilidad y gradiente L-Lipschitz en el segmento; no requiere convexidad para la desigualdad de descenso.

**7.** Media 2. Desviaciones $(-4,-2,0,6)$; varianza 14. Lote iid: 7. Lote sin reemplazo: $14/3$. Un gradiente individual -2 actualiza en dirección positiva; si el gradiente completo es 2, su producto con la dirección de actualización es positivo, de modo que para un paso positivo suficientemente pequeño el objetivo aumenta. La insesgadez se refiere a esperanza condicional, no a cada realización. El paso 0.1 solo da la dirección: sin conocer la función no puede garantizarse el signo del cambio finito exacto.

**8.** $g=Kq-f$, $K$ SPD con autovalores $6\pm2\sqrt2$. Solución $(1,1)^T$ m; $U^*=-f^Tq^*/2=-4$ J. $L=6+2\sqrt2$ N/m y $\eta=1/L$ m/N cumple la condición. Ejemplo de verificación:

```python
import numpy as np
K = np.array([[8., -2.], [-2., 4.]])
f = np.array([6., 2.])
L = np.linalg.eigvalsh(K)[-1]
q = np.zeros(2)
U = lambda q: .5*q@K@q - f@q
history = [U(q)]
for _ in range(50):
    q -= (K@q-f)/L
    history.append(U(q))
assert np.all(np.diff(history) <= 1e-12)
assert np.linalg.norm(K@q-f) < 1e-6
assert np.allclose(q, np.linalg.solve(K,f))
print(q, U(q), np.linalg.norm(K@q-f))
```

Newton: resolver $Ks=f$ desde cero produce el equilibrio exacto en aritmética exacta. GD usa un producto matriz-vector en cada iteración, Newton resuelve un sistema lineal (para un problema pequeño puede ser más conveniente). La dinámica artificial $\dot q=-\gamma\nabla U$ disipa energía potencial, a diferencia de una oscilación ideal que intercambia energía potencial y cinética.

## Rúbrica de proyecto opcional (formativa, no suma al /20)

- Modelo físico, hipótesis, unidades y datos sintéticos bien definidos: 25 %.
- Derivación y verificación de gradientes, comparación con presupuesto comparable: 30 %.
- Figuras y análisis de convergencia e identificabilidad: 25 %.
- Reproducibilidad, evaluación independiente, limitaciones y discusión: 20 %.

Registra la nota real en el registro de avance cuando termines; no la publiques si prefieres conservarla de forma privada.
