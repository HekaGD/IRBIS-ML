# Clase 52 — Evaluación

**Prueba individual: 90 minutos, 20 puntos.** Justifica pasos, supuestos y unidades; no consultes soluciones. Meta orientativa: 14/20. El proyecto se evalúa aparte. La clave está en [Soluciones](soluciones.ipynb).

| Pregunta | Puntos |
|---|---:|
| 1. Un sensor produce $d=Am$ con $A=[1,0]$ y $d=2$. Determina núcleo, familia de soluciones y solución de norma mínima. Propón una observación adicional que garantice unicidad y explica por qué repetir el sensor no basta. | 4 |
| 2. Para $A=\operatorname{diag}(1,0.01)$, $d=(1,0.015)$, calcula inversión directa. Deduce las ecuaciones normales de Tikhonov con $L=I,m_0=0$, evalúa para $\lambda=10^{-4}$ y discute sesgo/varianza. | 4 |
| 3. En una barra aislada de longitud $L=1$ m, exceso inicial $U_0\cos(\pi x/L)$, deduce la solución y su sensibilidad a $\alpha$. Si $\alpha=0.08$ m²/s, ¿qué tiempo es más sensible en un sensor no nodal? ¿Qué ocurre en el centro? Propón una parametrización positiva para PINN. | 4 |
| 4. Deduce la atenuación modal del calor y demuestra que el inverso no es continuo en $L^2$. Explica por qué unicidad no es estabilidad. Propón un regularizador y su limitación. | 4 |
| 5. Para la ecuación de onda, deduce el determinante de dos observaciones modales en distintos tiempos. Identifica tiempos degenerados y propone una estrategia de diseño y validación. | 4 |

## Rúbrica de la prueba

1. Núcleo y familia 2; norma mínima 1; sensor y explicación 1.
2. Inversión 1; derivación 1; cálculo 1; interpretación 1.
3. Solución 1; sensibilidad 1; tiempo y nodo 1; positividad 1.
4. Atenuación 1; contraejemplo de estabilidad 1; distinción 1; regularización 1.
5. Determinante 2; degeneración 1; diseño y validación 1.

## Proyecto integrador (20 puntos adicionales)

Barra térmica con difusividad y condición inicial parcialmente desconocidas (sección 18 de la teoría). Compara dos diseños de sensores, tres realizaciones de ruido, ajuste modal regularizado y PINN opcional o ajuste reducido. Incluye sensibilidad, rango o espectro, incertidumbre, error en datos reservados, resolución inicial y limitaciones. Rúbrica: formulación física y escalas 4; identificación y derivaciones 5; diseño, controles y comparación 5; reproducibilidad 3; análisis de incertidumbre y límites 3. No se exige que una red supere a un método clásico. No registrar aprobación sin realizar las pruebas.
