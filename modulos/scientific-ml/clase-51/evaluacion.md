# Clase 51 — Evaluación

**Prueba individual: 90 minutos · 20 puntos.** Justifica cada deducción, indica unidades cuando correspondan y no consultes el cuaderno de soluciones durante la prueba. Meta orientativa: 14/20.

| Pregunta | Puntos |
|---|---:|
| 1. Deduce Poisson a partir de Gauss y $\mathbf E=-\nabla V$. Resuelve $-V''=8$ en $(0,1)$ con extremos cero; calcula campo, máximo y comprueba el signo del funcional por variación. | 4 |
| 2. Resuelve $u_t=u_{xx}$ con extremos cero e inicial $\sin\pi x+0.5\sin2\pi x$. Calcula $u(1/2,0.1)$. Deduce el factor FTCS y máximo paso para $h=0.1$. | 4 |
| 3. Para una cuerda unidad ($c=2$, masa lineal unidad), resuelve la onda con desplazamiento inicial $\sin\pi x$, velocidad cero y extremos fijos. Determina la frecuencia, deduce energía y demuestra conservación. | 4 |
| 4. Escribe Schrödinger libre adimensional como sistema real; construye sus dos residuos y demuestra que Crank–Nicolson conserva norma discreta. ¿Qué otro error medirías? | 4 |
| 5. Resuelve HJ para $H=p^2/2$ y $S_0=q^2/2$. Calcula momento, construye un ansatz neuronal y explica cómo validar fuera de colocación. | 4 |

## Rúbrica

1. Gauss y signo 1; solución 1; campo/máximo 1; variación 1.
2. Modos 1; valor 1; factor 1; CFL 1.
3. Solución 1; frecuencia 1; energía 1; demostración 1.
4. Sistema 1; residuos 1; unitariedad 1; error de fase 1.
5. Acción 1; momento 1; ansatz/residual 1; validación 1.

La clave está en [Soluciones](soluciones.ipynb), al final del cuaderno.

## Proyecto integrador (20 puntos adicionales)

Barra térmica multimodal de la sección 18 de [Teoría](teoria.md). Rúbrica: formulación y escalas 4; deducciones e implementación 5; comparación independiente y controles físicos 5; reproducibilidad y figuras 3; interpretación y limitaciones 3. Si PyTorch no está disponible, documenta el alcance clásico y la parte neuronal pendiente; no se presume aprobada. No se exige que PINN supere la referencia numérica.
