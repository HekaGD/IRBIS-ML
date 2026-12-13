# Clase 40 — Evaluación y proyecto

**90 minutos · 20 puntos.** Resuelve sin mirar la pauta, justificando ecuaciones, unidades y convenciones. Proyecto independiente sobre 20 puntos.

## Examen

1. **Recurrencia (3 puntos).** Para $h_t=0.8h_{t-1}+x_t$, $h_0=0$, entradas (1,0,2), calcula los tres estados y expresa el tercero mediante potencias. Con muestreo cada 0.1 s, calcula la constante temporal equivalente. (2 estados, 1 constante.)
2. **Parámetros (3 puntos).** Entrada 3, estado 8, salida 2. Cuenta parámetros de RNN, LSTM y GRU de una capa según la convención de dos sesgos de PyTorch. Explica por qué no se multiplica por longitud temporal. (2 conteos, 1 argumento.)
3. **BPTT (4 puntos).** Para $h_t=a h_{t-1}+x_t$, $h_0=0$, $x=(2,1,0)$, $a=0.5$, pérdida $J=(h_3-2)^2/2$, calcula derivada total respecto a $a$. Explica la suma de caminos y qué perdería una truncación al último paso. (3 cálculo, 1 interpretación.)
4. **Compuertas (4 puntos).** LSTM: celda previa 1.5, f=.8, i=.5, candidato -.6, o=.7. Calcula celda y estado visible. GRU: estado previo .4, candidato -.6, z=.75 (retención). Calcula estado nuevo. ¿Por qué el producto de factores de olvido no es el Jacobiano completo? (3 cálculo, 1 interpretación.)
5. **Dinámica (3 puntos).** Deduce AR(2) para oscilador con amortiguamiento .1 s⁻¹, frecuencia angular 2 rad/s y paso .1 s. Calcula coeficientes y módulo de raíces. Distingue evaluación un paso y autónoma. (2 cálculo, 1 interpretación.)
6. **Diseño científico (3 puntos).** 50 trayectorias independientes con 200 muestras cada una. Diseña partición 60/20/20, preprocesamiento causal y métrica por horizonte; justifica por qué no se deben mezclar ventanas de una trayectoria entre particiones. (1 partición, 1 evaluación, 1 justificación.)

## Pauta de autocorrección

1. Estados 1, .8, 2.64. Tercero $0.8^2(1)+0.8(0)+2$. Constante $-0.1/\ln(0.8)=0.4481$ s.
2. RNN: $8(3+8+2)+2(8+1)=122$. LSTM: $4(104)+18=434$. GRU: $3(104)+18=330$. Los pesos se reutilizan en cada tiempo.
3. $h_3=2a^2+a=1$. $dJ/da=(h_3-2)(4a+1)=-3$. El término del último uso de $a$ por sí solo sería $(h_3-2)h_2=-2$; se omitiría el camino a través de $h_2$.
4. Celda $0.8(1.5)-0.5(0.6)=0.9$. Estado $0.7\tanh(.9)\approx0.5014$. GRU: $.75(.4)+.25(-.6)=.15$. El Jacobiano total incluye caminos por estado visible y compuertas dependientes de él.
5. $r=e^{-.01}$; coeficientes $2r\cos(.2)\approx1.9406$, $-r^2\approx-0.9802$. Módulo $r\approx0.99005$. Un paso recibe mediciones previas; rollout realimenta sus predicciones.
6. 30/10/10 trayectorias, ajustar escala solo con entrenamiento; ventanas dentro de unidades, no anticipar mediciones; evaluar RMSE por horizonte en prueba reservada, agrupando incertidumbre por trayectoria. Evitar huellas de unidad y ventanas solapadas.

## Proyecto integrador — 20 puntos adicionales

Compara una RNN, una GRU o LSTM y un control físico o autoregresivo para predecir un oscilador o detectar eventos en señales simuladas. Define horizonte, tasa de muestreo, unidad experimental, entradas disponibles y perturbaciones. Separa las unidades antes de generar ventanas. Usa validación para seleccionar arquitectura y checkpoint; prueba una vez. Reporta al menos un cambio de horizonte o ruido, conteo de parámetros, curvas, y una limitación de identificabilidad. Repite semillas si puedes y conserva las configuraciones. No atribuyas significado causal a las compuertas sin evidencia adicional.

| Criterio | Puntos |
|---|---:|
| Modelo físico y objetivo causal | 4 |
| División por unidades y preprocesamiento | 4 |
| Arquitectura, control y cálculo de parámetros | 4 |
| Entrenamiento, métricas y reproducibilidad | 4 |
| Robustez, limitaciones y discusión | 4 |

Registra tus notas en progreso.md únicamente cuando completes la actividad.
