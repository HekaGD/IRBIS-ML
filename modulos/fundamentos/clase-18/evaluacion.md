# Evaluación — Clase 18

**Puntaje:** 20 puntos. **Tiempo sugerido:** 100 minutos. Resuelve primero sin mirar la clave. Puedes usar SciPy para cuantiles y probabilidades, pero presenta las fórmulas, hipótesis y unidades. Aprobación sugerida: 14/20.

## Parte A. Conceptos y demostración (6 puntos)

1. (2 puntos) Define la cobertura de un intervalo frecuentista y explica por qué un IC observado del 95 % no significa que el parámetro fijo tenga 95 % de probabilidad de estar dentro. Diferencia un intervalo predictivo de uno para la media.
2. (2 puntos) Demuestra que invertir regiones de no rechazo de pruebas de nivel $\alpha$ produce un conjunto de confianza de nivel al menos $1-\alpha$.
3. (2 puntos) Explica error tipo I, tipo II, potencia y valor p. ¿Por qué una prueba no significativa no prueba equivalencia?

## Parte B. Cálculo (8 puntos)

4. (3 puntos) Dieciséis mediciones normales independientes de un período tienen media 2.04 s y desviación muestral 0.08 s. Construye el IC t del 95 %, calcula el estadístico y el valor p bilateral para una media de 2 s, e interpreta. Calcula también el IC del 95 % para la varianza.
5. (2 puntos) En 40 ensayos independientes no hay falsas alarmas. Deduce el límite superior exacto unilateral del 95 %. Compara con Wald y explica el problema.
6. (3 puntos) Una diferencia mínima de 0.3 °C es importante físicamente. La desviación conocida es 0.6 °C. Calcula un tamaño de muestra conservador para una prueba Z bilateral al 5 % con potencia 90 %. Explica cómo cambiaría el cálculo con dos grupos balanceados y varianza común conocida.

## Parte C. Aplicación e interpretación (6 puntos)

7. (3 puntos) Hay 15 unidades independientes y 20 ventanas por unidad; la varianza entre unidades es 2 y la residual 1. Deduce la varianza de la media, la varianza ingenua, el efecto de diseño y el tamaño efectivo. Propón una prueba válida bajo normalidad y explica cómo separar entrenamiento y prueba si se construye un clasificador.
8. (3 puntos) Se examinan 20 bandas espectrales con pruebas independientes verdaderas al 5 %. Calcula la probabilidad de al menos un falso rechazo. Explica Bonferroni y cómo diseñar una validación confirmatoria. Distingue significación de relevancia física.

---

## Clave de autocorrección (consulta después de resolver)

1. Cobertura $P_\theta(\theta\in C(X))$; parámetro fijo y conjunto aleatorio (1 punto). Predicción incorpora la dispersión de una observación nueva, no solo incertidumbre de la media (1).
2. $C(X)=\{\theta_0:X\notin R(\theta_0)\}$ (1); $P_\theta(\theta\in C)=1-P_\theta(X\in R(\theta))\ge1-\alpha$ (1).
3. Definiciones correctas de ambos errores y potencia (1); p como evidencia relativa bajo la nula, no posterior, y equivalencia requiere margen y TOST (1).
4. $SE=.02$, $t=2$, gl=15. IC $2.04\pm 2.13145(.02)=[1.99737,2.08263]$ s (1). $p\approx .06395$, no se rechaza (1). IC de varianza $[15(.08)^2/\chi^2_{15,.975},15(.08)^2/\chi^2_{15,.025}]\approx[.00349,.01533]$ s² (1).
5. $P_p(K=0)=(1-p)^{40}=.05$ (1); $U=1-.05^{1/40}\approx.07216$, Wald colapsa en cero y no es válido en frontera (1).
6. $n\ge[.6(1.95996+1.28155)/.3]^2\approx42.03$, luego 43 (1.5); dos grupos requieren $n\ge2[.6(1.95996+1.28155)/.3]^2$, 85 por grupo (1); independencia y sigma conocida (0.5).
7. Varianza $2/15+1/300=.136667$, ingenua $3/300=.01$ (1); efecto 13.6667 y tamaño efectivo 21.9512 (1); t sobre medias de unidades con 14 gl bajo modelo normal balanceado, separación por unidad o grupos de asignación (1).
8. $1-.95^{20}\approx.64151$ (1); nivel por prueba .0025 y unión controla error familiar (1); hipótesis y efectos mínimos preespecificados, validación independiente y magnitud del efecto en unidades físicas (1).

**Rúbrica:** otorga crédito parcial por deducciones correctas aun si existe error aritmético menor. No otorgues el punto de interpretación cuando se confunde un valor p con la probabilidad de una hipótesis. Registra únicamente tu calificación real.
