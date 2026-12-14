# Clase 48 · Evaluación

Duración sugerida: 90 minutos. Total: 20 puntos. Resuelve sin consultar las soluciones y registra la nota real en el seguimiento. Unidades reducidas salvo indicación. Se valora el razonamiento y el control de hipótesis, no solo el número final.

## Parte A · Fundamentos (8 puntos)

1. (2 pt) Un sistema de energías 0 y 2 tiene degeneraciones 1 y 3 a T=1. Deduce Z, la probabilidad del nivel excitado y la energía media. Explica por qué hay cuatro microestados.
2. (2 pt) Deriva la distribución de máxima entropía con energía media prescrita mediante multiplicadores de Lagrange. Indica la restricción de normalización y el signo del multiplicador de energía.
3. (2 pt) Demuestra que el calor específico canónico es la varianza de energía dividida por $k_BT^2$. ¿Qué supuesto se hace sobre la energía? Explica el efecto de dividir por N.
4. (2 pt) En Ising periódico 4×4 a campo cero y J=1, calcula energía y magnetización del estado alineado positivo y después de invertir un espín. Explica por qué la magnetización media exacta es cero a temperatura positiva en una red finita.

## Parte B · Muestreo e inferencia (8 puntos)

5. (2 pt) Para una propuesta simétrica con cambio de energía +4 a T=2 calcula la aceptación. Demuestra que el flujo de transiciones aceptadas cumple balance detallado. Explica por qué no se descartan registros repetidos por rechazos.
6. (2 pt) Una cadena estacionaria contiene 12000 valores con autocorrelación $0.75^k$. Calcula el factor integrado y el tamaño efectivo. ¿Por qué no asegura mezcla del signo de magnetización?
7. (2 pt) En un modelo $p_K(s)\propto\exp(KB)$, la media empírica de B vale 8 y la media del modelo 6. Deduce el gradiente de NLL y la dirección de actualización. Indica por qué no se puede omitir la derivada de la función de partición.
8. (2 pt) Escribe el código o pseudocódigo para separar cadenas completas, entrenar una regresión logística con magnitud de magnetización y energía y evaluar en temperaturas no usadas. Explica dos razones por las que la probabilidad 0.5 no determina la temperatura crítica.

## Parte C · Interpretación científica (4 puntos)

9. (2 pt) Un estudio registra el máximo de calor específico en T=2.35 para L=8 y 16. Explica por qué no basta para medir Tc con cuatro decimales y diseña dos mejoras experimentales.
10. (2 pt) Un generador de Ising reproduce la energía media pero solo produce magnetización positiva. Propón dos diagnósticos y explica por qué una sola métrica no valida la distribución.

## Clave y criterios de corrección

1. Z=1+3 exp(-2); p=0.288765; U=0.577531. 0.5 pt cada cálculo y 0.5 pt explicación.
2. Funcional de entropía con dos restricciones (1 pt), condición estacionaria y normalización de Gibbs (1 pt).
3. Derivadas de log Z (1 pt), cadena y energía independiente de T (0.5 pt), normalización extensiva (0.5 pt).
4. E=-32, M=16; E=-24, M=14 (1 pt); inversión global empareja estados de igual peso y signo opuesto (1 pt).
5. exp(-2)=0.135335 (0.5 pt); simetría de flujo mínimo (1 pt); conservar rechazos (0.5 pt).
6. tau=7, ESS≈1714.29 (1 pt); diagnóstico dependiente de observable y posibles sectores sin mezcla (1 pt).
7. Gradiente 6−8=−2; aumentar K (1 pt); derivación de normalización y momentos (1 pt).
8. Partición agrupada y escalado solo con entrenamiento (1 pt); clasificación dependiente de temperaturas de entrenamiento y tamaño finito (1 pt).
9. Tamaño finito y resolución de malla (1 pt); dos mejoras justificadas entre más tamaños, malla refinada, réplicas y errores por bloques (1 pt).
10. Histograma de M con signo y comparación de sectores o momentos/correlaciones (1 pt); discusión de cobertura y simetría (1 pt).

## Proyecto integrador independiente (20 puntos)

Diseña una investigación reproducible sobre Ising ferromagnético. Emplea enumeración 4×4 como referencia, Metropolis para tamaños mayores, observables físicos y un clasificador interpretable. No se exige recuperar exponentes críticos. Entrega notebook ejecutable y reporte de figuras con unidades, semillas y límites de las conclusiones.

| Criterio | Puntos |
|---|---:|
| Pregunta física, hipótesis, unidades y definición del Hamiltoniano | 4 |
| Verificación exacta, muestreo y diagnóstico de autocorrelación | 5 |
| Comparación de tamaños, observables y cuantificación de incertidumbre | 4 |
| Partición por cadenas, referencia simple y evaluación del clasificador | 4 |
| Reproducibilidad, interpretación crítica y comunicación | 3 |

La nota de proyecto es independiente de la evaluación de 20 puntos. No se presupone aprobación.
