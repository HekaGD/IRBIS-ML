# Clase 47 — Evaluación

**Duración: 90 minutos. Calificación: 20 puntos.** Resuelve antes de consultar la clave. Justifica las hipótesis, dimensiones y significado físico; puedes usar una calculadora o NumPy para álgebra matricial. No se presume aprobación por disponer del material.

## Parte A. Conceptos (4 puntos)

1. (2) Explica las diferencias entre incertidumbre aleatoria y epistémica a partir de la ley de varianza total. ¿Por qué promediar los pesos de redes no equivale a promediar sus predicciones?
2. (2) Para A→C←B, con A y B independientes, explica qué puede ocurrir al observar C. Distingue independencia estadística y causalidad.

## Parte B. Deducciones (8 puntos)

3. (2) Deduce la recursión del filtro HMM. Con prior filtrado (.8,.2), transición [[.9,.1],[.1,.9]] y likelihood (.3,.8), calcula la distribución siguiente. Distingue filtrado y suavizado.
4. (3) Para posterior normal bivariada con varianzas 1 y correlación .9, deduce la covarianza óptima diagonal que minimiza KL inversa. Explica una limitación.
5. (3) A partir de la normal conjunta de una observación y un valor latente nuevo, deduce media y varianza condicionales. Si la varianza previa es 1, covarianza cruzada .6, varianza de ruido .2, observación 1.5 y media previa cero, calcula la media, varianza latente y varianza de observación futura independiente.

## Parte C. Cómputo e investigación (8 puntos)

6. (2) Para pesos de importancia sin normalizar [1,2,7] y valores [1,2,5], calcula la esperanza autonormalizada y ESS. Discute una limitación.
7. (4) Con 10 instrumentos, 16 lecturas cada uno, desviación entre instrumentos 1, ruido .4 y prior de media cero y desviación 2, deduce las varianzas de media observada correcta e ingenua, así como las desviaciones posteriores. Explica por qué añadir lecturas no equivale a añadir instrumentos.
8. (2) Diseña un protocolo de evaluación probabilística de un detector basado en mediciones repetidas. Indica unidad de partición, dos métricas y una prueba de sensibilidad.

## Clave y rúbrica

1. 1 punto por expresión de varianza total e interpretación; 1 por explicar no linealidad y condicionalidad respecto al modelo.
2. 1 por colisionador y dependencia condicionada posible; 1 por evitar inferencia causal injustificada.
3. Predicción (.74,.26); pesos (.222,.208), normalización por .43; posterior (.51628,.48372). Un punto por cálculo, uno por recursión y causalidad.
4. Precisión inversa de S, diagonal 1/(1-.81); derivada de traza menos logdet, varianzas .19. Un punto por KL, uno por optimización, uno por explicar pérdida de correlación e incertidumbre.
5. Cov(y)=1.2; media .75, varianza latente .7, varianza futura .9. Un punto por deducción de complemento de Schur; uno por media; uno por varianzas y distinción.
6. w=(.1,.2,.7), esperanza 4, ESS=1/.54=1.85185. Un punto por cálculo; uno por limitaciones (regiones sin muestras, dependencia de integrando, no error exacto).
7. v=(1+.16/16)/10=.101; v ingenua=1.16/160=.00725. Posterior varianzas 1/(.25+1/v), SD aproximadamente .3139 y .0851. Dos puntos por varianzas, uno por posterior, uno por interpretación de réplicas.
8. 1 punto por partición por instrumento/entidad y tiempo si es necesario; 0.5 por cobertura y anchura o log densidad; 0.5 por sensibilidad a priors, ruido o cambio de distribución.

## Proyecto integrador (20 puntos adicionales, separado de la evaluación)

- Formulación física, unidad experimental, supuestos y estimando (4).
- Modelo probabilístico, derivaciones y prior justificado (4).
- Implementación reproducible y control de errores numéricos (4).
- Partición independiente, cobertura, anchura y comparación contra referencia (4).
- Figuras, interpretación y sensibilidad a especificación incorrecta (4).

Entrega un notebook, dos figuras y una discusión de 1–2 páginas. Meta orientativa: 14/20. Si obtienes menos, identifica los apartados a reforzar antes del próximo módulo.
