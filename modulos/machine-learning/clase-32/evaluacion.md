# Evaluación — Clase 32

**Duración:** 90 minutos · **Nota:** 20 puntos. Resuelve sin abrir soluciones. Se permite calculadora y NumPy para verificar, pero debes justificar el procedimiento. Meta orientativa: 14/20. No se registra nota automáticamente.

## Problemas

1. (4 puntos) Para los puntos unidimensionales 0, 0.1, 0.2, 0.35, 0.5, 2, usa DBSCAN con radio 0.16 y MinPts 3 (incluye el propio punto). Escribe los conteos, clasifica cada observación, da las componentes y justifica por qué 2 no puede entrar en el grupo. Explica qué ocurre si una frontera toca dos componentes distintas.
2. (4 puntos) Para grupos A={0,2}, B={5,8}, C={10}, calcula los tres enlaces entre A y B, y el enlace promedio entre A∪B y C. Deriva la actualización ponderada por tamaños. Calcula el incremento SSE de Ward entre A y B y su altura según SciPy.
3. (4 puntos) En la muestra 0,1,3.2,8,9.5,12 construye la secuencia de fusiones de enlace simple. Especifica las alturas, grupos a altura 3 y distancia cofenética entre 0 y 12. Explica el encadenamiento y la relación con componentes conexas.
4. (4 puntos) Para n=1001, d=2 y MinPts=11, calcula el umbral de densidad excluyendo el propio punto para radios 0.2 y 0.4. Una configuración tiene silueta 0.9 y cobertura 20 %, otra silueta 0.45 y cobertura 95 %. Explica cómo seleccionar sin usar etiquetas de prueba y por qué el mejor valor de silueta no determina el número verdadero de poblaciones.
5. (4 puntos) Diseña un procedimiento para agrupar señales acústicas de 30 plantas con 20 ventanas cada una. Justifica la unidad experimental, escalado, separación de muestras, evaluación de ruido y una posible regla fuera de muestra. Explica por qué un ARI alto de identidad de planta no demuestra déficit hídrico.

## Clave y rúbrica (consultar después)

1. Conteos (2,3,3,3,2,1): 1 punto. Núcleos 0.1,0.2,0.35; fronteras 0,0.5; ruido 2: 1 punto. Un grupo de cinco y un ruido: 1 punto. Frontera ambigua no fusiona componentes de núcleos, asignación según desempate: 1 punto.
2. Simple 3, completo 8, promedio 5.5: 1 punto. Promedio 6.25 y derivación por número de pares: 1 punto. Ward incremento 30.25: 1 punto. Altura sqrt(60.5)=7.77817: 1 punto.
3. Fusiones (0,1), (8,9.5), incorporación de 3.2 al primer grupo, incorporación de 12 al segundo y fusión final; alturas 1,1.5,2.2,2.5,4.8: 2 puntos. Corte en dos grupos y cofenética 4.8: 1 punto. Explica cadena de aristas y componentes: 1 punto.
4. Umbrales 0.0795775 y 0.0198944: 1 punto. Cobertura condiciona comparación: 1 punto. Selección por curva de vecinos, estabilidad, restricciones físicas: 1 punto. Validación posterior sin confundir partición con población real: 1 punto.
5. Planta como unidad cuando el tratamiento se asigna por planta y se desea generalizar: 1 punto. Escalas aprendidas solo con calibración/entrenamiento y reserva de plantas completas: 1 punto. Reportar cobertura, ruido, estabilidad y auditoría independiente: 1 punto. Núcleos congelados y rechazo, o declarar exploración transductiva; identidad no equivale a tratamiento: 1 punto.

## Proyecto adicional (20 puntos, separado de la prueba)

- Diseño físico y simulación reproducible: 4.
- Derivación y justificación de métrica y parámetros: 4.
- Comparación de K-means, DBSCAN y dos enlaces, con figuras interpretables: 4.
- Protocolo de selección, cobertura y auditoría por unidades independientes: 4.
- Discusión de límites, resultados y reproducibilidad: 4.

No se exige recuperar perfectamente el generador. Se premia identificar cuándo una partición falla y justificar cómo comprobarla. Registra resultados personalmente en progreso.md.
