# Evaluación — Clase 31

**20 puntos · 90 minutos · resolución individual.** Aprobación orientativa: 14/20. No registrar una nota hasta resolver la prueba. Se permite calculadora, no consultar soluciones durante la evaluación.

## Preguntas

1. (4 puntos) Para las observaciones (0,2,6,8) y centros iniciales 0 y 6, realiza una asignación, actualización y nueva asignación. Calcula los costos antes y después. Demuestra por qué la media minimiza el error cuadrático de cada grupo.
2. (4 puntos) Deriva las dos desigualdades que aseguran descenso del objetivo en Lloyd. Construye una explicación de por qué esto no asegura el mínimo global, incluyendo el manejo de empates y grupos vacíos.
3. (4 puntos) Si las observaciones son (0,1,4,8) y el primer centro es 0, calcula las probabilidades D². Para dos centros a=(0,0) y b=(2,4), deduce su frontera y explica por qué las regiones son convexas.
4. (4 puntos) Un experimento tiene dos grupos (0,2) y (8,10). Calcula silueta del punto 2. Explica por qué elegir K=n por inercia no es una buena regla y qué distingue ARI de silueta.
5. (4 puntos) Propón un protocolo para agrupar ventanas acústicas de plantas. Indica cómo separar unidades, ajustar escalas, elegir K y comprobar estabilidad y significado físico. Explica por qué una silueta alta no demuestra efecto de déficit hídrico.

## Clave y rúbrica (consultar después)

1. Inicial J=8 (residuos 0,2,0,2); nuevos centros 1 y 7, J=4 y asignaciones estables (2 pts). Derivada 2n_k c−2 sum x y Hessiano 2n_k I positivo (2 pts).
2. Desigualdad por asignación óptima y actualización exacta (2 pts); no convexidad conjunta, dependencia de inicialización (1 pt); desempate determinista, grupo vacío conserva o reinicializa centro documentando costo (1 pt).
3. D²=(0,1,16,64), suma 81 (2 pts); frontera 4x₁+8x₂=20 e intersección de semiespacios convexos (2 pts).
4. a=2,b=7,s=5/7 (2 pts); inercia global decrece con K hasta cero; ARI usa referencia externa, silueta geometría interna (2 pts).
5. Separar plantas completas antes de ajustar preprocesamiento (1 pt); elegir K mediante criterio interno en datos disponibles y múltiples semillas (1 pt); comparar particiones en puntos de anclaje independientes y distorsión reservada (1 pt); exigir comprobación física independiente, no confundir correlación/identidad con tratamiento (1 pt).

## Proyecto integrador (rúbrica independiente, 20 puntos)

- Diseño físico, unidades experimentales y documentación (4).
- Derivación y comparación de métricas y centros en unidades originales (4).
- Selección de K, reinicios y estabilidad sin usar prueba (4).
- Figuras, código reproducible y evaluación reservada (4).
- Interpretación crítica y limitaciones de la evidencia (4).

Registra por separado evaluación y proyecto en tu progreso personal. No se presupone aprobación.
