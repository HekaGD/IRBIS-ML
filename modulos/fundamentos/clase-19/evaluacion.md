# Evaluación — Clase 19

Tiempo recomendado: 100 minutos. Puntaje máximo: 20; objetivo 14/20. Resuelve sin consultar soluciones, documenta hipótesis y unidades. Puedes usar Python para cuantiles y operaciones matriciales, pero debes justificar el modelo y las fórmulas. No registrar aprobación automáticamente.

## Parte A — Conceptos y deducciones (6 puntos)

1. (2 puntos) Demuestra la fórmula de Bayes para parámetros continuos y explica qué representa la evidencia. ¿Por qué no se deben eliminar constantes de normalización al comparar modelos? ¿Qué supuesto permite multiplicar las verosimilitudes de ventanas distintas?
2. (2 puntos) Demuestra que la media posterior minimiza la pérdida cuadrática. Explica por qué un intervalo creíble del 95 % no implica cobertura frecuentista del 95 % para cada parámetro fijo.
3. (2 puntos) Escribe la aceptación de MH para una propuesta asimétrica y demuestra balance detallado. Explica por qué no se eliminan estados rechazados y por qué una tasa de aceptación alta no demuestra mezcla adecuada.

## Parte B — Cálculo y aplicaciones (8 puntos)

4. (2 puntos) Prior Beta(2,3), 9 éxitos de 12. Obtén posterior, media, modo y varianza. Para 10 futuras pruebas calcula media y varianza predictivas, y compáralas con una binomial plug-in.
5. (2 puntos) Prior Gamma(3, tasa 2 s), 18 pulsos en 6 s. Obtén posterior e intervalo central 95 %, media y varianza predictiva de conteos en 2 s. Distingue tasa de escala.
6. (2 puntos) Para una magnitud física, prior N(0,1), dos lecturas 1,1 con ruido de varianza 1 y correlación 0.5. Calcula posterior correcta y la que resulta de asumir independencia. Compara incertidumbres.
7. (2 puntos) Datos binomiales: 7 éxitos en 8. M0: p=0.5; M1: p uniforme. Calcula evidencia, factor de Bayes y posterior de modelo si odds previas 1. ¿Por qué depende de la elección del prior?

## Parte C — Investigación y computación (6 puntos)

8. (3 puntos) Para una ley de enfriamiento con amplitud y temperatura ambiente conocidas, diseña un modelo con prior normal sobre log(k/k_ref). Implementa una malla de al menos 2 000 puntos, comprueba estabilidad al refinar y estima media e intervalo creíble. Genera un gráfico de predicción posterior que separe señal de nuevas mediciones.
9. (3 puntos) En una investigación acústica con cinco plantas por grupo y muchas ventanas de cada planta, propón un modelo Gamma–Poisson jerárquico con exposiciones variables. Identifica la unidad experimental, el objetivo de predicción, una comprobación predictiva posterior y una estrategia para evaluar sensibilidad y generalización. Explica qué no puedes concluir sin datos reales.

## Clave y rúbrica (consultar después)

1. 0.5 conjunta, 0.5 marginalización y normalización, 0.5 evidencia y constantes, 0.5 independencia condicional. La evidencia integra el producto prior por likelihood; multiplicar marginales sin independencia condicional puede duplicar información.
2. 1 punto expansión del cuadrado y mínimo, 1 punto distinción de masa posterior y frecuencia de cobertura. El término cruzado tiene esperanza cero y la pérdida esperada es varianza más distancia cuadrática a la media.
3. 1 punto fórmula y balance mediante mínimo simétrico, 0.5 conservar rechazos, 0.5 diagnóstico de autocorrelación y múltiples cadenas.
4. Beta(11,6), media 11/17, modo 10/15, varianza 66/(289·18). Predicción: media 110/17, varianza 10·11·6/289 + 90·66/(289·18) ≈ 3.42561; plug-in ≈ 2.28374. 0.5 posterior, 0.5 momentos, 1 predictiva.
5. Gamma(21, tasa 8 s), media 2.625 s⁻¹, varianza 21/64. IC central `stats.gamma.ppf([.025,.975],21,scale=1/8)`. Conteo en 2 s: media 5.25, varianza 6.5625. 0.5 posterior, 0.5 intervalo, 0.5 predicción, 0.5 convención.
6. Precisión de datos 2/1.5=4/3, precisión posterior 7/3, varianza 3/7 y media 4/7. Independencia: varianza 1/3, media 2/3. 1 punto cálculo correcto, 0.5 comparación, 0.5 interpretación física.
7. Evidencias 8/256 y 1/9, factor 256/72=3.5556, posterior de M1 256/328=0.78049. 1 punto evidencias, 0.5 posterior, 0.5 sensibilidad.
8. 1 punto modelo y dominio, 0.75 normalización y convergencia de malla, 0.5 resumen de posterior, 0.75 predicción y gráfica. Los números dependen de los datos simulados; no se exige una semilla específica.
9. 1 punto jerarquía y exposición, 0.75 unidad y separación de prueba, 0.75 comprobación y sensibilidad, 0.5 limitaciones. No tratar ventanas como plantas independientes ni presentar simulaciones como evidencia biológica.

Si no alcanzas 14/20, repasa los apartados asociados a cada error y vuelve a resolver una variante del problema. Mantén la nota como pendiente hasta realizar realmente la evaluación.
