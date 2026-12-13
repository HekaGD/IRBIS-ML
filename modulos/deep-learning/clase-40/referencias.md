# Clase 40 — Referencias y lecturas

## Fuente principal consultada

Zhang, Aston; Lipton, Zachary C.; Li, Mu; Smola, Alexander J. (2023). *Dive into Deep Learning*. Cambridge University Press. Ejemplar de la biblioteca IRBIS ML.

- §9.1, Working with Sequences, pp. impresas 327–335: predicción, modelos autoregresivos y secuencias.
- §§9.4–9.6, pp. 348–362: estado oculto, RNN, implementación, clipping y entrenamiento.
- §9.7, Backpropagation Through Time, pp. 362–368: análisis y derivación de gradientes temporales.
- §10.1, Long Short-Term Memory, pp. 370–376: celda y compuertas, implementación.
- §10.2, Gated Recurrent Units, pp. 376–382: reinicio, actualización y estado candidato. La teoría sigue su convención de retención; se distingue de la posición del reset en PyTorch.

## Ampliaciones originales

La recurrencia física lineal, la deducción matricial con tanh y máscaras, la derivación local del backward LSTM, el oscilador AR(2), el diagnóstico de fuga y los experimentos constituyen desarrollos didácticos propios, no reproducciones de los textos. Los datos son sintéticos. La comparación de celdas utiliza ancho común y una sola semilla; no controla el número de parámetros. La predicción del oscilador compara modelos AR(2), no redes recurrentes entrenadas. Las prácticas A–E no requieren PyTorch; F se ejecutó con PyTorch 2.10.0+cpu. Los resultados pueden variar entre versiones.

## Lecturas posteriores

Prince, Simon J. D. (2023). *Understanding Deep Learning*, caps. 11 y 13: redes residuales y redes de grafos. El capítulo 12 trata Transformers y se reserva para el módulo de IA avanzada; por eso no se usa como fuente principal de la Clase 40.
