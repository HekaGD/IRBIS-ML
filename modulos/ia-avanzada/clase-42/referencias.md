# Referencias — Clase 42

## Fuentes primarias consultadas directamente

- Simon J. D. Prince, *Understanding Deep Learning* (2023), capítulo 12, pp. impresas 207–232 (PDF local 222–247): §§12.1–12.4 procesamiento, dot-product self-attention, extensiones y Transformers; §§12.5–12.9 encoder, decoder, encoder-decoder y secuencias largas. §12.10 visión, como contexto. El ejemplar local se identifica como borrador de la obra.
- Aston Zhang, Zachary C. Lipton, Mu Li y Alexander J. Smola, *Dive into Deep Learning* (2023), capítulo 11: §§11.1–11.3, pp. 411–426 (PDF 452–467), consultas, claves, valores, pooling por similitud y scoring; §§11.5–11.7, pp. 432–451 (PDF 473–492), multicabeza, posición y arquitectura. No se reproduce el contenido de los libros ni se incluyen los PDF.

## Ampliaciones propias y herramientas

Deducción matricial del backward, demostración de equivariancia, simulaciones estadísticas de logits, experimento de suavizado temporal y tarea de orden: elaboración didáctica propia a partir de los conceptos de las lecturas. Todos los datos son sintéticos. La implementación de PyTorch utiliza nn.MultiheadAttention, Linear, LayerNorm y AdamW; la máscara booleana de MultiheadAttention usa True para bloquear. El código de NumPy usa True para permitir. No se requiere biblioteca de Transformers ni descarga de modelos. PyTorch CPU es opcional para F, como en la Clase 38.

Limitaciones: una semilla de entrenamiento, patrones binarios repetibles entre particiones, ausencia de pruebas de escalamiento o lenguaje real; el suavizador físico no es un Transformer entrenado. RoPE y cache KV se introducen conceptualmente. Las figuras corresponden a la ejecución del notebook, no a imágenes de los libros.
