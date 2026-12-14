# Clase 55 — Referencias

## Bibliografía del proyecto

Vijay Janapa Reddi, *Introduction to Machine Learning Systems*, Volume I: From Algorithms to Silicon. Archivo `Machine-Learning-Systems-Vol1.pdf`. Páginas PDF = impresas +43 en las secciones citadas. Lectura directa selectiva:

| Sección | Impresas | PDF | Uso |
|---|---:|---:|---|
| §10.2 | 492–493, 496–497, 505–506 | 535–536, 539–540, 548–549 | Poda, N:M, destilación |
| §10.3 | 516–518, 520–522 | 559–561, 563–565 | Formatos, precisión y cuantización |
| §10.3 | 525, 527, 530–531, 537 | 568, 570, 573–574, 580 | Calibración, PTQ, QAT y STE |
| §§10.4 y 10.6 | 539, 550 | 582, 593 | Sparsity ejecutable y medición de ganancias |
| §§11.7–11.8 | 608–609, 612, 624–625 | 651–652, 655, 667–668 | Mapeo, dataflow, fusión |
| §§12.2 y 12.8 | 648–649, 692–693 | 691–692, 735–736 | Benchmark y variabilidad |

Vijay Janapa Reddi, *Scaling Machine Learning Systems*, Volume II: From Nodes to Fleets. Archivo `Machine-Learning-Systems-Vol2.pdf`. §10.9, pp. 561–563 (PDF 608–610): cuantización en inferencia, metadatos por bloque y compromisos del servicio.

La teoría utiliza la distinción del texto entre optimización estructural, precisión numérica y ejecución hardware. Las deducciones de error de redondeo, propagación, gradiente de destilación, SVD, CSR, caché KV y Pareto son desarrollos propios con fundamentos matemáticos del curso. El kernel CUDA ilustrativo no se compiló aquí. No se reproduce código del libro ni se publican los PDF.

## Reproducibilidad

Semillas NumPy 55, 555 y 5; PyTorch 55 (CPU, un hilo). NumPy 2.3.5, Python 3.13.5, PyTorch 2.10.0+cpu en el entorno de preparación. Los experimentos usan datos sintéticos. Cuantización simulada mediante descompresión flotante; destilación de profesor probabilístico fijo, no preentrenamiento de un modelo grande. Benchmark de CPU con un hilo BLAS, 15 repeticiones y cuatro calentamientos; sin incluir preparación ni transferencias. No se midió GPU ni energía. El bloque CUDA se omite automáticamente si no hay GPU disponible. Las figuras PNG fueron exportadas directamente al ejecutar el notebook.
