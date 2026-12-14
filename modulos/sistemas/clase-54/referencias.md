# Clase 54 — Referencias

## Fuentes principales del Proyecto

Vijay Janapa Reddi, *Introduction to Machine Learning Systems: From Algorithms to Silicon: The Engineering of Deep Learning Systems*, MIT Press. Archivo `Machine-Learning-Systems-Vol1.pdf`; el colofón del ejemplar indica © 2027. Páginas impresas = página física del PDF − 43 en los pasajes citados. Se consultaron directamente las páginas selectivas indicadas (no todo el capítulo).

| Sección | Impresas | PDF | Uso |
|---|---:|---:|---|
| §1.6–1.7, selecciones | 13, 17–18 | 56, 60–61 | Fallos silenciosos, ejes D–A–M y ley del tiempo |
| §§2.3–2.4 | 42, 45 | 85, 88 | Cargas y restricciones físicas, capacidad |
| §§3.1–3.2 | 80, 84 | 123, 127 | Ciclo de vida y propagación de restricciones |
| §§3.6–3.10 | 92, 94, 97, 100, 102 | 135, 137, 140, 143, 145 | Datos, entrenamiento, evaluación, despliegue, seguimiento |
| §§11.1–11.3 | 560, 566, 572 | 603, 609, 615 | Aceleradores, especialización, primitivas MAC |
| §§11.4–11.5, selección | 579, 587–588 | 622, 630–631 | Unidades de cálculo y memoria |
| §11.6 | 598–599 | 641–642 | Cotas de rendimiento, roofline |
| §§12.2–12.3 | 648, 658 | 691, 701 | Fronteras de medición y calidad |
| §§12.6–12.8, selección | 677, 686, 692 | 720, 729, 735 | Condiciones térmicas, energía y protocolo |

Vijay Janapa Reddi, *Scaling Machine Learning Systems: From Nodes to Fleets: The Engineering of Distributed Scale*, MIT Press. Archivo `Machine-Learning-Systems-Vol2.pdf`. Se utiliza el ejemplar incorporado al Proyecto; no se infiere fecha de publicación del archivo. Páginas impresas = página PDF − 47 en estos pasajes.

| Sección | Impresas | PDF | Uso |
|---|---:|---:|---|
| §§2.1–2.2 | 46–47 | 93–94 | Límites de infraestructura y especialización |
| §2.3 | 56 | 103 | Comparación de arquitecturas y memoria |
| §2.4 | 66 | 113 | Roofline en entrenamiento e inferencia |
| §2.5 | 68 | 115 | Dependencias, nodo y utilización |

## Alcance y desarrollos propios

Las deducciones de FLOP de capas densas, presupuesto de Adam, recurrence de pipeline, ley de Little, modelo de lote, escalamiento de Amdahl y energía se presentan como desarrollos didácticos propios. El cálculo de roofline sigue el principio de cotas descrito por Reddi; los números y cargas son originales y no reproducen un benchmark del libro. La denominación de SLA en el laboratorio representa un umbral didáctico, no un acuerdo real.

Lectura de ampliación identificada en Reddi, vol. I §11.6: Williams, Waterman y Patterson (2009), *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. No se consultó directamente el artículo en esta entrega.

## Reproducibilidad

Python 3.13.5, NumPy 2.3.5, Matplotlib y threadpoolctl en el entorno de preparación Linux, semilla 54, BLAS de un hilo para C. Compatible en principio con el entorno Python 3.12 del curso; no se ensayó en Windows. Los datos de A, B, D, E y F son modelos sintéticos o contables. Solo C realiza mediciones temporales reales de CPU. No se utilizó GPU, no se midió potencia ni tráfico físico de memoria y no se requiere PyTorch. Las ocho figuras PNG se generan en el laboratorio, con salidas embebidas y rutas relativas. Los tiempos dependen del equipo y de la carga; no son recomendaciones de compra ni mediciones de productos específicos.
