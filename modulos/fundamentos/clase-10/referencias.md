# Clase 10 · Referencias y lecturas

## Fuentes del proyecto consultadas

| Fuente | Secciones del ejemplar | Uso en la clase |
|---|---|---|
| Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Ejemplar del proyecto: borrador 2024-01-15. | §§5.4–5.5, pp. 155–159; §5.6, pp. 159–164 | Gradientes de matrices, vectorización por columnas, identidades de gradientes, redes profundas y diferenciación automática. |
| Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*. Cambridge University Press. | §2.5, pp. 60–64 | Autograd, acumulación de gradientes, salidas vectoriales, detach y control de flujo. |
| Prince, S. J. D. (2023). *Understanding Deep Learning*. Ejemplar del proyecto, borrador 2023. | §§7.2–7.4, pp. 97–107 | Cálculo de derivadas, ejemplo de grafo y algoritmo de retropropagación para capas. |

Las páginas corresponden a la numeración impresa de los ejemplares, no al contador de páginas del visor PDF. Lectura recomendada: comienza por §§5.4–5.5 de Deisenroth; realiza las estaciones A y B; lee §5.6 y Prince §§7.3–7.4; finalmente lee Zhang §2.5 y ejecuta la comparación opcional con PyTorch.

## Ampliaciones originales

Se desarrollan en forma didáctica propia las pruebas por diferenciales y adjuntos, números duales, motor inverso escalar, derivación por lotes, verificaciones direccionales, diferenciación implícita y método adjunto para resortes, pérdida gaussiana con covarianza parametrizada, producto Hessiano-vector, problemas y evaluación. Las aplicaciones y mediciones son sintéticas; no se reproducen experimentos publicados ni se atribuyen al libro resultados de los notebooks.

## Herramientas

- Python, NumPy y Matplotlib: entorno científico ya establecido.
- PyTorch: complemento opcional de autodiferenciación en CPU. Si no está disponible, las prácticas principales siguen ejecutándose. Consulta `LEEME_INSTALACION.txt` en el paquete de actualización.
- Las aserciones y comparaciones en los notebooks utilizan float64 y datos fijados por semilla; las diferencias pueden variar ligeramente entre plataformas.

Regresar a [Teoría](teoria.md), [Laboratorio](laboratorio.ipynb), [Ejercicios](ejercicios.ipynb) o [Soluciones](soluciones.ipynb).
