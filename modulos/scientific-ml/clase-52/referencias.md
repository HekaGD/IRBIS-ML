# Clase 52 — Referencias

## Fuente principal de la biblioteca

Ovidiu Calin, *Deep Learning Methods of Mathematical Physics, Volume I: Direct and Inverse Problems* (2026). Archivo `Deep Learning Methods of Mathematical Physics.pdf`. Paginación física del PDF = impresa + 19 en las páginas citadas (PDF contado desde 1). Se consultaron directamente los pasajes siguientes:

| Sección | Impresas | PDF | Uso |
|---|---|---|---|
| §§10.1–10.2.1 | 331–332 | 350–351 | Planteamiento inverso y campo de velocidades |
| §§10.3–10.3.1 | 336, 338 | 355, 357 | Reconstrucción de aceleraciones y formulación de primer orden |
| §11.1 | 343–346 | 362–365 | Relaciones explícitas e implícitas, conservación |
| §12.1 | 371 | 390 | Calibración del enfriamiento |
| §12.4 | 381–383 | 400–402 | Difusividad, restricciones duras y kernel |
| §§13.3–13.4 | 405–408 | 424–427 | Descubrimiento de ecuaciones diferenciales |
| §13.7 | 415–416 | 434–435 | Coeficientes de operadores diferenciales |
| §14.1 | 431–432 | 450–451 | Frontera de Laplace, integral de Poisson |
| §14.2 | 433–434 | 452–453 | Calor inverso y regularización |
| §14.3 | 434–435 | 453–454 | Recuperación de condiciones iniciales de onda |

La clase distingue una relación funcional entre observables de un invariante escalar. En §§10.3–10.3.1 del libro la ecuación usa aceleración como campo, con masa unitaria; aquí se explicita que recuperar la fuerza requiere conocer masa. La regularización no garantiza convergencia a una solución verdadera ni unicidad. En §12.4, se adopta un modo coseno que satisface exactamente la condición de Neumann, en vez de reproducir la fórmula integral de la red. Las deducciones SVD, filtros, inferencia gaussiana, Fisher, diseño experimental, diferencia central, STLSQ, reconstrucción modal e invariante SVD son ampliaciones propias a partir de las bases de los módulos anteriores. No se presentan como una reproducción de los experimentos del autor.

## Reproducibilidad y alcance

NumPy 2.3.5, SciPy 1.17.0 y PyTorch 2.10.0+cpu; semilla NumPy y PyTorch 52. La PINN aprende un modo temporal con estructura espacial conocida, no un campo libre general. Los demás laboratorios emplean métodos clásicos de inversión, regresión dispersa y formulaciones espectrales. Las ocho figuras PNG fueron generadas ejecutando el laboratorio. Los datos son sintéticos y no permiten validar desempeño frente a mediciones reales. Se ejecutó una semilla, no un estudio de cobertura o robustez multisemilla. Los ejercicios del proyecto proponen extender a ruido y modelo directo alternativos. PyTorch es opcional; no se añaden dependencias respecto de clases 49–51.
