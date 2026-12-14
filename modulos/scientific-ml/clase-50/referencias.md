# Clase 50 — Referencias

## Fuente principal de la biblioteca

Ovidiu Calin, *Deep Learning Methods of Mathematical Physics, Volume I: Direct and Inverse Problems* (2026). Archivo `Deep Learning Methods of Mathematical Physics.pdf`. Paginación del PDF = página impresa + 19 en las secciones citadas. Lectura directa de los pasajes relevantes:

| Sección | Impresas | PDF | Uso |
|---|---|---|---|
| §3.1.4 y §§3.2–3.3 | 122–126 | 141–145 | Curvas integrales, campo y flujo |
| §5.3 | 190–191 | 209–210 | Oscilador Hamiltoniano |
| §15.1 | 441–445 | 460–464 | Transiciones, redes residuales y Neural ODEs |
| §§15.2–15.3 | 445–450 | 464–469 | HNN y trayectorias de fase |
| §15.5 | 455–459 | 474–478 | Redes lagrangianas |

La explicación sigue la distinción del texto entre aprendizaje de trayectorias, reconstrucción de campos y arquitecturas estructuradas. Las deducciones de sensibilidad, adjunto, estabilidad numérica, Grönwall y no identificabilidad, así como las prácticas PyTorch, son ampliaciones propias. No se reproducen los códigos Keras del libro.

## Lecturas complementarias

- Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018). *Neural Ordinary Differential Equations*. NeurIPS 31. [Registro y resumen](https://arxiv.org/abs/1806.07366).
- Greydanus, S., Dzamba, M., & Yosinski, J. (2019). *Hamiltonian Neural Networks*. NeurIPS 32. [Registro y resumen](https://arxiv.org/abs/1906.01563).

Se consultaron los registros y resúmenes de ambos artículos; no se presenta el laboratorio como una reproducción de sus experimentos.

## Reproducibilidad

Los datos del laboratorio se generan con NumPy y SciPy; PyTorch se usa para D–E, en CPU, doble precisión y semillas 50 y 51. El método de adjunto escalar utiliza el estado analítico; el entrenamiento neuronal utiliza retropropagación a través de RK4 fijo, no un solver de adjunto neuronal. Las figuras se extrajeron de las salidas PNG del notebook ejecutado. No se han utilizado mediciones experimentales reales.
