# Clase 47 — Referencias y lecturas

## Fuente principal consultada

Kevin P. Murphy (2023), *Probabilistic Machine Learning: Advanced Topics*, MIT Press. PDF disponible en la biblioteca IRBIS ML, borrador del 1 de abril de 2023. Las páginas PDF se cuentan desde uno y se obtienen sumando 33 a las impresas (verificado en el archivo).

| Lectura | Páginas impresas | Páginas PDF | Uso |
|---|---|---|---|
| §4.2.1–4.2.4, Directed graphical models | 143–153 | 176–186 | Factorización e independencias |
| §§9.1–9.2.3, Message passing, HMM, forward-backward | 395–402 | 428–435 | Filtrado y suavizado |
| §9.5.1–9.5.2, Variable elimination | 422–425 | 455–458 | Marginalización exacta |
| §10.1.1–10.1.2, Variational objective | 433–436 | 466–469 | ELBO y familia variacional |
| §11.2, Monte Carlo integration | 477–479 | 510–512 | Estimación de esperanzas |
| §10.3.1, Coordinate ascent VI | 449–452 | 482–485 | Actualización de campo medio |
| §11.5.1–11.5.3, Importance sampling | 484–486 | 517–519 | Pesos y propuesta |
| §17.3.1–17.3.3, BNN posteriors | 643–647 | 676–680 | MC dropout y métodos aproximados |
| §§18.1–18.3.6, Gaussian processes | 673–690 | 706–723 | Kernels, predicción y evidencia |

## Lecturas complementarias del mismo libro

§9.3 (árboles), §9.4 (loopy BP), cap. 12 (MCMC), §17.3.9 (deep ensembles). Estas secciones se proponen para ampliar el tema; no se afirman como lectura íntegra de esta preparación.

## Elaboración propia

Las deducciones de varianza total, campo medio gaussiano, gradiente de evidencia y modelo de efectos aleatorios, así como los seis laboratorios, 16 ejemplos, diez ejercicios y evaluación, son desarrollos didácticos propios que conectan los principios de las lecturas con las clases anteriores. Los datos son simulados. No se han entrenado BNN profundas ni ejecutado MCMC en esta clase. El GP usa hiperparámetros seleccionados por evidencia; las bandas son puntuales y condicionales a esos hiperparámetros. El experimento jerárquico usa varianzas y prior conocidos y evalúa cobertura prior-predictiva, no datos reales.
