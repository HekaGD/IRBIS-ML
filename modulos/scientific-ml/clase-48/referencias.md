# Clase 48 · Referencias y lecturas

## Fuentes principales de la biblioteca

- Ijaz A. Rauf, *Physics of Data Science and Machine Learning*, CRC Press, primera edición publicada en 2022 (copyright 2022 según el ejemplar). §2.5, Maxwell and Boltzmann Equilibrium Statistics, pp. impresas 33–36; §7.2, Monte Carlo Simulations, pp. 165–167. Fundamentan la distribución de equilibrio clásica y el contexto de simulación. No se atribuyen al libro todas las deducciones específicas de Ising.
- Kevin P. Murphy, *Probabilistic Machine Learning: Advanced Topics*, MIT Press, 2023. §2.4.7, Maximum entropy derivation of the exponential family (pp. 43–44); §4.3.2.1, Ising models (desde p. 167); §4.3.3, MRFs with latent variables (desde p. 172); §12.3.3, Example: Gibbs sampling for Ising models (pp. 500–502); §§24.1–24.2, Energy-based models y Maximum likelihood training (pp. 839–845). Fundamentan familias exponenciales, Ising como MRF, Gibbs por subredes, máquinas de Boltzmann y aprendizaje de energía.

Las numeraciones son las impresas en los ejemplares de la biblioteca. Las secciones mencionadas se consultaron directamente. El tratamiento canónico mediante reservorio, la derivación de fluctuaciones, el experimento Metropolis, la comparación de observables, la inferencia de parámetros y el clasificador son ampliaciones didácticas propias.

## Referencias clásicas complementarias

- L. Onsager (1944), *Crystal Statistics. I. A Two-Dimensional Model with an Order-Disorder Transition*, Physical Review 65, 117–149. DOI: 10.1103/PhysRev.65.117. Referencia teórica para la transición de Ising cuadrado isotrópico sin campo; no se reproduce la solución exacta.
- N. Metropolis et al. (1953), *Equation of State Calculations by Fast Computing Machines*, Journal of Chemical Physics 21, 1087–1092. DOI: 10.1063/1.1699114. Referencia histórica del algoritmo de muestreo.

Las referencias clásicas se incluyen para ampliar la lectura; no se consultó su texto completo en esta clase. Las simulaciones son sintéticas y no pretenden reproducir mediciones experimentales publicadas.

## Ruta de lectura

Primero revisa Rauf §2.5 y Murphy §2.4.7; luego Ising y Gibbs en Murphy §§4.3.2 y 12.3.3. Finaliza con §§24.1–24.2 para conectar la función de partición con la verosimilitud. Usa la teoría y el laboratorio para desarrollar las deducciones y realizar las comprobaciones reproducibles.
