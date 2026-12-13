# Referencias — Clase 20

## Lecturas principales del proyecto

- **Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.** §1.6, pp. 48–58 impresas (PDF pp. 67–77): sorpresa, entropía discreta, máxima entropía, entropía diferencial, entropía condicional, KL y MI. §10.1, pp. 463 y siguientes: aproximación variacional y factorización de campo medio.
- **Murphy, K. P. (2023). *Probabilistic Machine Learning: Advanced Topics*. MIT Press.** Cap. 5, §§5.1–5.3, pp. 217–244 impresas (PDF pp. 250–277): KL, soporte, invariancia, orientación, MLE, relación local con Fisher, entropía cruzada y MI. §5.4, pp. 245–248, lectura complementaria sobre compresión. Cap. 10, §10.1, pp. 433–436 (PDF pp. 466–469): ELBO, aproximaciones gaussianas y campo medio.
- **Rauf, I. A. *Physics of Data Science and Machine Learning*. CRC Press.** §6.1, pp. 126–131 (PDF pp. 143–148): motivación de teoría de la información, arquitectura de comunicaciones, sorpresa, entropía y canales con ruido.

## Relación con clases anteriores

- Deisenroth, Faisal y Ong, *Mathematics for Machine Learning*: §6.7 corresponde a cambios de variable, no a teoría de la información; su relación con el apartado 8 es el Jacobiano de densidades. Cap. 7: optimización con restricciones. §8.3: estimación de parámetros. En la Clase 20 las referencias principales de información son Bishop y Murphy.
- Clases 12, 13–19 de IRBIS ML: Lagrange, Bayes, distribuciones, covarianzas, convergencia, Fisher, inferencia y MCMC.

## Alcance de las ampliaciones

Las pruebas y ejemplos están redactados de forma original y adaptados al itinerario del curso. El ensamble canónico de dos niveles, la identidad de energía libre, el cálculo de sesgo de primer orden, los experimentos de diseño gaussiano, el ejemplo de clasificación acústica y los laboratorios constituyen ampliaciones didácticas. No se afirma que los libros reproduzcan esos ejemplos o datos. La inferencia variacional es introductoria: no cubrimos aún estimadores de gradiente estocásticos, VAE ni HMC/NUTS. Los resultados computacionales son sintéticos y reproducibles con NumPy, SciPy y Matplotlib.

## Orden de lectura

1. Bishop §1.6 y Murphy §§5.1–5.2 junto a teoría §§1–8.
2. Murphy §5.3 junto a §§9–12 y el laboratorio D; Rauf §6.1 para los canales.
3. Bishop §1.6 (máxima entropía) junto a §§13–14; Murphy §§5.1.4, 5.1.9 para §§15–16.
4. Murphy §10.1 junto a §§17–18 y el laboratorio F.
