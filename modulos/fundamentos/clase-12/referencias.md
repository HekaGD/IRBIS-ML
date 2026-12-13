# Clase 12 · Referencias y lectura guiada

## Fuentes principales del proyecto

- Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Ejemplar del proyecto: borrador fechado 2024-01-15. §7.2, pp. 233–236 (PDF 239–242): formulación con restricciones, Lagrangiano, dualidad débil y multiplicadores de igualdad. §7.3, pp. 236–246 (PDF 242–252): convexidad, programas lineales y cuadráticos, conjugado de Legendre–Fenchel. Lectura de teoría 1–8. La condición suficiente de Slater y las hipótesis de KKT se añaden explícitamente como ampliación para evitar interpretar la convexidad sola como garantía de dualidad fuerte.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*. Cambridge University Press. §§12.7–12.11, pp. 519–545 (PDF 560–586): AdaGrad, RMSProp, Adadelta, Adam, planificación de tasas de aprendizaje. Leer al estudiar apartados 14–17. Se adaptan las implementaciones a NumPy y se especifica la posición del estabilizador epsilon.
- Prince, S. J. D. (2023). *Understanding Deep Learning*. MIT Press (ejemplar del proyecto). §6.3.1, pp. 87–88 (PDF 102–103): Momentum de Nesterov; §6.4, pp. 88–90 (PDF 103–105): Adam y corrección de sesgo. Se utiliza la convención de gradiente por paso de Zhang, que no equivale en general al promedio de cuadrados por muestra de una variante ilustrativa. Leer teoría 13 y 16.

## Lecturas anteriores para repasar

- Deisenroth et al., capítulos 2–5 y §7.1: sistemas lineales, espacios ortogonales, espectro, diferenciación y descenso del gradiente.
- Clase 08: regularización e identificabilidad en problemas inversos.
- Clases 09–11: gradiente, Hessiano, diferenciación matricial, Armijo y estabilidad espectral.

## Ampliaciones didácticas originales

Las demostraciones geométricas de multiplicadores, formulación y suficiencia KKT, cualificación LICQ, condición de Slater, proyección de simplex, descenso proyectado, penalizaciones, barrera, umbral proximal, BFGS/L-BFGS y AdamW se desarrollan como complementos del temario principal; no se presentan como transcripciones ni citas textuales de los libros. Los teoremas de Farkas, función implícita y Slater se enuncian con las hipótesis utilizadas, sin demostración general. Las aplicaciones a depósitos, calibración térmica y reconstrucción espectral y los datos sintéticos son ejemplos propios. No se afirma validación de instrumentos físicos.

Para profundizar después: Boyd y Vandenberghe, *Convex Optimization* (2004), capítulos 4–5 (formulación y dualidad); Nocedal y Wright, *Numerical Optimization*, 2.ª ed. (2006), capítulos 6–7 (cuasi-Newton). Estas dos obras se indican como lecturas complementarias recomendadas; no forman parte de los ejemplares consultados en el proyecto.
