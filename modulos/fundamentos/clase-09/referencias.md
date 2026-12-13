# Clase 09 · Referencias y guía de lectura

## Fuente principal — lectura del ejemplar disponible en el proyecto

Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. El PDF del proyecto corresponde al borrador del 15-01-2024 del libro publicado en 2020. Numeración impresa, no número del visor PDF.

| Sección | Páginas impresas | Utilidad |
|---|---:|---|
| 5.1 | 141–146 | Cociente incremental, reglas de derivación y Taylor escalar |
| 5.2 | 146–149 | Derivadas parciales y gradientes |
| 5.3 | 149–155 | Jacobianos y composición de funciones vectoriales |
| 5.7 | 164–165 | Derivadas superiores y Hessiano |
| 5.8 | 165–169 | Linealización y Taylor multivariable |

En el archivo del proyecto la página impresa 139 corresponde a la página PDF 145. En §5.2 el autor representa la derivada escalar como fila. Aquí se define el gradiente columna y se mantiene el Jacobiano con salidas por filas; por eso $Df=\nabla f^T$. La clase desarrolla demostraciones propias de diferenciabilidad total, cadena y restos, manteniendo el significado de las definiciones del texto.

## Lecturas complementarias consultadas

Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*. Cambridge University Press. §2.4, pp. 54–59 impresas (PDF 95–100): derivadas, gradiente, visualización y cadena. El código de esta clase usa NumPy y SymPy, no reproduce las implementaciones PyTorch del libro. §2.5 se reserva para la Clase 10.

Prince, S. J. D. (2023). *Understanding Deep Learning*. Ejemplar del proyecto. §7.2, pp. 97–100 impresas (PDF 112–115): derivación de sensibilidades para funciones compuestas en redes neuronales; §7.3 inicia en p. 100. Se utiliza como motivación del ejemplo de una neurona, no como tratamiento completo de backpropagation.

## Ampliaciones didácticas originales

- Definiciones epsilon-delta, contraejemplos, prueba del criterio C¹, prueba de la cadena mediante restos, demostración de simetría del Hessiano y clasificación local.
- Diferencias finitas, amplificación de ruido, campo térmico, operadores de campos en coordenadas cartesianas, mecánica de potenciales no lineales y propagación de covarianzas.
- Gradiente y Hessiano de pérdidas, sensibilidad del enfriamiento, anticipación de Gauss–Newton y diseño experimental. Experimentos sintéticos, no resultados de artículos ni de mediciones reales.
- Los notebooks, ejemplos, evaluación y soluciones fueron preparados para IRBIS ML. Las fórmulas estándar se derivan y sus hipótesis se hacen explícitas. Las referencias anteriores orientan el estudio; no se atribuye a los libros cada ampliación física.

## Orden recomendado

Lee primero §§5.1–5.3, realiza las prácticas A–C, después §§5.7–5.8 y prácticas D–F. Consulta Zhang para una segunda explicación y Prince al estudiar la composición de modelos. Resuelve [ejercicios](ejercicios.ipynb) y [evaluación](evaluacion.md). Continúa con diferenciación matricial y automática en la Clase 10.
