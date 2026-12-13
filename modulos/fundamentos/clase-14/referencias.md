# Clase 14 — Referencias y lecturas

Las páginas indicadas son las impresas en los ejemplares disponibles en IRBIS ML, no el número de hoja del visor. El texto de la clase, ejemplos, código, demostraciones reconstruidas y evaluaciones son originales; no se redistribuyen los libros.

## Fuentes principales consultadas

- Deisenroth, M. P., Faisal, A. A. y Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Ejemplar del proyecto: revisión del 15 de enero de 2024. §6.2, pp. 178–182: masa, densidad, CDF; §6.4, pp. 186–189: esperanza y varianza; §6.5, pp. 197–199: distribución gaussiana. El tratamiento multivariado se reserva para la Clase 15. La notación de la clase distingue PMF $p$, PDF $f$ y CDF $F$.
- Casella, G. y Berger, R. L. (2024, reimpresión de la segunda edición). *Statistical Inference*. CRC Press. §§1.4–1.6, pp. 22–30: variables y funciones de distribución; §§2.1–2.3, pp. 38–55: transformaciones, esperanza y momentos; §§3.2–3.3, pp. 70–89: familias discretas y continuas. En la exponencial/gamma, el libro utiliza escala; la clase explicita la convención de tasa y su recíproco.
- Ahn, H. (2019). *Probability and Statistics for Science and Engineering with Examples in R*, 2.ª ed. Cognella. Cap. 3, pp. 87–114: distribuciones discretas (binomial, hipergeométrica, Poisson, geométrica, momentos); cap. 4, pp. 129–159: densidades, uniforme, exponencial, CDF, normal, gamma y beta. Los experimentos se implementan en Python en lugar de R.

## Ruta de lectura

1. Antes del laboratorio A: Deisenroth §6.2 y Ahn cap. 3, §§1–5. Verifica las sumas de PMF y el efecto del muestreo sin reemplazo.
2. Antes de B–C: Casella y Berger §3.2; Ahn cap. 3, §§6–7 y cap. 4, §3. Revisa el límite de Poisson y las esperas exponenciales.
3. Antes de D–F: Casella y Berger §§2.1–2.3, 3.3; Ahn cap. 4, §§1–8. Trabaja las transformaciones, densidades y momentos.

## Ampliaciones didácticas y software

El formalismo de medibilidad, las demostraciones de falta de memoria, la conexión Poisson–exponencial, las aplicaciones a tiempo muerto, cuantización, energía, recorte de señales, mezclas de tasas y la introducción a log-verosimilitud son desarrollos y ejemplos adicionales. No se atribuyen estos experimentos a los autores ni se presentan como mediciones reales. El error típico asintótico de un cuantil utilizado en el laboratorio se ofrece como criterio pedagógico; su demostración mediante técnicas de convergencia se pospone.

- NumPy: `numpy.random.Generator`, `numpy.quantile`, `numpy.var`.
- SciPy: `scipy.stats` (PMF, PDF, CDF, SF, PPF), `scipy.special`.
- Matplotlib: gráficos de masa, densidad, supervivencia y CDF empírica.

No requiere instalar dependencias adicionales respecto de las clases anteriores. La siguiente clase profundiza en distribuciones conjuntas, condicionamiento, esperanza y covarianza.
