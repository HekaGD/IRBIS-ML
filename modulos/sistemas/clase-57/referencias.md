# Clase 57 — Referencias

## Biblioteca de IRBIS ML

Vijay Janapa Reddi, *Introduction to Machine Learning Systems, Volume I: From Algorithms to Silicon* (`Machine-Learning-Systems-Vol1.pdf`). Se consultaron los siguientes pasajes (PDF = impresa + 43).

| Sección | Impresas | PDF | Uso |
|---|---:|---:|---|
| 4.1, 4.8, 4.12 | 110, 150, 164 | 153, 193, 207 | Datos como código, paridad, salud de datos |
| 14.1, 14.3 | 788, 802, 809 | 831, 845, 852 | Fallo silencioso, infraestructura, validación |
| 14.4, 14.5 | 810, 817–818 | 853, 860–861 | Publicación y monitoreo |
| 14.6–14.7 | 827, 833 | 870, 876 | Reentrenamiento e incidentes |
| 15.3, 15.5 | 866–867, 889 | 909–910, 932 | Responsabilidad y gobernanza |

Vijay Janapa Reddi, *Scaling Machine Learning Systems, Volume II: From Nodes to Fleets* (`Machine-Learning-Systems-Vol2.pdf`). PDF = impresa + 47.

| Sección | Impresas | PDF | Uso |
|---|---:|---:|---|
| 12.5–12.7 | 697–698, 718–719, 728 | 744–745, 765–766, 775 | CI/CD, monitoreo, incidentes |
| 13.4, 13.8 | 780, 814 | 827, 861 | Análisis de amenazas y controles |
| 13.9 | 831–832 | 878–879 | Privacidad diferencial |
| 14.4 | 857–858 | 904–905 | Tipos de cambio de distribución; figura 14.3 |
| 16.2, 16.5, 16.7, 16.9 | 963, 971–972, 995, 1007 | 1010, 1018–1019, 1042, 1054 | Gobernanza, equidad, explicabilidad y seguridad |

Se leyeron directamente los pasajes indicados, no se afirma haber leído íntegramente los capítulos. La figura 14.3 del volumen II distingue cambios marginales y condicionales; las figuras de esta clase son originales y se generan en los experimentos. Las deducciones de CUSUM, reponderación, composición básica, coste de actualización y Bayes, los ejemplos y el código son ampliaciones didácticas propias; no se reproducen los experimentos del libro.

## Reproducibilidad y límites

Ejecución en CPU: Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, Matplotlib 3.10.8. Semillas explícitas. Datos sintéticos, no personales. No se instaló una plataforma de MLOps, ni se desplegó un servicio público, ni se certificó privacidad, equidad o seguridad de un sistema real. El instalador se prueba en una réplica estructural del repositorio.
