# Clase 51 — Referencias

## Fuente principal del proyecto

Calin, O. (2026). *Deep Learning Methods of Mathematical Physics. Volume I: Direct and Inverse Problems*. World Scientific. Archivo `Deep Learning Methods of Mathematical Physics.pdf`. Paginación PDF = página impresa + 19 en estas secciones. Lectura selectiva verificada en el archivo, no reproducción del texto ni de sus programas Keras.

| Sección | Impresas | PDF | Uso |
|---|---|---|---|
| §§7.1–7.2.1 | 237–243 | 256–262 | Acción, HJ, partícula libre y residual neuronal |
| §7.3 | 246–247 | 265–266 | Eikonal y relación con características |
| §§9.1–9.1.1 | 290–293 | 309–312 | Poisson, Laplace, Green, residual y variación |
| §9.3.1 | 299–300 | 318–319 | Calor, condiciones mixtas y ansatz |
| §9.3.2 | 303 | 322 | Calor de Cauchy y referencia analítica |
| §9.3.3 | 304–305 | 323–324 | Schrödinger, sistema real y conservación de norma |
| §§9.5–9.5.1 | 310–312 | 329–331 | Onda, d'Alembert y condiciones iniciales |
| §9.5.3 | 319–321 | 338–340 | Frontera fija, reflexión y ansatz |

## Aclaraciones de lectura

- En p. 292 el texto asocia $\Delta v=f$ con $\int(|\nabla v|^2/2-fv)$; la variación produce $-\Delta v=f$. La clase adopta $-\Delta u=s$, y demuestra el signo. Si se usa $\Delta u=f$ se debe escribir $+fu$ en el funcional.
- Schrödinger se incluye en el apartado parabólico del texto por analogía con difusión; distinguimos su evolución real-temporal unitaria y dispersiva.
- Los datos de HJ deben distinguir acción de dos extremos y problema de Cauchy regular; no se extrapola la condición particular $S(q_0,t)=0$ a todos los potenciales. No se presupone convergencia de una red al elegir una pérdida.

Las deducciones de Maxwell, Fourier, tensión, estabilidad de diferencias finitas, Crank–Nicolson, estimación de error mediante Poincaré, ejemplos y experimentos son desarrollos docentes propios. Las referencias a eikonal (Calin §7.3) y formulaciones débiles son ampliaciones conceptuales; no se atribuyen los algoritmos de este laboratorio al libro.

## Reproducibilidad y alcance

Los datos son simulados. A–E usan NumPy/SciPy/Matplotlib; F usa PyTorch CPU en doble precisión, semilla 51. Se ejecutaron laboratorio y soluciones; ejercicios quedan intencionalmente abiertos. La comparación entrenada abarca Poisson y calor; para onda, Schrödinger y HJ se incluyen referencias clásicas y formulaciones neuronales, no entrenamiento de esos tres modelos. Los tiempos dependen del equipo. No se publica el PDF de la fuente.

Entorno de comprobación: Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, PyTorch 2.10.0+cpu. No se ha comprobado la compilación HTML ni Windows en este entorno.
