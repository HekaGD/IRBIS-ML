# Clase 49 — Referencias

## Lectura principal de la biblioteca

Calin, O. (2026). *Deep Learning Methods of Mathematical Physics, Volume I: Direct and Inverse Problems*. World Scientific. ISBN 978-981-98-2723-7. Archivo del proyecto: `Deep Learning Methods of Mathematical Physics.pdf`.

Lecturas directamente consultadas (paginación impresa; página física PDF = página impresa + 19):

- §2.5.1, pp. 52–55 (PDF 71–74): existencia y unicidad local, pérdidas de ecuación e inicial y ansatz.
- §2.5.2, pp. 55–58 (PDF 74–77): condiciones de segundo orden y de frontera, reducción a sistema de primer orden.
- §2.5.3, pp. 58–65 (PDF 77–84): implementaciones y comparación entre restricciones suaves y duras.
- §2.5.4, pp. 65–74 (PDF 84–93): ley de enfriamiento de Newton, redes y condiciones iniciales.

El libro utiliza TensorFlow/Keras; la implementación PyTorch de esta clase es original y conserva el principio de minimizar el residuo. La notación se unifica y las derivadas se obtienen independientemente por regla de la cadena. No se reproducen los códigos del texto.

## Artículo complementario

Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics, 378*, 686–707. [DOI 10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045). Consultado el resumen y la ficha editorial. Marco histórico de problemas directos e inversos; no se afirma haber reproducido sus experimentos.

## Ampliaciones originales y reproducibilidad

Las cotas de error por factor integrante y Poincaré, el ejemplo de aliasing, los problemas de Poisson y calor fabricados, las comparaciones clásicas y los ejercicios se desarrollaron específicamente para IRBIS ML. Los datos son sintéticos. El laboratorio fue ejecutado en CPU con PyTorch 2.10.0+cpu, NumPy, SciPy y Matplotlib. A–C no requieren PyTorch; D–F se omiten si no está instalado. Si no tienes PyTorch, desde la raíz del repositorio puedes instalar la variante CPU con:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

No reemplaces una instalación CUDA funcional. Se utiliza una semilla por red, sin pretender estimar variabilidad entre entrenamientos. Las ocho figuras proceden de la ejecución del notebook. No se evalúan costos computacionales sistemáticamente ni generalización a otros problemas físicos.
