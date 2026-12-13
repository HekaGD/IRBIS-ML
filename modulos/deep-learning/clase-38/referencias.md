# Referencias — Clase 38

## Fuentes consultadas en la biblioteca

- Prince, S. J. D. (2023). *Understanding Deep Learning*. §7.5, Parameter initialization, pp. 107–112 consultadas; capítulo 8, generalización y rendimiento; capítulo 9, Regularization, pp. 138–151 consultadas (L2, regularización implícita, early stopping, dropout y ruido); §11.4, Batch normalization, pp. 192–196 consultadas. En el PDF disponible, página impresa +15 corresponde a página del archivo. La edición es un borrador de 2023.
- Zhang, A., Lipton, Z. C., Li, M. y Smola, A. J. (2023). *Dive into Deep Learning*. Cambridge University Press. §§5.4–5.6, estabilidad, inicialización, generalización y dropout, pp. 184–196; §8.5, Batch Normalization, pp. 292–297 consultadas; §11.7.3, Layer Normalization, pp. 443–445 consultadas. Página impresa +41 en el PDF disponible.

Las demostraciones adicionales (operador proximal, filtro espectral de parada, momentos de dropout, backward matricial de BN y clipping), los ejemplos y experimentos son ampliaciones didácticas, no transcripciones. Las analogías de modelos lineales no constituyen teoremas generales sobre redes profundas.

## PyTorch (opcional)

- [Instalación oficial de PyTorch](https://pytorch.org/get-started/locally/).
- [Versiones anteriores y ruedas CPU](https://pytorch.org/get-started/previous-versions/).
- [Documentación de PyTorch](https://docs.pytorch.org/docs/stable/index.html).

Para repetir F, en el repositorio Windows, usa ` .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu ` si aún no tienes PyTorch. No reinstales una distribución CUDA que ya funciona. Comprueba con ` .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__)" `. Selecciona ese mismo entorno como kernel. La ejecución de referencia fue en PyTorch 2.10.0+cpu. No se añade torch a requirements.txt ni a la instalación automática. Sin torch, la práctica F se omite de forma explícita; los resultados de referencia están guardados.

## Archivos de la clase

[Teoría](teoria.md) · [Laboratorio](laboratorio.ipynb) · [Ejercicios](ejercicios.ipynb) · [Soluciones](soluciones.ipynb) · [Evaluación](evaluacion.md).
