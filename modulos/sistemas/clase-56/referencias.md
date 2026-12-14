# Clase 56 — Referencias

## Biblioteca del proyecto

Vijay Janapa Reddi, *Introduction to Machine Learning Systems*, Volumen I. Lectura de pasajes específicos del PDF del proyecto:

| Sección | Página impresa | Página PDF | Uso |
|---|---:|---:|---|
| 13.1 | 720 | 763 | Inversión de objetivos entrenamiento/inferencia |
| 13.2–13.3 | 725, 728 | 768, 771 | Arquitectura y serialización |
| 13.4–13.6 | 736, 743, 755 | 779, 786, 798 | Colas, batching, runtime |
| 13.8–13.9 | 764, 769 | 807, 812 | Carga de modelos y LLM |

Vijay Janapa Reddi, *Scaling Machine Learning Systems*, Volumen II:

| Sección | Página impresa | Página PDF | Uso |
|---|---:|---:|---|
| 10.3, 10.6 | 521, 526 | 568, 573 | Goodput y agrupación |
| 10.8 | 556 | 603 | Prefill y decode |
| 11.1, 11.3, 11.4 | 608, 613, 625 | 655, 660, 672 | Edge, adaptación y presupuesto de recursos |

## Documentación complementaria

- [FastAPI: pruebas](https://fastapi.tiangolo.com/tutorial/testing/) y [TestClient](https://fastapi.tiangolo.com/reference/testclient/). Consultadas para validar la distinción entre prueba ASGI y servidor HTTP real.
- [Docker: buenas prácticas de construcción](https://docs.docker.com/build/building/best-practices/) y [reproducibilidad](https://docs.docker.com/build/building/reproducible-builds/). Consultadas para usuario no root y fijación de dependencias/imagen.

Las deducciones de colas, energía y cuantización, los ejemplos y el servicio son desarrollos didácticos propios. Datos sintéticos, no mediciones físicas reales. La API se prueba en proceso con FastAPI y httpx. El Dockerfile no se construyó; el ensayo de microcontrolador es emulado. Los tiempos de JSON son mediciones locales y varían entre ejecuciones. Los notebooks clásicos requieren NumPy, SciPy y Matplotlib; la API requiere las dependencias opcionales de `servicio/requirements.txt`.
