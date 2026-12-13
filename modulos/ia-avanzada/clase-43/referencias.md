# Referencias — Clase 43

## Fuentes principales consultadas directamente

- Simon J. D. Prince, *Understanding Deep Learning* (2023), §§12.5–12.8, pp. impresas 217–227 (PDF local 232–242): tokenización, embeddings, BERT, GPT3 y encoder-decoder. El ejemplar local se identifica como borrador de la obra.
- Aston Zhang, Zachary C. Lipton, Mu Li y Alexander J. Smola, *Dive into Deep Learning* (2023), §11.9, pp. 456–467 (PDF local 497–508): preentrenamiento a gran escala y familias encoder-only, encoder-decoder y decoder-only. Se complementa con fundamentos estudiados en las clases 37 y 42.

## Ampliaciones técnicas

- Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*, [arXiv:2106.09685](https://arxiv.org/abs/2106.09685). Consultado el resumen del artículo para adaptación de matrices de rango bajo y base congelada.
- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, [arXiv:2005.11401](https://arxiv.org/abs/2005.11401). Consultado el registro y resumen como referencia de memoria recuperada y generación. El laboratorio E implementa recuperación extractiva, no el modelo RAG completo.

Las deducciones, código, corpus ficticios, simulaciones y evaluación son elaboración propia. PyTorch opcional en F; los otros laboratorios usan bibliotecas ya instaladas. No se incluye ni descarga un modelo preentrenado. El experimento LoRA conoce la actualización verdadera y usa SVD en vez de entrenamiento de adaptadores. El modelo causal usa un alfabeto modular de cinco símbolos y puede repetir patrones entre particiones. El umbral de abstención es ilustrativo y falla en ambas consultas no contestables. Los resultados no demuestran desempeño sobre lenguaje natural ni documentos reales.
