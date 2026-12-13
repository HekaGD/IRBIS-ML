# Referencias — Clase 37

## Lectura principal

- Simon J. D. Prince, *Understanding Deep Learning*, 2023. Capítulo 6, fitting models (descenso de gradiente, SGD, momentum, Adam); capítulo 7, gradients and initialization (regla de la cadena, cálculo de gradientes, backpropagation e inicialización). Lectura en el PDF de la biblioteca del proyecto.
- Aston Zhang, Zachary C. Lipton, Mu Li y Alexander J. Smola, *Dive into Deep Learning*, Cambridge University Press, 2023. §5.3, Forward Propagation, Backward Propagation, and Computational Graphs; §5.4, Numerical Stability and Initialization. Consultar también los capítulos de optimización para ampliar SGD y Adam.

## Conexiones internas

- Clases 9–10: cálculo vectorial, regla de la cadena y diferenciación automática.
- Clases 11–12: optimización, gradientes estocásticos, momentum y Adam.
- Clases 17 y 20: máxima verosimilitud y entropía cruzada.
- Clases 23, 35 y 36: regresión logística, evaluación y redes multicapa.

## Alcance

Se emplean las convenciones matriciales de filas y pérdidas promedio por observación, explicitadas en la teoría. Los ejemplos, deducciones complementarias, simulaciones de oscilaciones, notebooks y figuras se elaboraron para IRBIS ML. No se reproducen figuras de los libros. Los datos no son mediciones reales. El motor implementa la propagación inversa de redes densas, no un sistema general de autodiferenciación. Los resultados dependen de semillas, versiones y aritmética de punto flotante.
