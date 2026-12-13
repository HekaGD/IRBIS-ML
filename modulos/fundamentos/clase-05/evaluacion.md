# Evaluación · Clase 05

**Puntaje:** 20 puntos. **Duración sugerida:** 60 minutos. **Meta:** 14/20. Realiza primero la parte conceptual sin ejecutar Python. Para los problemas, desarrolla a mano y luego usa NumPy o SymPy para verificar. No se evalúa velocidad de programación sino razonamiento, exactitud e interpretación física. No consultes las soluciones hasta terminar.

## A. Conceptos (10 puntos)

Marca una alternativa por pregunta (1 punto cada una).

1. Para $A\in\mathbb R^{m\times n}$, ¿qué representa una columna de $A$ en $Ax=b$?
   - A. Una ecuación completa con su término independiente.
   - B. La contribución de una incógnita a todas las ecuaciones.
   - C. Un vector de longitud $n$ necesariamente.
   - D. El conjunto solución.
2. ¿Cuál es una operación de fila válida en la matriz aumentada?
   - A. Multiplicar una fila por cero.
   - B. Cambiar solo el coeficiente de una ecuación sin cambiar su término independiente.
   - C. Sumar a una fila un múltiplo de otra fila distinta.
   - D. Eliminar cualquier fila no nula.
3. Un sistema con cuatro incógnitas tiene $\operatorname{rank}(A)=\operatorname{rank}([A\mid b])=2$. ¿Qué sucede?
   - A. Hay infinitas soluciones con dos variables libres.
   - B. No hay solución.
   - C. Tiene solución única.
   - D. No es posible conocer la dimensión de las soluciones.
4. ¿Cuál NO es un subespacio de $\mathbb R^3$?
   - A. El origen.
   - B. Un plano que pasa por el origen.
   - C. El núcleo de una matriz de tres columnas.
   - D. El plano $x+y+z=1$.
5. ¿Cuál es la condición de independencia lineal?
   - A. Los vectores tienen todos la misma longitud.
   - B. La única combinación lineal nula tiene todos los coeficientes nulos.
   - C. Las coordenadas son enteras.
   - D. Cada vector es diferente de los demás.
6. Para ser base de un espacio vectorial, un conjunto debe:
   - A. Tener elementos no nulos únicamente.
   - B. Tener vectores ortogonales obligatoriamente.
   - C. Generar el espacio y ser linealmente independiente.
   - D. Tener al menos dos elementos.
7. Al reducir $A$ por filas, ¿qué columnas se eligen para una base de la imagen?
   - A. Las de $A$ original con índices pivote.
   - B. Las columnas no nulas de la matriz reducida.
   - C. Todas las columnas de $A$.
   - D. Las columnas libres de $A$.
8. ¿Cuál es la nulidad de una matriz de cinco columnas y rango tres?
   - A. 5.
   - B. 3.
   - C. 0.
   - D. 2.
9. ¿Qué significa el núcleo de la rigidez de dos masas conectadas por un resorte libre?
   - A. El resorte tiene constante cero necesariamente.
   - B. Contiene el modo de traslación rígida, que no genera fuerza restauradora.
   - C. Implica equilibrio para cualquier fuerza neta.
   - D. No existe una solución homogénea.
10. Un sistema cuadrado tiene rango completo, pero sus filas son casi proporcionales. ¿Qué se concluye?
    - A. Siempre es estable numéricamente.
    - B. Tiene infinitas soluciones exactas.
    - C. Puede ser muy sensible a perturbaciones aunque tenga solución única.
    - D. El residual siempre será grande.

## B. Problemas (10 puntos)

**P1 (2.5 puntos).** Resuelve por eliminación $x+2y=4$, $2x+y=5$. Indica el rango, la solución y comprueba el residuo. (1 por eliminación, 1 por solución y rango, 0.5 por comprobación.)

**P2 (2.5 puntos).** Demuestra que $W=\{(x,y,z):x+z=2y\}$ es subespacio, encuentra una base y determina su dimensión. (1 por demostración, 1 por base, 0.5 por dimensión.)

**P3 (2.5 puntos).** Sea $A=\begin{pmatrix}1&2&0\\2&4&0\\1&2&1\end{pmatrix}$. Halla su rango, una base del núcleo y una base de la imagen. Justifica los índices pivote. (0.5 por rango, 1 por núcleo, 1 por imagen.)

**P4 (2.5 puntos).** Dos masas iguales están unidas por un resorte de constante 15 N/m sin anclaje. Fuerzas externas $(6,-6)$ N. Formula la matriz de rigidez y determina los desplazamientos si se fija $x_1+x_2=0$. Explica si existiría equilibrio para fuerzas $(6,0)$ N. (1 por ecuaciones, 1 por solución, 0.5 por explicación.)

## C. Proyecto integrador (aparte de los 20 puntos)

Selecciona calibración de sensores o tres masas con resortes (véase teoría §20). Entrega un notebook personal con problema, supuestos, matriz deducida, clasificación, bases, comprobaciones, una gráfica y discusión de límites. Rúbrica orientativa sobre 20: formulación física 4, álgebra y demostraciones 6, código reproducible y verificación 5, interpretación y presentación 5. No uses una calificación del laboratorio generado como calificación propia. La clave de A y B está al final del [cuaderno de soluciones](soluciones.ipynb).
