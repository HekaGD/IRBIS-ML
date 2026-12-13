# Clase 04 · Evaluación universitaria

**20 puntos · 60–90 minutos · Meta: 14/20.** Resuelve sin consultar las soluciones. Se permite Python en la parte B, pero escribe también el razonamiento y unidades. Los resultados personales se registran de forma privada; el repositorio público solo contiene los materiales.

## Parte A. Selección múltiple (10 puntos)

Una respuesta por pregunta, 1 punto por acierto.

1. ¿Por qué se conserva el CSV crudo? A) Para ajustarlo varias veces hasta que dé el resultado deseado. B) Para auditar y reproducir transformaciones. C) Para evitar utilizar metadatos. D) Porque Pandas requiere duplicados.
2. Si una lectura es −999, ¿qué corresponde hacer? A) Tratarla siempre como cero. B) Eliminar todo el ensayo. C) Consultar el protocolo del instrumento; convertirla a ausente solo si se confirma que es código de error. D) Escalarla directamente.
3. Al sustituir m faltantes por la media de n valores observados, ¿qué ocurre con la varianza poblacional? A) Aumenta necesariamente. B) Disminuye por n/(n+m). C) Se hace exactamente cero. D) No cambia nunca.
4. ¿Qué significa que una lectura supere el límite superior de IQR? A) Se confirma un fallo. B) Debe borrarse sin inspección. C) El instrumento está calibrado. D) Es una bandera estadística que requiere interpretación.
5. ¿Cuándo debe ajustarse StandardScaler en ML supervisado? A) Con todos los datos. B) Solo con la prueba. C) Con entrenamiento y luego transformar prueba. D) Con la etiqueta objetivo como característica.
6. Un sensor nuevo aparece solo en prueba. ¿Cuál es una estrategia apropiada? A) Ajustar de nuevo el codificador con la prueba. B) Usar el vocabulario de entrenamiento y documentar la categoría desconocida. C) Asignarle la etiqueta del sensor más frecuente sin advertencia. D) Utilizar y_test para elegir código.
7. ¿Por qué separar ensayos completos? A) Para evitar compartir observaciones correlacionadas del mismo ensayo entre entrenamiento y prueba. B) Para que la prueba tenga media cero. C) Para eliminar ruido. D) Porque la regresión no admite filas.
8. Al reducir a la mitad h en la derivada central de datos con ruido independiente de igual varianza, ¿qué pasa con la desviación del término ruidoso? A) Se divide por 4. B) No cambia. C) Se divide por 2. D) Se duplica.
9. ¿Cuándo es legítima una interpolación centrada que usa un dato futuro? A) En cualquier predicción causal. B) Nunca. C) En reconstrucción retrospectiva, con esa hipótesis documentada. D) Solo si es one-hot.
10. ¿Qué devuelve curve_fit en su salida de covarianza? A) Una aproximación local de incertidumbre de parámetros bajo supuestos. B) Toda incertidumbre instrumental exacta. C) Garantía de que el modelo es verdadero. D) El conjunto de datos de prueba.

## Parte B. Problemas (10 puntos)

### 1. Calibración y escalamiento (3 puntos)

Un sensor tiene offset +0.2 °C. Las mediciones de entrenamiento son 20.2, 24.2, 28.2 °C y una medición de prueba es 32.2 °C. Corrige el offset; calcula min–max para entrenamiento y prueba, y z-score de prueba con divisor N. Explica por qué no se debe recalcular el rango en prueba.

Rúbrica: corrección de unidades y offset (1), min–max (1), z-score y argumento (1).

### 2. Interpolación y derivación (3 puntos)

En una caída libre ideal con sentido positivo hacia abajo, y(0)=0 m, y(0.5)=1.22625 m e y(1)=4.905 m. Estima y(0.25) mediante interpolación lineal y compara con y=4.905t². Usa los puntos a 0 y 1 s para estimar la velocidad a 0.5 s mediante diferencia central. Justifica el error de interpolación y por qué la derivada central es exacta aquí.

Rúbrica: interpolación (1), comparación (1), derivada y justificación (1).

### 3. Integración y preparación de datos (4 puntos)

Para F(x)=6x² N con x en m y coeficiente 6 N/m², x=[0,1,2] m, calcula el trabajo mediante trapecios, Simpson y solución analítica. Luego explica cómo prepararías los datos de 6 ensayos independientes con sensores A/B, temperatura ambiente faltante y un objetivo fuerza medido. Describe en qué orden calibrarías, dividirías, imputarías, escalarías y evaluarías.

Rúbrica: trabajo por trapecio (1), Simpson y exacta (1), división por ensayo y ajuste solo en entrenamiento (1), distinguir entradas de objetivos faltantes y comprobar calidad (1).

## Criterio de dominio

- 18–20: dominio sólido; continúa con álgebra lineal.
- 14–17: aprobado; revisa los apartados con errores.
- 0–13: refuerza auditoría, escalamiento y métodos numéricos antes de avanzar.

La [clave razonada](soluciones.ipynb) está al final del cuaderno de soluciones. No la abras hasta terminar. Registra tu nota y dudas en el aula privada.
