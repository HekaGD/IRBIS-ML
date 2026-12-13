# Evaluación — Clase 24

**Duración sugerida: 90 minutos. Calificación: 20 puntos.** Resuelve sin consultar las soluciones. Justifica los supuestos y conserva unidades cuando corresponda. No se registra automáticamente ninguna calificación.

## Preguntas

1. **Bayes y riesgo (4 puntos).** Un detector presenta sensibilidad 0.8, tasa de falsas alarmas 0.1 y prevalencia 0.05. Calcula la posterior de evento dado alarma. Si omitir un evento cuesta 4 veces más que una falsa alarma, ¿qué decisión minimiza el riesgo condicional? Explica por qué duplicar la misma alarma no cambia la posterior correcta.
2. **Naive Bayes (4 puntos).** Dos clases equiprobables presentan conteos Bernoulli de dos indicadores: clase 0, (0, 3) en cinco registros; clase 1, (4, 2) en cinco registros. Supón independencia condicional. Obtén probabilidades suavizadas con Laplace, discriminantes y posterior de clase 1 para (1,0). Explica la hipótesis de independencia.
3. **LDA (4 puntos).** Medias (0,0) y (2,2), covarianza común diag(4,1), priors iguales. Deriva pesos e intercepto, frontera y posterior en (2,1). Explica qué término se cancela al expandir las gaussianas.
4. **QDA y regularización (4 puntos).** Dos normales bivariadas con medias cero y covarianzas I y 9I, priors iguales. Deduce la frontera radial y explica por qué el determinante no puede omitirse. Si una clase tiene diez registros y veinte características, calcula la cota de rango y propone una contracción.
5. **Validación experimental (4 puntos).** Se registran 20 ventanas por cada una de 30 plantas, con tratamiento asignado por planta. Especifica una división de entrenamiento, validación y prueba por grupos, dos métricas probabilísticas y una de discriminación; explica cómo seleccionar la contracción sin fuga. Distingue generalización a nuevas ventanas y nuevas plantas.

---

## Clave y rúbrica (consultar al finalizar)

1. Numerador 0.04; denominador 0.135; posterior 0.296296 (2 puntos). Umbral 1/5, activar alarma (1). La copia es determinista y no añade información (1).
2. Clase 0: (1/7,4/7); clase 1: (5/7,3/7) (1). Masas para (1,0): 3/49 y 20/49 (1). Los discriminantes son logaritmos de 3/98 y 20/98, posterior 20/23 (1). La factorización es dentro de clase, no marginal (1).
3. Pesos (0.5,2), intercepto −2.5 (2). Frontera 0.5x1+2x2=2.5; logit 0.5 en (2,1), posterior 0.622459 (1). Se cancelan la forma cuadrática común y el logdet (1).
4. Logit clase ancha = −log9 + (4/9)r², frontera r²=9log9/4 (2). El logdet penaliza volumen (1). Rango máximo 9; contracción positiva hacia identidad escalada si la traza es positiva (1).
5. División por plantas completas, tratamientos representados (1); Brier y log-loss, AUC si ambas clases presentes (1); ajuste de todo el preprocesamiento y gamma en validación, prueba reservada (1); distinguir objetivos de generalización (1).

## Proyecto complementario

Realiza el proyecto del apartado 19 de la teoría. Rúbrica independiente de 20 puntos: modelo físico y supuestos (4), implementación reproducible y controles numéricos (4), separación por grupos sin fuga (4), métricas y figuras interpretadas (4), discusión de limitaciones y propuestas experimentales (4). Las calificaciones de evaluación y proyecto se registran manualmente en el registro de progreso.
