# Clase 12 · Evaluación universitaria

**20 puntos · 90 minutos · Meta de dominio: 14/20.** Primero resuelve sin consultar las respuestas. Se evalúan razonamiento, hipótesis, cálculo y comprobaciones, no solo el número final. Puedes usar Python para verificar después del desarrollo analítico. No registres una nota ficticia.

## Parte A. Conceptos (4 puntos)

Cada pregunta vale 1 punto: 0.5 por respuesta y 0.5 por justificación.

1. En un mínimo restringido regular en frontera, ¿qué debe cumplirse? (a) Gradiente libre cero siempre; (b) KKT bajo regularidad; (c) todos los multiplicadores iguales a cero; (d) Hessiano siempre singular.
2. Para minimización con $g\le0$, ¿qué signo tiene su multiplicador? (a) $\lambda\ge0$; (b) $\lambda\le0$; (c) cualquiera sin condición; (d) estrictamente positivo siempre.
3. ¿Qué se garantiza de la brecha entre un valor primal factible y una cota dual factible? (a) Es siempre cero; (b) es no negativa y acota el exceso de objetivo; (c) es negativa; (d) es la distancia entre parámetros.
4. En Adam, $v_t$ es (a) el Hessiano; (b) la varianza centrada exacta; (c) una media exponencial de cuadrados de gradientes; (d) la media de los parámetros.

## Parte B. Desarrollo (10 puntos)

5. (4 puntos) Minimiza $f(x,y)=\tfrac12[(x-3)^2+(y-1)^2]$ con $x+y=2$, $x,y\ge0$. Formula el Lagrangiano, resuelve las KKT, identifica restricciones activas y prueba optimalidad global. Calcula el valor y el gradiente proyectado en el candidato.
6. (3 puntos) Para $g_1=3,g_2=-2$, $\beta_1=.9$, $\beta_2=.99$, $\eta=.1$, deriva y calcula los dos desplazamientos de Adam con $m_0=v_0=0$ y $\epsilon$ despreciable. Explica por qué la corrección inicial no elimina todos los sesgos en entrenamiento.
7. (3 puntos) Proyecta $z=(.2,1.1,-.3)$ sobre el simplex. Prueba la factibilidad y la condición variacional mediante los vértices. Explica la diferencia con normalizar la parte positiva.

## Parte C. Aplicación física (6 puntos)

8. Una medición espectral $b=Aq+\varepsilon$ tiene dos columnas de $A$ casi iguales. Las fracciones son no negativas y suman uno. (a, 2 puntos) Formula un problema regularizado con $\alpha>0$, deriva gradiente y Hessiano y demuestra unicidad. (b, 2 puntos) Implementa descenso proyectado utilizando $\eta=1/\lambda_{\max}(A^TA+\alpha I)$ con datos sintéticos y semilla fija; verifica factibilidad y reporta el mapeo de gradiente. (c, 2 puntos) Compara con otro experimento de columnas bien separadas, usando prueba independiente, e interpreta errores físicos y predictivos. No ajustes parámetros mirando el conjunto de prueba.

## Clave y rúbrica (consultar después)

1. b: KKT es necesaria bajo una cualificación de restricciones, no toda derivada libre debe anularse. 2. a: la relajación lagrangiana de $g\le0$ usa multiplicadores no negativos; el cero es válido. 3. b: dualidad débil implica $d\le p^*\le f(x)$. 4. c: no se resta el cuadrado de la media, por lo que no se trata de varianza centrada.

5. Escribe $\mathcal L=f+\nu(x+y-2)-\lambda_1x-\lambda_2y$. (1 punto) El óptimo es $(2,0)$, con $\nu=1$, $\lambda=(0,0)$: la segunda restricción de positividad es activa aunque su multiplicador sea cero. (1 punto) Gradiente $(-1,-1)$, estacionariedad y complementariedad verificadas. (1 punto) $f=1$, convexidad estricta y KKT suficiente, $P_C((2,0)-\eta(-1,-1))=(2,0)$ para todo $\eta>0$ y por tanto mapeo cero. (1 punto)

6. Primeros momentos $m_1=.3,v_1=.09$, corregidos $3,9$, primer desplazamiento $-.1$. (1 punto) $m_2=.07,v_2=.1291$, corregidos $.07/.19$ y $.1291/.0199$, segundo desplazamiento aproximadamente $-0.014465$. (1 punto) Corrección bajo momentos marginales constantes, no elimina no estacionariedad ni sesgo de cocientes. (1 punto)

7. Orden: $1.1,.2,-.3$; umbral $(1.1+.2-1)/2=.15$ y $p=(.05,.95,0)$. (1 punto) Suma uno, no negatividad; $z-p=(.15,.15,-.3)$ y $(z-p)^T(e_j-p)$ es $0,0,-.45$; el simplex es su envolvente convexa. (1 punto) La normalización positiva produce aproximadamente $(.15385,.84615,0)$, que no minimiza la distancia euclidiana. (1 punto)

8. (a) $F=\|Aq-b\|^2/2+\alpha\|q\|^2/2$, gradiente $A^T(Aq-b)+\alpha q$, Hessiano $A^TA+\alpha I\succ0$; simplex compacto no vacío y estricta convexidad implican existencia y unicidad. (2 puntos: formulación 0.5, derivadas 0.5, prueba 1). (b) Semilla y datos reproducibles (0.5), actualización correcta (0.5), prueba factible y diagnóstico cuantitativo $G_\eta$ (1). (c) división independiente y comparación (1), interpretar casi-núcleo tangente y diferencia entre predicción y estimación (1). El laboratorio F proporciona un ejemplo verificable, no un resultado obligatorio para otras semillas. Valora los supuestos y no premies una pérdida baja que viole restricciones.

**Registro:** anota tu calificación real y qué demostraciones requieren repaso en `progreso.md`. Si obtienes menos de 14, vuelve a los apartados 4–10 y 13–18. Los resultados simulados no sustituyen evidencia experimental.
