# Guía de instalación y publicación

## 1. Preparar Windows

Instala [Python](https://www.python.org/downloads/) (3.12 de 64 bits como base), [Git](https://git-scm.com/downloads/win), [VS Code](https://code.visualstudio.com/) y [Node.js](https://nodejs.org/) 22 LTS o una versión LTS compatible. Node facilita la ejecución de MyST. En VS Code añade las extensiones Python y Jupyter de Microsoft. Verifica en una terminal nueva:

```powershell
py -3.12 --version
git --version
node --version
```

## 2. Abrir el proyecto

Extrae el ZIP a una carpeta, por ejemplo `C:\Cursos\IRBIS-ML`. En VS Code: File > Open Folder; elige la carpeta que contiene `myst.yml`. Abre Terminal > New Terminal. Ejecuta:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/verificar.py
```

Se usa el ejecutable del entorno directamente para no depender de la política de ejecución de PowerShell. Selecciona `.venv\Scripts\python.exe` en Python: Select Interpreter.

## 3. Ver el libro localmente

```powershell
.\.venv\Scripts\jupyter.exe book start
```

Alternativa: `.\.venv\Scripts\jupyter-book.exe start`. Acepta la descarga de la plantilla si se solicita. Abre la URL que muestre la terminal (habitualmente localhost:3000). Para detener, Ctrl+C. Para compilar HTML estático:

```powershell
.\.venv\Scripts\jupyter.exe book build --html
```

El sitio compilado queda en `_build/html`. La primera compilación necesita conexión para descargar componentes. El sitio publicado presenta los notebooks y sus resultados guardados; para ejecutar Python, abre el notebook en VS Code o JupyterLab:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Selecciona el kernel del entorno y ejecuta Run All. Los cuadernos de ejercicios contienen actividades para completar; los de soluciones y laboratorio contienen código resuelto.

## 4. Crear el repositorio

En [GitHub](https://github.com/new), crea `IRBIS-ML`, público solo si deseas compartir los apuntes. Con GitHub Free, la publicación de Pages desde un repositorio público es la ruta prevista. Si prefieres privacidad, conserva el libro local y usa un repositorio privado sin publicar Pages, salvo que tu plan y configuración permitan el acceso deseado. No añadas README, licencia ni gitignore al crear el repositorio remoto vacío.

En terminal, dentro de la carpeta local:

```powershell
git init -b main
git add .
git status
git commit -m "Inicializar curso IRBIS ML"
git remote add origin https://github.com/TU-USUARIO/IRBIS-ML.git
git push -u origin main
```

Sustituye TU-USUARIO por tu cuenta real. Si Git pide identidad, configura `git config --global user.name "Tu nombre"` y `git config --global user.email "Tu correo"` (puedes usar el correo noreply de GitHub). Autentícate con el navegador si Git Credential Manager lo solicita. No guardes contraseñas ni tokens en el repo. Antes de hacer commit revisa `git status` para excluir datos personales y libros.

## 5. Publicar con GitHub Pages

El ZIP ya contiene `.github/workflows/deploy.yml`. En el repositorio abre Settings > Pages > Build and deployment > Source > GitHub Actions. Luego Actions > Publicar IRBIS ML > Run workflow, si el primer push se realizó antes de activar Pages. Cuando termine correctamente, Settings > Pages mostrará la dirección real (normalmente `https://TU-USUARIO.github.io/IRBIS-ML/`). No se crea ninguna página pública hasta que tú hagas estos pasos.

## 6. Actualizar el curso

Cada clase nueva añade un directorio `clase-NN` con teoría, laboratorio, ejercicios, soluciones, evaluación y referencias. Regístrala en `myst.yml` y actualiza `progreso.md`. Comprueba el libro local y después:

```powershell
git add .
git commit -m "Añadir clase 03: NumPy"
git push
```

El workflow vuelve a compilar el sitio. Si colaboramos desde ChatGPT, abre un chat nuevo por clase y entrega el registro de progreso y el repositorio o los archivos pertinentes. Puedes conectar GitHub para consultar contenido si tu cuenta lo permite; no se presupone permiso de escritura.

## 7. Solución de problemas

- `py` no reconocido: comprueba la instalación de Python y reinicia VS Code.
- `ModuleNotFoundError`: verifica el intérprete y vuelve a instalar dependencias dentro de `.venv`.
- `jupyter book` no reconocido: ejecuta `jupyter-book.exe` del entorno, comprueba `pip show jupyter-book` y que sea versión 2.x.
- Notebook sin kernel: selecciona `.venv` en VS Code; si hace falta ejecuta `.\.venv\Scripts\python.exe -m ipykernel install --user --name irbis-ml --display-name "Python (IRBIS ML)"`.
- Pages falla: revisa Actions > ejecución fallida > logs; comprueba permisos y Source = GitHub Actions.
- La web no ejecuta Python en vivo: abre el notebook local. La interactividad de simuladores requiere una implementación web aparte.

Referencias: [instalación Jupyter Book 2](https://jupyterbook.org/stable/get-started/install/), [navegación](https://jupyterbook.org/stable/authoring/table-of-contents/), [publicación](https://jupyterbook.org/stable/get-started/publish/), [MyST GitHub Pages](https://mystmd.org/guide/deployment-github-pages), [GitHub Pages](https://docs.github.com/en/pages).
