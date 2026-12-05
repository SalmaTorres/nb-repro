# NB-Repro

Herramienta de línea de comandos para verificar la reproducibilidad de cuadernos Jupyter (`.ipynb`), detectar errores durante su ejecución y gestionar automáticamente determinadas inconsistencias de dependencias de Python.

## Requisitos

- Python 3.12.
- pip.
- Conexión a Internet para consultar PyPI e instalar dependencias cuando sea necesario.
- Windows o Linux.

## Instalación

### 1. Obtener el proyecto

```bash
git clone <URL_DEL_REPOSITORIO>
cd nb-repro
```

### 2. Crear y activar un entorno virtual

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux (Ubuntu):**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar NB-Repro

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### 4. Comprobar la instalación

```bash
nb-repro --help
```

## ¿Qué puedo hacer con NB-Repro?

Actualmente, puedes:

- Ejecutar un notebook Jupyter o procesar los notebooks de un directorio.
- Crear un entorno virtual independiente para gestionar las dependencias de ejecución.
- Detectar errores relacionados con dependencias de Python.
- Buscar versiones compatibles de paquetes en PyPI.
- Verificar e instalar dependencias compatibles.
- Comparar los resultados obtenidos con los resultados almacenados en el notebook.
- Generar reportes JSON con información del procesamiento.

## ¿Cómo utilizarlo?

La herramienta recibe como argumento la ruta de un notebook o de un directorio de proyecto.

**Ejecutar un notebook:**

```bash
nb-repro "ruta/al/notebook.ipynb" --yes
```

**Procesar un directorio:**

```bash
nb-repro "ruta/al/proyecto" --yes
```

**Especificar dónde guardar los resultados:**

```bash
nb-repro "ruta/al/proyecto" --yes --output-dir "resultados"
```

## Opciones disponibles

| Parámetro | Descripción | Valor predeterminado |
|---|---|---:|
| `--output-dir`, `-o` | Directorio para guardar los reportes | `nb_repro_output` |
| `--yes`, `-y` | Confirma la ejecución del código del notebook | No |
| `--cell-timeout` | Tiempo máximo de ejecución por celda (segundos) | 60 |
| `--doc-timeout` | Tiempo máximo de ejecución por documento (segundos) | 300 |
| `--max-retries` | Número máximo de ciclos de reintento | 5 |
| `--network-timeout` | Tiempo máximo para operaciones de red (segundos) | 15 |
| `--max-workspace-mb` | Tamaño máximo del espacio de trabajo (MB) | 500 |
| `--rtol` | Tolerancia relativa de comparación numérica | 1e-05 |
| `--atol` | Tolerancia absoluta de comparación numérica | 1e-08 |
| `--delete-retries` | Reintentos para limpiar archivos temporales | 3 |

Para consultar la ayuda completa:

```bash
nb-repro --help
```

## Resultados

NB-Repro genera reportes en formato JSON en el directorio de salida especificado. Si no se indica uno, utiliza `nb_repro_output`.

Los reportes contienen información sobre el procesamiento, los errores detectados, las acciones realizadas y los resultados de la verificación.

## Consideraciones importantes

- La opción `--yes` autoriza la ejecución del código contenido en los notebooks.
- Los entornos virtuales aíslan las dependencias, pero no son un mecanismo de seguridad. El código se ejecuta con los permisos del usuario.
- Se recomienda utilizar notebooks de fuentes confiables.
- En esta versión está implementada la detección y gestión automática de determinadas inconsistencias relacionadas con las dependencias de Python. Los problemas de acceso a recursos y de estado del kernel todavía no están implementados.