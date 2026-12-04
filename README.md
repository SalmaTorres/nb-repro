# NB-Repro

Herramienta de lÃƒÂ­nea de comandos para verificar la reproducibilidad de cuadernos Jupyter (`.ipynb`), detectar errores durante su ejecuciÃƒÂ³n y gestionar automÃƒÂ¡ticamente determinadas inconsistencias de dependencias de Python.

## Requisitos

- Python 3.12 o superior.
- pip.
- ConexiÃƒÂ³n a Internet para consultar PyPI e instalar dependencias cuando sea necesario.
- Windows o Linux.

## InstalaciÃƒÂ³n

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
python -m pip install -e .
```

### 4. Comprobar la instalaciÃƒÂ³n

```bash
nb-repro --help
```

## Ã‚Â¿QuÃƒÂ© puedo hacer con NB-Repro?

Actualmente, puedes:

- Ejecutar un notebook Jupyter o procesar los notebooks de un directorio.
- Crear un entorno virtual aislado para la ejecuciÃƒÂ³n.
- Detectar errores relacionados con dependencias de Python.
- Buscar versiones compatibles de paquetes en PyPI.
- Verificar e instalar dependencias compatibles.
- Comparar los resultados obtenidos con los resultados almacenados en el notebook.
- Generar reportes JSON con informaciÃƒÂ³n del procesamiento.

## Ã‚Â¿CÃƒÂ³mo utilizarlo?

La herramienta recibe como argumento la ruta de un notebook o de un directorio de proyecto.

**Ejecutar un notebook:**

```bash
nb-repro "ruta/al/notebook.ipynb" --yes
```

**Procesar un directorio:**

```bash
nb-repro "ruta/al/proyecto" --yes
```

**Especificar dÃƒÂ³nde guardar los resultados:**

```bash
nb-repro "ruta/al/proyecto" --yes --output-dir "resultados"
```

## Opciones disponibles

| ParÃƒÂ¡metro | DescripciÃƒÂ³n | Valor predeterminado |
|---|---|---:|
| `--output-dir`, `-o` | Directorio para guardar los reportes | `nb_repro_output` |
| `--yes`, `-y` | Confirma la ejecuciÃƒÂ³n del cÃƒÂ³digo del notebook | No |
| `--cell-timeout` | Tiempo mÃƒÂ¡ximo de ejecuciÃƒÂ³n por celda (segundos) | 60 |
| `--doc-timeout` | Tiempo mÃƒÂ¡ximo de ejecuciÃƒÂ³n por documento (segundos) | 300 |
| `--max-retries` | NÃƒÂºmero mÃƒÂ¡ximo de ciclos de reintento | 5 |
| `--network-timeout` | Tiempo mÃƒÂ¡ximo para operaciones de red (segundos) | 15 |
| `--max-workspace-mb` | TamaÃƒÂ±o mÃƒÂ¡ximo del espacio de trabajo (MB) | 500 |
| `--rtol` | Tolerancia relativa de comparaciÃƒÂ³n numÃƒÂ©rica | 1e-05 |
| `--atol` | Tolerancia absoluta de comparaciÃƒÂ³n numÃƒÂ©rica | 1e-08 |
| `--delete-retries` | Reintentos para limpiar archivos temporales | 3 |

Para consultar la ayuda completa:

```bash
nb-repro --help
```

## Resultados

NB-Repro genera reportes en formato JSON en el directorio de salida especificado. Si no se indica uno, utiliza `nb_repro_output`.

Los reportes contienen informaciÃƒÂ³n sobre el procesamiento, los errores detectados, las acciones realizadas y los resultados de la verificaciÃƒÂ³n.

## Consideraciones importantes

- La opciÃƒÂ³n `--yes` autoriza la ejecuciÃƒÂ³n del cÃƒÂ³digo contenido en los notebooks.
- Los entornos virtuales aÃƒÂ­slan las dependencias, pero no son un mecanismo de seguridad. El cÃƒÂ³digo se ejecuta con los permisos del usuario.
- Se recomienda utilizar notebooks de fuentes confiables.
- La gestiÃƒÂ³n automÃƒÂ¡tica de dependencias estÃƒÂ¡ implementada; otros tipos de inconsistencias contemplados en el proyecto todavÃƒÂ­a no estÃƒÂ¡n disponibles.
