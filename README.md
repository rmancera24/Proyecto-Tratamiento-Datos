# Clasificación Científica de Proyectos Europeos (CORDIS)

Este repositorio contiene el desarrollo completo del proyecto de clasificación de textos científicos sobre la base de datos europea **CORDIS** (35.378 proyectos originales; **31.982 proyectos válidos** tras el filtrado a Nivel 2, correspondientes al 90,40 % del conjunto inicial, distribuidos en **6 áreas de Nivel 1** y **39 subáreas de Nivel 2**).

## Organización del repositorio

El proyecto se presenta en **dos implementaciones independientes y completas**, organizadas en sus respectivas carpetas:

* 📁 **[`version_colab/`](./version_colab/)**: Desarrollo inicial en formato cuaderno (`ProyectoDatos.ipynb`), ejecutado en Google Colab con una GPU Tesla T4.
* 📁 **[`version_local/`](./version_local/)**: Implementación modular en scripts de Python (`.py`), desarrollada y ejecutada en un equipo local para aprovechar recursos de hardware superiores (GPU dedicada local, mayor capacidad de almacenamiento y ejecución sin límites de tiempo de sesión).

---

## Motivación: ¿por qué dos versiones?

El desarrollo comenzó en **Google Colab** para prototipar rápido y validar todo el flujo de datos, el análisis exploratorio y las métricas sobre GPU en la nube. Sin embargo, las restricciones habituales de Colab (tiempos de espera, desconexiones de sesión en entrenamientos largos y gestión de caché en Drive) llevaron a crear una **segunda implementación local y modular en Python** que permite:

1. **Aprovechar hardware local dedicado:** mayor estabilidad, control total del entorno y rapidez en entrenamientos repetitivos y reentrenamientos de modelos neuronales y Transformers sin cortes de sesión.
2. **Arquitectura de software modular:** separar el pipeline en scripts independientes por apartado (`apartado_4_2.py` a `apartado_5.py`) con caché local en disco, facilitando la depuración y la reproducibilidad.
3. **Explorar decisiones metodológicas alternativas:** comparar cómo afectan al rendimiento distintas estrategias de partición de datos, preprocesamiento, balanceo de clases y elección de modelos Transformer.

---

## Diferencias de código y metodología

| Aspecto | `version_colab/` (Google Colab) | `version_local/` (PC Local) |
| :--- | :--- | :--- |
| **Estructura del código** | Cuaderno único autocontenido (`.ipynb`) con caché en Google Drive. | 5 scripts modulares (`.py`) con caché local en disco y `requirements.txt`. |
| **Partición Train / Val / Test** | `train_test_split` estratificado (70 / 15 / 15 %: 22.387 / 4.797 / 4.798). | `StratifiedGroupKFold` en 7 bloques (22.844 / 4.569 / 4.569), agrupando por texto para evitar fuga por resúmenes duplicados. |
| **Preprocesamiento** | **SpaCy (`en_core_web_sm`)**: lematización, minúsculas, stopwords y preservación de acrónimos científicos (`5G`, `CO2`, `3D`, `AI`). | Tokenizador de `TfidfVectorizer` (minúsculas y stopwords en inglés, sin lematización). |
| **TF-IDF** | `ngram_range=(1,2)`, `min_df=5`, `max_df=0.50`, `max_features=50.000`, `sublinear_tf=True`. | `ngram_range=(1,2)`, `min_df=3`, `max_df=0.95`, `max_features=30.000`, `sublinear_tf=True`. |
| **Word2Vec** | Skip-gram, **200 dims**, `min_count=5`, 10 épocas (OOV test: 3,80 %). | Skip-gram, **100 dims**, `min_count=3`, 10 épocas (OOV test: 3,35 %). |
| **Embeddings congelados** | **`bert-base-uncased`** (768 dims, `max_length=512`, trunca solo el 0,09 % de textos). | **MiniLM** (384 dims, `max_length=256`, optimizado para similitud semántica de frases). |
| **Modelos lineales (Nivel 2)** | SVM y Regresión Logística optimizados en **PyTorch en GPU** para acelerar la búsqueda de hiperparámetros; `scikit-learn` en Nivel 1 y Extensión. | **`scikit-learn` directo**: `OneVsRestClassifier(LogisticRegression(solver="liblinear"))`. |
| **Balanceo de clases** | Evalúa `class_weight="balanced"` vs. `None` en validación (suele ganar `balanced` en Macro-F1). | Sin ponderación de clases (`class_weight=None`). |
| **Fine-Tuning Transformer** | **`bert-base-uncased`**, `max_length=512`, `lr=2e-5`, 3 épocas, `fp16=True`. | **`distilbert-base-uncased`**, `max_length=256`, `lr=5e-5`, 3 épocas. |
| **Análisis de errores** | Incluye evaluación sobre **etiquetas descartadas** (53,63 % de los errores → Accuracy relajada del **77,34 %**), proyectos inequívocos vs. multietiqueta, Bootstrap y McNemar. | Análisis de confusiones entre subáreas hermanas vs. áreas distintas y comparación exhaustiva de todos los modelos en Nivel 1 y Nivel 2. |
| **Extensión (Metadatos)** | Compara Metadatos (`LogReg` y `HistGB`) vs. `BERT-Frozen` vs. Fusión (`BERT-Frozen + Metadatos`). | Compara Metadatos vs. `TF-IDF` vs. Combinado (`TF-IDF + Metadatos`) con intervalos de confianza al 95 %. |

---

## Comparativa de resultados (Conjunto de Test)

### Nivel 2 (39 subáreas científicas)

| Modelo / Representación | `version_colab/` (Acc / Macro-F1) | `version_local/` (Acc / Macro-F1) |
| :--- | :---: | :---: |
| **Baseline mayoritaria** | 0,1084 / 0,0050 | 0,1083 / 0,0050 |
| **Regresión Logística + TF-IDF** | 0,5115 / **0,3824** | 0,5356 / 0,3588 |
| **LinearSVC + TF-IDF** | 0,5294 / 0,3768 | — |
| **MLP (PyTorch) + TF-IDF** | 0,4912 / 0,3435 | 0,5224 / 0,3650 |
| **Modelo lineal + Word2Vec** | 0,4514 / 0,3015 | 0,4535 / 0,2816 |
| **Modelo lineal + Transformer congelado** | 0,3993 / 0,2959 (BERT) | 0,4769 / 0,3148 (MiniLM) |
| **Fine-tuning Transformer** | **0,5717** / 0,3241 (BERT-base) | **0,5522** / **0,3918** (DistilBERT) |

### Nivel 1 (6 grandes áreas) y Extensión (Metadatos)

* **Nivel 1:** En ambas implementaciones el rendimiento sube notablemente al reducir la granularidad. En `version_colab/`, `TF-IDF` lidera con **0,6840 de Accuracy** (0,6308 Macro-F1); en `version_local/`, `RL + TF-IDF` (0,6956 Acc / 0,6263 Macro-F1) y `DistilBERT` (0,6962 Acc / 0,6258 Macro-F1) empatan en la cima.
* **Metadatos vs. Texto:** Ambas versiones confirman la misma conclusión científica: los metadatos administrativos por sí solos apenas superan el baseline (~15 % de Accuracy frente al 10,8 % mayoritario), demostrando que casi toda la señal discriminativa reside en el texto del resumen.

---

## Conclusiones clave de la comparativa

1. **Impacto del balanceo de clases:** En `version_colab/`, el uso de `class_weight="balanced"` en `TF-IDF + LogReg` impulsa el Macro-F1 hasta **0,3824** a costa de perder algo de Accuracy, mientras que `BERT Fine-Tuned` (sin pesos de clase y con `lr=2e-5`) logra la mayor Accuracy global (**0,5717**) pero penaliza las clases muy minoritarias. En `version_local/`, `DistilBERT` con `lr=5e-5` consigue el mejor equilibrio global (**0,3918 de Macro-F1** y **0,5522 de Accuracy**).
2. **Representaciones congeladas:** Los embeddings congelados de `MiniLM` (entrenado para similitud semántica) superan al *mean pooling* de `bert-base-uncased` congelado, aunque en ambos casos el texto disperso (**TF-IDF**) sigue siendo extremadamente competitivo por la alta especificidad del vocabulario científico.
3. **Naturaleza multietiqueta del problema:** Como demuestra el análisis de errores de `version_colab/`, más de la mitad de los errores estrictos (**53,63 %**) corresponden en realidad a etiquetas secundarias válidas del proyecto que fueron descartadas al simplificar el problema a clasificación multiclase, elevando la Accuracy relajada al **77,34 %**.

---

## Cómo ejecutar el proyecto

> **Nota sobre los datos:** Por tamaño y buenas prácticas, los archivos originales de CORDIS (`projects.xlsx` y `SciVocCodes.xlsx`) no están subidos al repositorio. Antes de ejecutar cualquiera de las dos versiones, debes descargar ambos archivos y colocarlos en la ruta indicada abajo.

---

### Opción A: Ejecutar `version_colab/` (Google Colab)

1. **Preparar Google Drive:**
   * Crea una carpeta llamada `Proyecto_H2020` en la raíz de tu Google Drive (`/MyDrive/Proyecto_H2020`).
   * Sube dentro de esa carpeta los dos archivos originales: `projects.xlsx` y `SciVocCodes.xlsx`.
2. **Abrir el cuaderno en Colab:**
   * Sube o abre `version_colab/ProyectoDatos.ipynb` en [Google Colab](https://colab.research.google.com/).
3. **Activar la GPU:**
   * En el menú superior ve a **Entorno de ejecución → Cambiar tipo de entorno de ejecución** y selecciona **GPU T4** (acelerador de hardware).
4. **Ejecutar el pipeline:**
   * Ejecuta las celdas secuencialmente (**Entorno de ejecución → Ejecutar todas**).
   * La primera celda instalará automáticamente las dependencias (`gensim`, `wordcloud`, `transformers`, `datasets`, `accelerate`, `spacy`, `en_core_web_sm`, `openpyxl`, etc.) y montará tu Google Drive.
   * El cuaderno guarda automáticamente los resultados intermedios en `Proyecto_H2020/cache/` (para no repetir cálculos si se reinicia la sesión) y las gráficas finales en `Proyecto_H2020/figures/`.

---

### Opción B: Ejecutar `version_local/` (Windows 11 · PowerShell · Python 3.11)

> **Entorno de referencia:** Probado en Windows 11 con Python 3.11 y una GPU **NVIDIA GeForce RTX 5070 Ti** (`torch==2.9.1+cu128` para PyTorch/DistilBERT y DirectML para MiniLM). También es totalmente ejecutable **sin GPU (solo CPU)**.

#### 1. Clonar el repositorio y comprobar los archivos
Abre la terminal de PowerShell en la carpeta del proyecto (`version_local/`):

```powershell
git clone [https://github.com/rmancera24/Proyecto-Tratamiento-Datos.git](https://github.com/rmancera24/Proyecto-Tratamiento-Datos.git)
cd Proyecto-Tratamiento-Datos\version_local
```

Coloca los archivos originales (`projects.xlsx` y `SciVocCodes.xlsx`) dentro de una subcarpeta `datos/` y comprueba que todo está en su sitio (las tres líneas deben devolver `True`):

```powershell
Test-Path .\main.py
Test-Path .\datos\projects.xlsx
Test-Path .\datos\SciVocCodes.xlsx
```

#### 2. Crear el entorno virtual e instalar dependencias
Define la ruta al Python del entorno (ejecuta esta línea cada vez que abras una terminal nueva):

```powershell
$py = ".\.venv\Scripts\python.exe"
```

Crea el entorno virtual con Python 3.11 e instala las dependencias según tu hardware:

* **Si tienes GPU NVIDIA (CUDA 12.8):**
  ```powershell
  py -3.11 -m venv .venv
  & $py -m pip install --upgrade pip
  & $py -m pip install torch==2.9.1 --index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128)
  & $py -m pip install -r .\requirements.txt
  & $py -m pip check
  ```

* **Si NO tienes GPU (instalación solo CPU):**
  ```powershell
  py -3.11 -m venv .venv
  & $py -m pip install --upgrade pip
  & $py -m pip install -r .\requirements.txt
  & $py -m pip check
  ```

*(Nota: los comandos con `& $py` usan directamente el Python de `.venv`, por lo que funcionan tanto si el entorno está activado como si no.)*

#### 3. Comprobar la GPU *(opcional; saltar si ejecutas solo en CPU)*
Verifica que PyTorch detecta CUDA (para la red neuronal y DistilBERT):

```powershell
& $py -c "import torch; print(torch.__version__); print(torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda'))"
```

Verifica MiniLM con DirectML (la primera ejecución requiere conexión a internet para descargar los modelos):

```powershell
& $py .\apartado_4_2.py transformer --dispositivo gpu --prueba
```
Debe aparecer: `Prueba correcta: GPU | Dimensión: 384`.

#### 4. Ejecutar TODO el proyecto
El script `main.py` lanza todas las etapas en orden: **4.1** (análisis y etiquetas) → **4.2** (TF-IDF, Word2Vec, MiniLM) → **4.3** (entrenamiento y test en 39 clases) → **4.4** (6 clases y evaluación comparativa) → **5** (texto y metadatos).

* **Ejecución con GPU (recomendado si dispones de GPU):**
  ```powershell
  & $py .\main.py todo --dispositivo gpu
  ```
  *(TF-IDF, Word2Vec y la Regresión Logística se ejecutan en CPU; las redes neuronales, MiniLM y el fine-tuning de DistilBERT usan la GPU).*

* **Ejecución con detección automática (usa GPU si está disponible y, si no, CPU):**
  ```powershell
  & $py .\main.py todo --dispositivo auto
  ```

* **Ejecución íntegra en CPU (sin usar GPU):**
  ```powershell
  & $py .\main.py todo --dispositivo cpu
  ```

> **Uso de varios hilos en CPU:** Al ejecutar en CPU, PyTorch, NumPy, ONNX Runtime y Scikit-learn aprovechan automáticamente múltiples hilos del procesador (salvo Word2Vec, que fija `workers=1` de forma intencionada para garantizar reproducibilidad exacta con la semilla). Si quieres limitar o fijar explícitamente el número de hilos de CPU en PowerShell (por ejemplo, a 8 hilos) para no saturar el equipo, define estas variables justo antes de ejecutar `main.py`:
> ```powershell
> $env:OMP_NUM_THREADS = "8"
> $env:MKL_NUM_THREADS = "8"
> & $py .\main.py todo --dispositivo cpu
> ```

#### 5. Comprobar el final y consultar los resultados
Al terminar, comprueba que el código de salida es `0` (sin errores):

```powershell
$LASTEXITCODE
```

Para inspeccionar las tablas finales en la terminal y abrir el informe PDF de la extensión:

```powershell
Import-Csv .\resultados_4_3\comparacion_test.csv | Format-Table -AutoSize
Import-Csv .\resultados_4_4\comparacion_niveles.csv | Format-Table -AutoSize
Import-Csv .\resultados_5\test.csv | Format-Table -AutoSize
Invoke-Item .\resultados_5\Informe_CORDIS_5.pdf
```
