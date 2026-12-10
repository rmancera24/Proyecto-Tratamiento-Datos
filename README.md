# Clasificación Científica de Proyectos Europeos (CORDIS)

Informe técnico y repositorio del proyecto de **Tratamiento de Datos**, centrado en la clasificación automática de proyectos de investigación financiados por la Unión Europea (base de datos **CORDIS**) según la taxonomía científica **EuroSciVoc**.

---

## 1. Descripción del problema y del conjunto de datos

El objetivo del proyecto es predecir la disciplina científica de un proyecto europeo a partir de su descripción textual (título y resumen/objetivo) y evaluar hasta qué punto los metadatos administrativos (presupuesto, financiación de la UE, duración y países participantes) aportan señal discriminativa adicional.

- **Conjunto de datos original:** 35.378 proyectos de investigación (`projects.xlsx`) asociados a códigos de la taxonomía jerárquica **EuroSciVoc** (`SciVocCodes.xlsx`).
- **Filtrado y etiquetado:** Tras descartar registros sin texto útil o sin código válido de Nivel 2, el conjunto final consta de **31.982 proyectos válidos** (90,40 % del total), clasificados en:
  - **Nivel 1:** 6 grandes áreas científicas (*natural sciences*, *engineering and technology*, *social sciences*, *medical and health sciences*, *humanities*, *agricultural sciences*).
  - **Nivel 2:** 39 subáreas científicas específicas.
- **Desafíos principales del problema:**
  1. **Fuerte desbalanceo de clases:** En Nivel 2, la clase mayoritaria (*biological sciences*, ~10,8 % de los proyectos) supera en más de un orden de magnitud a las disciplinas minoritarias.
  2. **Naturaleza intrínsecamente multietiqueta:** Muchos proyectos europeos son interdisciplinares y poseen varios códigos EuroSciVoc. Al formular la tarea como clasificación multiclase (una sola etiqueta principal por proyecto), una parte importante de los errores estrictos corresponde a disciplinas secundarias válidas.

### Análisis Exploratorio de Datos (EDA)

| Distribución de clases (Nivel 1) | Distribución de clases (Nivel 2) |
| :---: | :---: |
| ![Distribución Nivel 1](01_Collab_Notebook/figures/eda_dist_nivel1.png) | ![Distribución Nivel 2](01_Collab_Notebook/figures/eda_dist_nivel2.png) |

| Estadísticas de longitud de texto | Términos más frecuentes (WordCloud) |
| :---: | :---: |
| ![Estadísticas EDA](01_Collab_Notebook/figures/eda_estadisticas.png) | ![Nube de palabras](01_Collab_Notebook/figures/eda_wordcloud.png) |

---

## 2. Organización del repositorio y motivación de las dos implementaciones

El proyecto comenzó desarrollándose íntegramente en un cuaderno de **Google Colab** (`01_Collab_Notebook/`). Sin embargo, durante la fase de experimentación surgieron dos cuellos de botella claros:
1. **Tiempos de ejecución y límites de sesión:** El cálculo de embeddings y el *fine-tuning* de modelos Transformer en la GPU gratuita de Colab resultaban lentos y propensos a desconexiones.
2. **Dificultad de integración en equipo:** Trabajar varias personas en paralelo sobre un único archivo `.ipynb` complicaba la fusión de cambios y el control de versiones.

Para resolver ambos problemas, se decidió **aprovechar la infraestructura local disponible (GPU dedicada)** creando una segunda implementación modular en scripts de Python (`02_Local_python/`). Esto no solo aceleró drásticamente el entrenamiento de los modelos más pesados, sino que además permitió **contrastar cómo afectan distintas decisiones metodológicas** (partición agrupada vs. estratificada, preprocesamiento con SpaCy vs. tokenizador estándar, balanceo de clases y arquitectura Transformer) sobre el mismo problema.

~~~text
Proyecto-Tratamiento-Datos/
├── README.md                  # Informe completo del proyecto y guía de reproducción
├── .gitignore                 # Exclusión de datos originales, entornos y pesos binarios
├── 01_Collab_Notebook/        # Versión 1: Cuaderno autocontenido en Google Colab
│   ├── ProyectoDatos.ipynb
│   ├── figures/               # Gráficas finales (EDA, curvas, comparativas, matriz)
│   └── tablas/                # Tabla resumen de métricas en Nivel 2
└── 02_Local_python/           # Versión 2: Pipeline modular en Python (GPU local)
    ├── main.py                # Orquestador del pipeline completo (4.1 a 5)
    ├── apartado_4_2.py        # Particiones agrupadas y representaciones
    ├── apartado_4_3.py        # Entrenamiento, validación y test (Nivel 2)
    ├── apartado_4_4.py        # Evaluación Nivel 1 vs. Nivel 2 y análisis de errores
    ├── apartado_5.py          # Extensión: aportación del texto vs. metadatos
    ├── requirements.txt       # Dependencias exactas
    ├── Figuras/               # Gráficas del EDA (Apartado 4.1)
    ├── Tablas/                # Tablas resumen del EDA (Apartado 4.1)
    └── Resultados/            # Salidas ligeras organizadas por apartado (4_2 a 5)
~~~

---

## 3. Metodología

En ambas implementaciones se garantiza un **protocolo estricto sin fuga de datos (*data leakage*)**: todo el preprocesamiento (vocabulario TF-IDF, escaladores, imputación por mediana y selección de hiperparámetros) se ajusta exclusivamente sobre el conjunto de entrenamiento y se evalúa en validación, reservando el conjunto de test únicamente para la evaluación final.

| Aspecto metodológico | `01_Collab_Notebook/` (Google Colab) | `02_Local_python/` (PC Local) |
| :--- | :--- | :--- |
| **Partición Train / Val / Test** | `train_test_split` estratificado (70 / 15 / 15 %: 22.387 / 4.797 / 4.798). | `StratifiedGroupKFold` en 7 bloques (22.844 / 4.569 / 4.569), agrupando por texto normalizado para evitar fuga por resúmenes duplicados. |
| **Preprocesamiento** | **SpaCy (`en_core_web_sm`)**: lematización, minúsculas, stopwords y preservación de acrónimos científicos (`5G`, `CO2`, `3D`, `AI`). | Tokenizador de `TfidfVectorizer` (minúsculas y stopwords en inglés, sin lematización). |
| **TF-IDF** | Unigramas y bigramas, `min_df=5`, `max_df=0.50`, `max_features=50.000`, `sublinear_tf=True`. | Unigramas y bigramas, `min_df=3`, `max_df=0.95`, `max_features=30.000`, `sublinear_tf=True`, norma L2. |
| **Word2Vec** | Skip-gram, **200 dims**, `min_count=5`, 10 épocas (OOV en test: 3,80 %). | Skip-gram, **100 dims**, `min_count=3`, 10 épocas (OOV en test: 3,35 %). |
| **Embeddings congelados** | **`bert-base-uncased`** (768 dims, `max_length=512`, trunca solo el 0,09 % de textos). | **MiniLM** (384 dims, `max_length=256`, optimizado para similitud semántica). |
| **Modelos clásicos y redes** | Regresión Logística, LinearSVC y MLP en **PyTorch (GPU)**; `scikit-learn` en Nivel 1 y Extensión. | `OneVsRestClassifier(LogisticRegression(solver="liblinear"))` y MLP en **PyTorch (GPU)**. |
| **Búsqueda de hiperparámetros** | Grid sobre regularización (`C`), `class_weight` (`balanced` vs. `None`), tasa de aprendizaje y dropout, seleccionando por **Macro-F1** en validación. | Grid sobre `C` (`[0.1, 1, 10]`), arquitectura/regularización de MLP y tasa de aprendizaje en validación por **Macro-F1** (desempate por Accuracy). |
| **Fine-Tuning Transformer** | **`bert-base-uncased`**, `max_length=512`, `lr=2e-5`, 3 épocas, `fp16=True`. | **`distilbert-base-uncased`**, `max_length=256`, `lr=5e-5`, 3 épocas. |

---

## 4. Resultados experimentales y discusión

### 4.1. Curvas de aprendizaje y validación

El seguimiento de las curvas de entrenamiento y validación permitió detectar el punto óptimo de convergencia y evitar el sobreajuste (*overfitting*) tanto en las redes neuronales densas (MLP) como en el ajuste fino de los modelos Transformer.

| Curvas de aprendizaje MLP (`01_Collab_Notebook`) | Curva de validación DistilBERT (`02_Local_python`) |
| :---: | :---: |
| ![Curvas MLP](01_Collab_Notebook/figures/mlp_curvas_aprendizaje.png) | ![Curva DistilBERT](02_Local_python/Resultados/4_3/finetuning_texto/ajuste_57jgg2fd/curva_validacion.png) |

---

### 4.2. Comparativa de representaciones y modelos (Nivel 2 — 39 clases)

En el conjunto de test se evaluaron todas las familias de representaciones (dispersas, embeddings estáticos, embeddings contextuales congelados y *fine-tuning* extremo a extremo) frente al baseline de clase mayoritaria:

| Modelo / Representación | `01_Collab_Notebook/` (Acc / Macro-F1) | `02_Local_python/` (Acc / Macro-F1) |
| :--- | :---: | :---: |
| **Baseline mayoritaria** | 0,1084 / 0,0050 | 0,1083 / 0,0050 |
| **Regresión Logística + TF-IDF** | 0,5115 / **0,3824** | 0,5356 / 0,3588 |
| **LinearSVC + TF-IDF** | 0,5294 / 0,3768 | — |
| **MLP (PyTorch) + TF-IDF** | 0,4912 / 0,3435 | 0,5224 / 0,3650 |
| **Modelo lineal + Word2Vec** | 0,4514 / 0,3015 | 0,4535 / 0,2816 |
| **Modelo lineal + Transformer congelado** | 0,3993 / 0,2959 (BERT) | 0,4769 / 0,3148 (MiniLM) |
| **Fine-tuning Transformer** | **0,5717** / 0,3241 (BERT-base) | **0,5522** / **0,3918** (DistilBERT) |

| Comparativa con IC 95 % (`01_Collab_Notebook`) | Comparativa de modelos Nivel 2 (`02_Local_python`) |
| :---: | :---: |
| ![Comparativa IC95](01_Collab_Notebook/figures/comparativa_nivel2_ic95.png) | ![Comparativa Local](02_Local_python/Resultados/4_4/nivel2/modelos.png) |

**Discusión de resultados:**
- **El peso del vocabulario técnico:** `TF-IDF` con modelos lineales resulta sorprendentemente competitivo (superando el 0,38 de Macro-F1 en Colab y el 53,5 % de Accuracy en local) porque las disciplinas científicas se distinguen con mucha precisión mediante términos y bigramas específicos.
- **Embeddings congelados vs. Fine-tuning:** Usar `bert-base-uncased` congelado mediante *mean pooling* pierde señal frente a `MiniLM` (entrenado específicamente para similitud semántica). Sin embargo, al hacer **fine-tuning completo**, los Transformers dominan: `BERT-base` alcanza la mayor Accuracy global (**57,17 %**) y `DistilBERT` en local logra el mejor equilibrio global (**0,3918 de Macro-F1** y **55,22 % de Accuracy**).
- **Efecto del balanceo:** En Colab, `class_weight="balanced"` eleva el Macro-F1 de `TF-IDF + LogReg` hasta 0,3824 al proteger clases minoritarias, mientras que el *fine-tuning* sin pesos de clase prioriza la Accuracy global.

---

### 4.3. Matriz de confusión y análisis de errores

| Matriz de confusión mejor modelo (`01_Collab_Notebook`) | Matriz de confusión DistilBERT Nivel 2 (`02_Local_python`) |
| :---: | :---: |
| ![Matriz Colab](01_Collab_Notebook/figures/matriz_confusion_mejor_modelo.png) | ![Matriz DistilBERT](02_Local_python/Resultados/4_4/nivel2/confusion_distilbert.png) |

El análisis detallado de los fallos revela dos patrones fundamentales:
1. **Confusiones entre subáreas hermanas:** La mayoría de los errores no son fallos aleatorios, sino solapamientos semánticos naturales dentro de la misma gran área (por ejemplo, entre distintas ramas de ingeniería o entre medicina clínica y ciencias biológicas).
2. **Impacto de la simplificación multiclase:** Al cruzar las predicciones erróneas de `01_Collab_Notebook/` con las etiquetas secundarias descartadas de cada proyecto, el **53,63 % de los errores estrictos** coincide con otra etiqueta EuroSciVoc válida del mismo proyecto. Bajo una métrica de *Accuracy relajada*, el rendimiento real asciende al **77,34 %**.

---

### 4.4. Efecto de la granularidad: Nivel 1 (6 áreas) vs. Nivel 2 (39 subáreas)

Al reducir la granularidad de 39 subáreas a las 6 grandes áreas de Nivel 1, el rendimiento mejora de forma sustancial en todos los modelos:
- En `01_Collab_Notebook/`, `TF-IDF` lidera con **68,40 % de Accuracy** (0,6308 Macro-F1).
- En `02_Local_python/`, `Regresión Logística + TF-IDF` (**69,56 % Acc / 0,6263 Macro-F1**) y `DistilBERT` (**69,62 % Acc / 0,6258 Macro-F1**) empatan en cabeza.

![Comparativa Granularidad](02_Local_python/Resultados/4_4/granularidad.png)

---

### 4.5. Extensión: ¿Qué aporta el resumen frente a los metadatos administrativos?

Para cuantificar la señal contenida en los datos administrativos (coste total, contribución máxima de la UE, duración en días, número de países y país coordinador), se compararon modelos entrenados solo con metadatos, solo con texto y combinando ambas fuentes.

| Extensión en `01_Collab_Notebook` (BERT + Metadatos) | Extensión en `02_Local_python` (TF-IDF + Metadatos) |
| :---: | :---: |
| ![Extensión Colab](01_Collab_Notebook/figures/extension_metadatos_vs_texto.png) | ![Extensión Local](02_Local_python/Resultados/5/comparacion.png) |

En la evaluación pareada por *bootstrap* (5.000 réplicas, IC 95 %) en `02_Local_python/`:
- **Solo metadatos** obtiene un **14,51 % de Accuracy** y **0,0231 de Macro-F1** (dejando 31 de las 39 disciplinas con 0 aciertos), frente al **53,56 % de Accuracy** y **0,3588 de Macro-F1** de **solo texto (TF-IDF)** —una ventaja de **+33,57 puntos de Macro-F1** (IC 95 %: `[+31,62, +35,26]`).
- **Combinar texto y metadatos** obtiene un **53,47 % de Accuracy** y **0,3535 de Macro-F1** (diferencia de `-0,53` puntos, IC 95 % `[-1,47, +0,43]`, que incluye el cero).

Ambas implementaciones confirman la misma conclusión: **prácticamente toda la información discriminativa reside en el texto científico del resumen**, ya que proyectos de áreas muy distintas comparten rangos similares de presupuesto y duración.

---

## 5. Conclusiones y limitaciones

### Conclusiones principales
1. **Superioridad del texto y competitividad de TF-IDF:** El resumen del proyecto concentra casi toda la señal predictiva. Aunque el *fine-tuning* de Transformers (`DistilBERT` / `BERT-base`) logra los mejores techos en Macro-F1 y Accuracy, una representación dispersa bien ajustada (`TF-IDF` + Regresión Logística) ofrece un rendimiento muy cercano con una fracción mínima del coste computacional.
2. **Valor de contrastar metodologías:** La implementación local permitió verificar que los resultados son robustos incluso al aplicar particiones agrupadas por texto (`StratifiedGroupKFold`) y que `MiniLM` es claramente superior a `BERT` congelado cuando no se actualizan los pesos.
3. **La taxonomía limita el techo multiclase:** El elevado porcentaje de errores que corresponden a etiquetas secundarias válidas (53,63 %) confirma que el rendimiento real de los clasificadores es mucho mayor del que refleja la Accuracy estricta.

### Limitaciones identificadas
- **Formulación multiclase frente a multietiqueta:** Asignar una única etiqueta por proyecto penaliza artificialmente a los modelos en proyectos interdisciplinares. Una extensión natural sería entrenar clasificadores multietiqueta con pérdida *Binary Cross-Entropy*.
- **Desbalanceo extremo en Nivel 2:** Las disciplinas con muy pocos ejemplos siguen presentando un Macro-F1 bajo cuando no se aplican técnicas de ponderación de pérdida (*focal loss* o *class weights*) durante el *fine-tuning* de Transformers.
- **Truncado en modelos Transformer:** En la versión local con `max_length=256`, los resúmenes más largos pierden sus frases finales, donde a menudo se concreta la aplicación técnica del proyecto.
- **Presupuesto de búsqueda de hiperparámetros:** Debido al coste computacional del *fine-tuning*, el grid de hiperparámetros en Transformers fue más acotado que en los modelos lineales.

---

## 6. Reparto de tareas y contribuciones del equipo

El desarrollo del proyecto se ha dividido entre los tres integrantes del equipo combinando trabajo colaborativo en el cuaderno inicial y especialización técnica para la fase de mayor carga computacional:

- **Roberto:** Responsable de las tareas con mayor demanda computacional y de infraestructura en GPU. Diseñó e implementó la arquitectura modular en Python local (`02_Local_python/`) aprovechando su GPU dedicada para acelerar el cálculo de embeddings (`MiniLM`), el entrenamiento de las redes neuronales en PyTorch y el *fine-tuning* completo de `DistilBERT`, así como la comparativa sistemática entre ambas implementaciones y la gestión del repositorio en GitHub.
- **Aitor:** Responsable del análisis exploratorio de datos (EDA), limpieza y filtrado del conjunto de datos CORDIS, mapeo jerárquico de la taxonomía EuroSciVoc (Nivel 1 y Nivel 2) y desarrollo del preprocesamiento lingüístico con SpaCy y las representaciones base (`TF-IDF` y `Word2Vec`) en el cuaderno de Google Colab (`01_Collab_Notebook/`).
- **Alejandro:** Responsable del protocolo de evaluación estadística (intervalos de confianza *bootstrap*, pruebas de significancia y matrices de confusión), del análisis cualitativo de errores (evaluación sobre etiquetas descartadas y confusiones entre subáreas hermanas), del diseño de la extensión de metadatos frente a texto (Apartado 5) y de la redacción del informe final y las diapositivas de presentación.

---

## 7. Reproducibilidad y guía de ejecución

> **Nota sobre los datos:** Por tamaño y requisitos de la entrega, los archivos originales (`projects.xlsx` y `SciVocCodes.xlsx`) no están incluidos en el repositorio. Para reproducir cualquiera de las dos versiones, colócalos localmente en la ruta indicada.

### Opción A: Ejecutar `01_Collab_Notebook/` (Google Colab)
1. Crea una carpeta llamada `Proyecto_H2020` en la raíz de tu Google Drive (`/MyDrive/Proyecto_H2020`) y sube dentro `projects.xlsx` y `SciVocCodes.xlsx`.
2. Abre `01_Collab_Notebook/ProyectoDatos.ipynb` en Google Colab.
3. Activa la aceleración por hardware en **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4**.
4. Ejecuta todas las celdas en orden (**Entorno de ejecución → Ejecutar todas**). La primera celda instala las dependencias automáticamente y monta Google Drive.

### Opción B: Ejecutar `02_Local_python/` (Windows 11 · PowerShell · Python 3.11)
Probado en Windows 11 con Python 3.11 y GPU NVIDIA (`torch==2.9.1+cu128`), aunque es totalmente ejecutable también en CPU.

1. **Clonar el repositorio y colocar los datos:**
~~~powershell
git clone [https://github.com/rmancera24/Proyecto-Tratamiento-Datos.git](https://github.com/rmancera24/Proyecto-Tratamiento-Datos.git)
cd Proyecto-Tratamiento-Datos\02_Local_python
~~~
Crea una carpeta `datos/` dentro de `02_Local_python/` y copia ahí `projects.xlsx` y `SciVocCodes.xlsx`.

2. **Crear entorno virtual e instalar dependencias:**
~~~powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
# Si dispones de GPU NVIDIA (CUDA 12.8):
& $py -m pip install torch==2.9.1 --index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128)
& $py -m pip install -r .\requirements.txt
~~~
*(Si ejecutas solo en CPU, omite la línea de `torch==2.9.1` con `--index-url` e instala directamente `requirements.txt`.)*

3. **Ejecutar el pipeline completo (apartados 4.1 a 5):**
~~~powershell
# Con GPU:
& $py .\main.py todo --dispositivo gpu

# Detección automática (GPU si está disponible, si no CPU):
& $py .\main.py todo --dispositivo auto

# Íntegramente en CPU:
& $py .\main.py todo --dispositivo cpu
~~~

4. **Consultar las tablas de resultados generadas:**
~~~powershell
Import-Csv .\resultados_4_3\comparacion_test.csv | Format-Table -AutoSize
Import-Csv .\resultados_4_4\comparacion_niveles.csv | Format-Table -AutoSize
Import-Csv .\resultados_5\test.csv | Format-Table -AutoSize
~~~
