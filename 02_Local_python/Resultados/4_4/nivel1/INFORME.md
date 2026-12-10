# Evaluación · nivel1

Test de 4,569 proyectos, 6 clases. La exactitud mide el porcentaje total de aciertos. La precisión de una clase mide la fracción correcta entre sus predicciones y el recall, la fracción recuperada entre sus proyectos reales. El F1 combina precisión y recall mediante la media armónica. El F1 macro promedia los F1 de las clases con idéntico peso. El soporte cuenta proyectos reales de cada clase.

| modelo | aciertos | accuracy | f1_macro |
| --- | --- | --- | --- |
| RL · TF-IDF | 3178 | 0,6956 | 0,6263 |
| DistilBERT ajustado | 3181 | 0,6962 | 0,6258 |
| Red · TF-IDF | 3063 | 0,6704 | 0,5995 |
| Red · Word2Vec | 3058 | 0,6693 | 0,5914 |
| Red · MiniLM | 3008 | 0,6583 | 0,5900 |
| RL · MiniLM | 2978 | 0,6518 | 0,5848 |
| RL · Word2Vec | 2987 | 0,6538 | 0,5750 |
| Mayoritaria | 1789 | 0,3916 | 0,0938 |

![Resultados globales](modelos.png)

## Incertidumbre del test

Bootstrap pareado de 5000 réplicas y semilla 42. Cada réplica remuestrea proyectos con reemplazo dentro de la clase real y conserva las predicciones de todos los modelos para los mismos proyectos. Los intervalos son simultáneos para los 28 pares, por separado para cada métrica y nivel. Usamos el percentil 95 del máximo de las desviaciones absolutas estandarizadas de cada réplica. El umbral para un par es ese percentil por su error estándar. La incertidumbre corresponde al test con estos soportes de clase y estos pesos entrenados. Las clases con uno o muy pocos proyectos permiten estimar poco de su variabilidad.

**DistilBERT ajustado menos regresión logística TF-IDF.** accuracy: Δ = +0.0007, IC simultáneo aproximado del 95 % [-0.0182, +0.0196], umbral |Δ| > 0.0189; el intervalo incluye cero. f1_macro: Δ = -0.0005, IC simultáneo aproximado del 95 % [-0.0353, +0.0343], umbral |Δ| > 0.0348; el intervalo incluye cero.

[Intervalos y umbrales de todos los pares](intervalos_pareados.csv)

## Representaciones y algoritmos

Orden observado por F1 macro: RL · TF-IDF (0.6263) > RL · MiniLM (0.5848) > RL · Word2Vec (0.5750).

RL · TF-IDF menos RL · MiniLM. accuracy: Δ = +0.0438, IC simultáneo aproximado del 95 % [+0.0232, +0.0643], umbral |Δ| > 0.0205; el intervalo excluye cero. f1_macro: Δ = +0.0416, IC simultáneo aproximado del 95 % [+0.0058, +0.0773], umbral |Δ| > 0.0357; el intervalo excluye cero.

RL · MiniLM menos RL · Word2Vec. accuracy: Δ = -0.0020, IC simultáneo aproximado del 95 % [-0.0197, +0.0157], umbral |Δ| > 0.0177; el intervalo incluye cero. f1_macro: Δ = +0.0098, IC simultáneo aproximado del 95 % [-0.0251, +0.0447], umbral |Δ| > 0.0349; el intervalo incluye cero.

Orden observado por F1 macro: Red · TF-IDF (0.5995) > Red · Word2Vec (0.5914) > Red · MiniLM (0.5900).

Red · TF-IDF menos Red · Word2Vec. accuracy: Δ = +0.0011, IC simultáneo aproximado del 95 % [-0.0191, +0.0213], umbral |Δ| > 0.0202; el intervalo incluye cero. f1_macro: Δ = +0.0082, IC simultáneo aproximado del 95 % [-0.0229, +0.0392], umbral |Δ| > 0.0310; el intervalo incluye cero.

Red · Word2Vec menos Red · MiniLM. accuracy: Δ = +0.0109, IC simultáneo aproximado del 95 % [-0.0053, +0.0272], umbral |Δ| > 0.0162; el intervalo incluye cero. f1_macro: Δ = +0.0013, IC simultáneo aproximado del 95 % [-0.0308, +0.0335], umbral |Δ| > 0.0321; el intervalo incluye cero.

RL · TF-IDF menos Red · TF-IDF. accuracy: Δ = +0.0252, IC simultáneo aproximado del 95 % [+0.0131, +0.0372], umbral |Δ| > 0.0121; el intervalo excluye cero. f1_macro: Δ = +0.0268, IC simultáneo aproximado del 95 % [+0.0008, +0.0528], umbral |Δ| > 0.0260; el intervalo excluye cero.

RL · Word2Vec menos Red · Word2Vec. accuracy: Δ = -0.0155, IC simultáneo aproximado del 95 % [-0.0288, -0.0023], umbral |Δ| > 0.0132; el intervalo excluye cero. f1_macro: Δ = -0.0164, IC simultáneo aproximado del 95 % [-0.0396, +0.0068], umbral |Δ| > 0.0232; el intervalo incluye cero.

RL · MiniLM menos Red · MiniLM. accuracy: Δ = -0.0066, IC simultáneo aproximado del 95 % [-0.0171, +0.0039], umbral |Δ| > 0.0105; el intervalo incluye cero. f1_macro: Δ = -0.0053, IC simultáneo aproximado del 95 % [-0.0238, +0.0132], umbral |Δ| > 0.0185; el intervalo incluye cero.

## Desglose por clase

![F1 y soporte de cada clase para todos los modelos](f1_por_clase.png)

Para DistilBERT, estas son las clases con menor y mayor F1 observado. Cuando el soporte es pequeño, unos pocos errores alteran mucho el F1.

| clase | soporte | predichos | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- |
| agricultural sciences | 93 | 83 | 0,3855 | 0,3441 | 0,3636 |
| humanities | 165 | 144 | 0,6667 | 0,5818 | 0,6214 |
| engineering and technology | 945 | 894 | 0,6790 | 0,6423 | 0,6601 |
| social sciences | 843 | 690 | 0,7464 | 0,6109 | 0,6719 |
| medical and health sciences | 734 | 573 | 0,7923 | 0,6185 | 0,6947 |
| natural sciences | 1789 | 2185 | 0,6760 | 0,8256 | 0,7433 |

[Desglose de todos los modelos](por_clase.csv)

## Confusiones

![Matriz de DistilBERT normalizada por la clase real](confusion_distilbert.png)

Pares dirigidos más frecuentes para DistilBERT. La fracción usa el soporte de la clase de origen.

| real | predicha | tipo | casos | fraccion_de_clase_real |
| --- | --- | --- | --- | --- |
| engineering and technology | natural sciences | entre áreas | 243 | 0,2571 |
| medical and health sciences | natural sciences | entre áreas | 231 | 0,3147 |
| social sciences | natural sciences | entre áreas | 169 | 0,2005 |
| natural sciences | engineering and technology | entre áreas | 158 | 0,0883 |
| natural sciences | social sciences | entre áreas | 76 | 0,0425 |
| social sciences | engineering and technology | entre áreas | 71 | 0,0842 |
| natural sciences | medical and health sciences | entre áreas | 56 | 0,0313 |
| engineering and technology | social sciences | entre áreas | 53 | 0,0561 |

[Confusiones de todos los modelos](confusiones.csv) · [Ejemplos con ID de proyecto](ejemplos_errores.csv)

## Configuración seleccionada por validación de nivel 2

![Matriz de la configuración seleccionada](confusion_seleccion_validacion.png)
