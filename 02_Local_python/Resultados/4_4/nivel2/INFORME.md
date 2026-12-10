# Evaluación · nivel2

Test de 4,569 proyectos, 39 clases. La exactitud mide el porcentaje total de aciertos. La precisión de una clase mide la fracción correcta entre sus predicciones y el recall, la fracción recuperada entre sus proyectos reales. El F1 combina precisión y recall mediante la media armónica. El F1 macro promedia los F1 de las clases con idéntico peso. El soporte cuenta proyectos reales de cada clase.

| modelo | aciertos | accuracy | f1_macro |
| --- | --- | --- | --- |
| DistilBERT ajustado | 2523 | 0,5522 | 0,3918 |
| Red · TF-IDF | 2387 | 0,5224 | 0,3650 |
| RL · TF-IDF | 2447 | 0,5356 | 0,3588 |
| RL · MiniLM | 2179 | 0,4769 | 0,3148 |
| Red · MiniLM | 2197 | 0,4808 | 0,2950 |
| RL · Word2Vec | 2072 | 0,4535 | 0,2816 |
| Red · Word2Vec | 2103 | 0,4603 | 0,2760 |
| Mayoritaria | 495 | 0,1083 | 0,0050 |

![Resultados globales](modelos.png)

## Incertidumbre del test

Bootstrap pareado de 5000 réplicas y semilla 42. Cada réplica remuestrea proyectos con reemplazo dentro de la clase real y conserva las predicciones de todos los modelos para los mismos proyectos. Los intervalos son simultáneos para los 28 pares, por separado para cada métrica y nivel. Usamos el percentil 95 del máximo de las desviaciones absolutas estandarizadas de cada réplica. El umbral para un par es ese percentil por su error estándar. La incertidumbre corresponde al test con estos soportes de clase y estos pesos entrenados. Las clases con uno o muy pocos proyectos permiten estimar poco de su variabilidad.

**DistilBERT ajustado menos regresión logística TF-IDF.** accuracy: Δ = +0.0166, IC simultáneo aproximado del 95 % [-0.0038, +0.0371], umbral |Δ| > 0.0204; el intervalo incluye cero. f1_macro: Δ = +0.0330, IC simultáneo aproximado del 95 % [+0.0019, +0.0641], umbral |Δ| > 0.0311; el intervalo excluye cero.

[Intervalos y umbrales de todos los pares](intervalos_pareados.csv)

## Representaciones y algoritmos

Orden observado por F1 macro: RL · TF-IDF (0.3588) > RL · MiniLM (0.3148) > RL · Word2Vec (0.2816).

RL · TF-IDF menos RL · MiniLM. accuracy: Δ = +0.0587, IC simultáneo aproximado del 95 % [+0.0386, +0.0787], umbral |Δ| > 0.0201; el intervalo excluye cero. f1_macro: Δ = +0.0441, IC simultáneo aproximado del 95 % [+0.0153, +0.0729], umbral |Δ| > 0.0288; el intervalo excluye cero.

RL · MiniLM menos RL · Word2Vec. accuracy: Δ = +0.0234, IC simultáneo aproximado del 95 % [+0.0052, +0.0416], umbral |Δ| > 0.0182; el intervalo excluye cero. f1_macro: Δ = +0.0332, IC simultáneo aproximado del 95 % [+0.0034, +0.0630], umbral |Δ| > 0.0298; el intervalo excluye cero.

Orden observado por F1 macro: Red · TF-IDF (0.3650) > Red · MiniLM (0.2950) > Red · Word2Vec (0.2760).

Red · TF-IDF menos Red · MiniLM. accuracy: Δ = +0.0416, IC simultáneo aproximado del 95 % [+0.0199, +0.0632], umbral |Δ| > 0.0217; el intervalo excluye cero. f1_macro: Δ = +0.0700, IC simultáneo aproximado del 95 % [+0.0386, +0.1014], umbral |Δ| > 0.0314; el intervalo excluye cero.

Red · MiniLM menos Red · Word2Vec. accuracy: Δ = +0.0206, IC simultáneo aproximado del 95 % [+0.0030, +0.0381], umbral |Δ| > 0.0175; el intervalo excluye cero. f1_macro: Δ = +0.0191, IC simultáneo aproximado del 95 % [-0.0055, +0.0437], umbral |Δ| > 0.0246; el intervalo incluye cero.

RL · TF-IDF menos Red · TF-IDF. accuracy: Δ = +0.0131, IC simultáneo aproximado del 95 % [+0.0009, +0.0254], umbral |Δ| > 0.0123; el intervalo excluye cero. f1_macro: Δ = -0.0062, IC simultáneo aproximado del 95 % [-0.0293, +0.0169], umbral |Δ| > 0.0231; el intervalo incluye cero.

RL · Word2Vec menos Red · Word2Vec. accuracy: Δ = -0.0068, IC simultáneo aproximado del 95 % [-0.0199, +0.0063], umbral |Δ| > 0.0131; el intervalo incluye cero. f1_macro: Δ = +0.0056, IC simultáneo aproximado del 95 % [-0.0187, +0.0300], umbral |Δ| > 0.0244; el intervalo incluye cero.

RL · MiniLM menos Red · MiniLM. accuracy: Δ = -0.0039, IC simultáneo aproximado del 95 % [-0.0172, +0.0093], umbral |Δ| > 0.0132; el intervalo incluye cero. f1_macro: Δ = +0.0197, IC simultáneo aproximado del 95 % [-0.0015, +0.0410], umbral |Δ| > 0.0213; el intervalo incluye cero.

## Desglose por clase

![F1 y soporte de cada clase para todos los modelos](f1_por_clase.png)

Para DistilBERT, estas son las clases con menor y mayor F1 observado. Cuando el soporte es pequeño, unos pocos errores alteran mucho el F1.

| clase | soporte | predichos | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- |
| other medical sciences | 2 | 0 | 0,0000 | 0,0000 | 0,0000 |
| environmental biotechnology | 4 | 0 | 0,0000 | 0,0000 | 0,0000 |
| veterinary sciences | 4 | 0 | 0,0000 | 0,0000 | 0,0000 |
| social geography | 164 | 145 | 0,7034 | 0,6220 | 0,6602 |
| physical sciences | 373 | 385 | 0,6545 | 0,6756 | 0,6649 |
| mathematics | 133 | 115 | 0,7217 | 0,6241 | 0,6694 |

[Desglose de todos los modelos](por_clase.csv)

## Confusiones

![Matriz de DistilBERT normalizada por la clase real](confusion_distilbert.png)

| modelo | errores | hermanas | entre_areas | fraccion_hermanas |
| --- | --- | --- | --- | --- |
| baseline | 4074 | 1294 | 2780 | 0,3176 |
| clasico_tfidf | 2122 | 746 | 1376 | 0,3516 |
| clasico_word2vec | 2497 | 900 | 1597 | 0,3604 |
| clasico_transformer | 2390 | 817 | 1573 | 0,3418 |
| red_tfidf | 2182 | 779 | 1403 | 0,3570 |
| red_word2vec | 2466 | 918 | 1548 | 0,3723 |
| red_transformer | 2372 | 821 | 1551 | 0,3461 |
| finetuning_texto | 2046 | 696 | 1350 | 0,3402 |

En DistilBERT, 696 de 2046 errores (34.0 %) comparten área de nivel 1. Los otros 1350 cruzan áreas. Cruzar áreas indica distancia taxonómica; el proyecto puede ser interdisciplinar.

En 1055 de los 2046 desaciertos (51.6 %), la predicción coincide con otra etiqueta de nivel 2 del proyecto.

Pares dirigidos más frecuentes para DistilBERT. La fracción usa el soporte de la clase de origen.

| real | predicha | tipo | casos | fraccion_de_clase_real |
| --- | --- | --- | --- | --- |
| basic medicine | biological sciences | entre áreas | 58 | 0,2125 |
| electrical engineering, electronic engineering, information engineering | computer and information sciences | entre áreas | 47 | 0,1728 |
| clinical medicine | biological sciences | entre áreas | 39 | 0,1444 |
| chemical sciences | biological sciences | hermanas | 29 | 0,1283 |
| chemical sciences | environmental engineering | entre áreas | 29 | 0,1283 |
| clinical medicine | basic medicine | hermanas | 27 | 0,1000 |
| sociology | computer and information sciences | entre áreas | 26 | 0,1294 |
| economics and business | computer and information sciences | entre áreas | 25 | 0,0923 |

[Confusiones de todos los modelos](confusiones.csv) · [Ejemplos con ID de proyecto](ejemplos_errores.csv)

Ejemplos de test, seleccionados por menor ID de cada tipo de error.

| projectID | nivel2 | finetuning_texto | tipo | title |
| --- | --- | --- | --- | --- |
| 115847 | computer and information sciences | health sciences | entre áreas | Communication strategy and tools for optimizing the impact of Ebola vaccination deployment – Sofia ref.: 115847 |
| 115902 | basic medicine | electrical engineering, electronic engineering, information engineering | entre áreas | Remote Assessment of Disease and Relapse in Central Nervous System Disorders |
| 115916 | clinical medicine | basic medicine | hermanas | Psychiatric Ratings using Intermediate Stratified Markers - Sofia ref.: 115916 |
| 633436 | mechanical engineering | environmental engineering | hermanas | Ultra Low emission Technology Innovations for Mid-century Aircraft Turbine Engines |

## Configuración seleccionada por validación de nivel 2

![Matriz de la configuración seleccionada](confusion_seleccion_validacion.png)
