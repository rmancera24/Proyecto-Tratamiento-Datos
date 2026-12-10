# Efecto de la granularidad

Se evalúan los mismos 4569 proyectos en ambos niveles. En el nivel 1 se entrenan clasificadores de seis salidas. Se mantienen los hiperparámetros seleccionados en validación en el 4.3 para cada familia y representación. DistilBERT vuelve a partir de sus pesos públicos con la configuración seleccionada. Cada tarea tiene su propia clase mayoritaria y promedia el F1 sobre un inventario distinto.

| modelo | accuracy_39 | accuracy_6 | f1_macro_39 | f1_macro_6 | delta_f1_macro |
| --- | --- | --- | --- | --- | --- |
| baseline | 0,1083 | 0,3916 | 0,0050 | 0,0938 | 0,0888 |
| clasico_tfidf | 0,5356 | 0,6956 | 0,3588 | 0,6263 | 0,2675 |
| clasico_word2vec | 0,4535 | 0,6538 | 0,2816 | 0,5750 | 0,2934 |
| clasico_transformer | 0,4769 | 0,6518 | 0,3148 | 0,5848 | 0,2700 |
| red_tfidf | 0,5224 | 0,6704 | 0,3650 | 0,5995 | 0,2345 |
| red_word2vec | 0,4603 | 0,6693 | 0,2760 | 0,5914 | 0,3154 |
| red_transformer | 0,4808 | 0,6583 | 0,2950 | 0,5900 | 0,2950 |
| finetuning_texto | 0,5522 | 0,6962 | 0,3918 | 0,6258 | 0,2340 |

**clasico.** Con 39 clases: tfidf > transformer > word2vec. Con seis clases: tfidf > transformer > word2vec. El orden observado se mantiene. Consulta los intervalos dentro de cada nivel para valorar la separación entre posiciones.

**red.** Con 39 clases: tfidf > transformer > word2vec. Con seis clases: tfidf > word2vec > transformer. El orden observado cambia. Consulta los intervalos dentro de cada nivel para valorar la separación entre posiciones.

![Comparación por granularidad](granularidad.png)

[Informe de 39 clases](nivel2/INFORME.md) · [Informe de seis áreas](nivel1/INFORME.md)
