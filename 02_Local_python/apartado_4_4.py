"""CORDIS 4.4. Ejecutar dentro de la carpeta del proyecto."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from apartado_4_2 import COLUMNAS, etiquetas, carpeta_datos
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

import apartado_4_3 as anterior

REPS = ("tfidf","word2vec","transformer")
MODELOS = ["baseline", *[f"{a}_{b}" for a in ("clasico","red") for b in REPS], "finetuning_texto"]
NOMBRES = ["Mayoritaria","RL · TF-IDF","RL · Word2Vec","RL · MiniLM","Red · TF-IDF",
           "Red · Word2Vec","Red · MiniLM","DistilBERT ajustado"]
NOMBRE = dict(zip(MODELOS,NOMBRES))


def tabla(df, columnas):
    def texto(x):
        if isinstance(x, (float,np.floating)):
            return f"{x:.4f}".replace(".",",")
        return str(x).replace("|","/")
    filas = [columnas, ["---"]*len(columnas), *df[columnas].itertuples(index=False,name=None)]
    return "\n".join("| " + " | ".join(map(texto,f)) + " |" for f in filas)


def guardar(fig, ruta):
    fig.tight_layout()
    fig.savefig(ruta,dpi=160,bbox_inches="tight")
    plt.close(fig)


def comprobar(p, nivel):
    for col in ["projectID","nivel1","nivel2",*MODELOS]:
        if col not in p or p[col].isna().any():
            raise ValueError(f"Columna ausente o incompleta: {col}.")
    if p.projectID.duplicated().any():
        raise ValueError("Hay proyectos repetidos en test.")
    clases = sorted(p[nivel].unique())
    for m in MODELOS:
        if not p[m].isin(clases).all():
            raise ValueError(f"{m} contiene clases fuera del inventario de test.")
    return clases


def metricas(p, nivel, clases):
    y = p[nivel]
    resumen, detalle, matrices = [], [], {}
    for m in MODELOS:
        cm = confusion_matrix(y,p[m],labels=clases)
        matrices[m] = cm
        soporte, positivos, tp = cm.sum(1),cm.sum(0),cm.diagonal()
        precision = tp / np.maximum(positivos,1)
        recall = tp / np.maximum(soporte,1)
        f1 = 2*tp / np.maximum(soporte+positivos,1)
        resumen.append([m,tp.sum(),tp.sum()/cm.sum(),f1.mean()])
        detalle.extend(zip([m]*len(clases),clases,soporte,positivos,precision,recall,f1))
    return (pd.DataFrame(resumen,columns=["modelo","aciertos","accuracy","f1_macro"]),
            pd.DataFrame(detalle,columns=["modelo","clase","soporte","predichos","precision","recall","f1"]),
            matrices)


def incertidumbre(p, nivel, clases, resumen, reps):
    """Bootstrap de proyectos, pareado y estratificado por clase real. Familias por métrica."""
    y = pd.Categorical(p[nivel],categories=clases).codes.astype(np.int64)
    preds = [pd.Categorical(p[m],categories=clases).codes.astype(np.int64) for m in MODELOS]
    grupos = [np.flatnonzero(y==k) for k in range(len(clases))]
    soportes = np.array([len(g) for g in grupos])
    muestras = np.empty((reps,len(MODELOS),2))
    rng = np.random.default_rng(42)
    for i in range(reps):
        ids = np.concatenate([g[rng.integers(len(g),size=len(g))] for g in grupos])
        real = y[ids]
        for j,pred in enumerate(preds):
            pr = pred[ids]
            acierto = pr==real
            tp = np.bincount(real[acierto],minlength=len(clases))
            npr = np.bincount(pr,minlength=len(clases))
            muestras[i,j] = [acierto.mean(), (2*tp/(soportes+npr)).mean()]
    pares = list(combinations(range(len(MODELOS)),2))
    # Orden del contraste: segundo modelo menos primero.
    a,b = np.array(pares).T
    filas = []
    for h,metrica in enumerate(["accuracy","f1_macro"]):
        puntos = resumen.set_index("modelo").loc[MODELOS,metrica].to_numpy()
        d = puntos[b]-puntos[a]
        rep_d = muestras[:,b,h]-muestras[:,a,h]
        se = rep_d.std(axis=0,ddof=1)
        z = np.divide(np.abs(rep_d-d),se,out=np.zeros_like(rep_d),where=se>1e-14)
        q = float(np.quantile(z.max(axis=1),0.95))
        for j,(aa,bb) in enumerate(pares):
            margen = q*se[j]
            li,ls = d[j]-margen,d[j]+margen
            # Una diferencia observada nula en todas las réplicas carece de información para este método.
            resoluble = se[j]>1e-14
            filas.append([MODELOS[bb],MODELOS[aa],metrica,d[j],se[j],margen,li,ls,
                          bool(resoluble and (li>0 or ls<0)),resoluble])
    return pd.DataFrame(filas,columns=["A","B","metrica","delta_A_menos_B","error_estandar","umbral_95",
                                       "limite_inf","limite_sup","distinguible","variacion_estimable"])


def figuras(res, det, cm, clases, out):
    fig,ax = plt.subplots(figsize=(8,4.7))
    orden = res.sort_values("f1_macro")
    pos = np.arange(len(orden))
    ax.barh(pos-.18,orden.accuracy,.36,label="Exactitud",color="#8bbecb")
    ax.barh(pos+.18,orden.f1_macro,.36,label="F1 macro",color="#246958")
    ax.set_yticks(pos,labels=[NOMBRE[m] for m in orden.modelo])
    ax.set_xlabel("Puntuación (0–1)")
    ax.set_xlim(0,1)
    ax.legend()
    guardar(fig,out/"modelos.png")
    orden_clases = det[det.modelo=="finetuning_texto"].sort_values("f1").clase.tolist()
    apoyo = det[det.modelo=="finetuning_texto"].set_index("clase").soporte
    f = det.pivot(index="clase",columns="modelo",values="f1").loc[orden_clases,MODELOS]
    fig,ax = plt.subplots(figsize=(11,max(5,len(clases)*.28)))
    im = ax.imshow(f.to_numpy(),vmin=0,vmax=1,cmap="YlGnBu",aspect="auto")
    ax.set_yticks(range(len(clases)),labels=[f"{c} ({apoyo[c]})" for c in orden_clases],fontsize=7)
    ax.set_xticks(range(len(MODELOS)),labels=NOMBRES,rotation=35,ha="right",fontsize=8)
    fig.colorbar(im,ax=ax,label="F1 por clase")
    guardar(fig,out/"f1_por_clase.png")
    fig,ax = plt.subplots(figsize=(11,9))
    im=ax.imshow(cm/cm.sum(1)[:,None],vmin=0,vmax=1,cmap="Blues",aspect="auto")
    ax.set_yticks(range(len(clases)),labels=[f"{i+1:02}  {c}" for i,c in enumerate(clases)],fontsize=7)
    ax.set_xticks(range(len(clases)),labels=[str(i+1) for i in range(len(clases))],fontsize=7,rotation=90)
    ax.set(xlabel="Clase predicha (número según el eje vertical)",ylabel="Clase real")
    fig.colorbar(im,ax=ax,label="Fracción de la clase real")
    guardar(fig,out/"confusion_distilbert.png")


def errores(p,nivel,clases,matrices,out,base):
    mapa = p[["nivel2","nivel1"]].drop_duplicates()
    if mapa.nivel2.duplicated().any():
        raise ValueError("Una clase de nivel 2 se asocia a varias áreas.")
    padres = mapa.set_index("nivel2").nivel1
    filas,pares = [],[]
    for m in MODELOS:
        distintos = p[m]!=p[nivel]
        n = int(distintos.sum())
        if nivel=="nivel2":
            hermanas = int((distintos & (p[m].map(padres)==p.nivel1)).sum())
            filas.append([m,n,hermanas,n-hermanas,hermanas/n if n else np.nan])
        for i,j in zip(*np.nonzero(matrices[m])):
            if i==j:
                continue
            c,d=clases[i],clases[j]
            tipo = "entre áreas" if nivel=="nivel1" or padres[c]!=padres[d] else "hermanas"
            conteo = int(matrices[m][i,j])
            pares.append([m,c,d,tipo,conteo,conteo/matrices[m][i].sum()])
    por_par = pd.DataFrame(pares,columns=["modelo","real","predicha","tipo","casos","fraccion_de_clase_real"])
    por_par = por_par.sort_values("casos",ascending=False,kind="stable")
    por_par.to_csv(out/"confusiones.csv",index=False)
    tipos = pd.DataFrame(filas,columns=["modelo","errores","hermanas","entre_areas","fraccion_hermanas"])
    if nivel=="nivel2":
        tipos.to_csv(out/"errores_taxonomia.csv",index=False)
    ej = p.loc[p.finetuning_texto!=p[nivel],["projectID","nivel1","nivel2","finetuning_texto"]].copy()
    if nivel=="nivel2":
        ej["area_predicha"]=ej.finetuning_texto.map(padres)
        ej["tipo"]=np.where(ej.area_predicha==ej.nivel1,"hermanas","entre áreas")
    fichero = base/"salidas_locales/etiquetas.csv"
    if nivel=="nivel2" and fichero.exists():
        alt = pd.read_csv(fichero,usecols=["projectID","otras_nivel2"]).set_index("projectID",verify_integrity=True)
        if not ej.projectID.isin(alt.index).all():
            raise ValueError("Las etiquetas alternativas no corresponden a los ID evaluados.")
        ej["otras_nivel2"] = ej.projectID.map(alt.otras_nivel2).fillna("")
        ej["predicha_es_alternativa"]=[pr in s.split(" | ") for pr,s in zip(ej.finetuning_texto,ej.otras_nivel2)]
    libro=carpeta_datos(base)/"projects.xlsx"
    if libro.exists():
        titulos=pd.read_excel(libro,usecols=["projectID","title"]).set_index("projectID",verify_integrity=True)
        ej["title"]=ej.projectID.map(titulos.title)
    ej.to_csv(out/"ejemplos_errores.csv",index=False)
    return tipos,por_par,ej


def evaluar_nivel(p,nivel,out,base,reps):
    out.mkdir(exist_ok=True,parents=True)
    esperadas = etiquetas(base, "test")
    if not p[COLUMNAS].equals(esperadas):
        raise ValueError("Las predicciones y la partición de test tienen ID o etiquetas diferentes.")
    clases=comprobar(p,nivel)
    res,det,matrices=metricas(p,nivel,clases)
    res.to_csv(out/"modelos.csv",index=False)
    det.to_csv(out/"por_clase.csv",index=False)
    figs=matrices["finetuning_texto"]
    pd.DataFrame(figs,index=clases,columns=clases).rename_axis("real").to_csv(out/"matriz_confusion.csv")
    figuras(res,det,figs,clases,out)
    validacion = pd.read_csv(base / "resultados_4_3/comparacion_validacion.csv")
    mejor = validacion.sort_values(["f1_macro", "accuracy"], ascending=False, kind="stable").iloc[0]
    nombre = f"{mejor.familia}_{mejor.representacion}"
    cm = matrices[nombre]
    pd.DataFrame(cm,index=clases,columns=clases).to_csv(out/"confusion_seleccion_validacion.csv")
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm / np.maximum(1, cm.sum(axis=1, keepdims=True)), vmin=0, vmax=1, cmap="Blues")
    ax.set(xticks=range(len(clases)), yticks=range(len(clases)), xlabel="Clase predicha", ylabel="Clase real",
           title=f"{NOMBRE[nombre]} · selección por validación del nivel 2")
    ax.set_xticklabels(clases, rotation=90, fontsize=7)
    ax.set_yticklabels(clases, fontsize=7)
    fig.colorbar(im, ax=ax, label="Fracción de la clase real")
    guardar(fig, out/"confusion_seleccion_validacion.png")
    print(f"Bootstrap de {len(p)} proyectos en {nivel} · {reps} réplicas",flush=True)
    ic=incertidumbre(p,nivel,clases,res,reps)
    ic.to_csv(out/"intervalos_pareados.csv",index=False)
    tipos,pares,ej=errores(p,nivel,clases,matrices,out,base)
    return res,det,ic,tipos,pares,ej


def comentar_ic(ic,a,b):
    filas=ic[((ic.A==a)&(ic.B==b))|((ic.A==b)&(ic.B==a))]
    lineas=[]
    for r in filas.itertuples():
        signo=1 if r.A==a else -1
        li,ls=sorted([signo*r.limite_inf,signo*r.limite_sup])
        criterio=("el intervalo excluye cero" if r.distinguible else "el intervalo incluye cero")
        if not r.variacion_estimable:
            criterio="sin variación estimable en las réplicas"
        lineas.append(f"{r.metrica}: Δ = {signo*r.delta_A_menos_B:+.4f}, IC simultáneo aproximado del 95 % "
                      f"[{li:+.4f}, {ls:+.4f}], umbral |Δ| > {r.umbral_95:.4f}; {criterio}.")
    return " ".join(lineas)


def informe_nivel(p,nivel,out,resultados,reps):
    res,det,ic,tipos,pares,ej=resultados
    tabla_modelos=res.sort_values("f1_macro",ascending=False).copy()
    tabla_modelos["modelo"]=tabla_modelos.modelo.map(NOMBRE)
    secciones=[f"# Evaluación · {nivel}",f"Test de {len(p):,} proyectos, {p[nivel].nunique()} clases. "
               "La exactitud mide el porcentaje total de aciertos. La precisión de una clase mide la fracción "
               "correcta entre sus predicciones y el recall, la fracción recuperada entre sus proyectos reales. "
               "El F1 combina precisión y recall mediante la media armónica. El F1 macro promedia los F1 "
               "de las clases con idéntico peso. El soporte cuenta proyectos reales de cada clase.",
               tabla(tabla_modelos,["modelo","aciertos","accuracy","f1_macro"]),
               "![Resultados globales](modelos.png)","## Incertidumbre del test",
               f"Bootstrap pareado de {reps} réplicas y semilla 42. Cada réplica remuestrea proyectos con "
               "reemplazo dentro de la clase real y conserva las predicciones de todos los modelos para los "
               "mismos proyectos. Los intervalos son simultáneos para los 28 pares, por separado para cada "
               "métrica y nivel. Usamos el percentil 95 del máximo de las desviaciones absolutas "
               "estandarizadas de cada réplica. El umbral para un par es ese percentil por su error estándar. "
               "La incertidumbre corresponde al test con estos soportes de clase y estos pesos entrenados. "
               "Las clases con uno o muy pocos proyectos permiten estimar poco de su variabilidad.",
               "**DistilBERT ajustado menos regresión logística TF-IDF.** "+comentar_ic(ic,"finetuning_texto","clasico_tfidf"),
               "[Intervalos y umbrales de todos los pares](intervalos_pareados.csv)",
               "## Representaciones y algoritmos"]
    for familia in ["clasico","red"]:
        orden=res[res.modelo.str.startswith(familia+"_")].sort_values("f1_macro",ascending=False)
        secciones.append("Orden observado por F1 macro: "+" > ".join(f"{NOMBRE[r.modelo]} ({r.f1_macro:.4f})" for r in orden.itertuples())+".")
        for a,b in zip(orden.modelo,orden.modelo.iloc[1:]):
            secciones.append(f"{NOMBRE[a]} menos {NOMBRE[b]}. "+comentar_ic(ic,a,b))
    for rep in REPS:
        a,b=f"clasico_{rep}",f"red_{rep}"
        secciones.append(f"{NOMBRE[a]} menos {NOMBRE[b]}. "+comentar_ic(ic,a,b))
    ft=det[det.modelo=="finetuning_texto"].sort_values(["f1","soporte"])
    secciones+=["## Desglose por clase","![F1 y soporte de cada clase para todos los modelos](f1_por_clase.png)",
                "Para DistilBERT, estas son las clases con menor y mayor F1 observado. "
                "Cuando el soporte es pequeño, unos pocos errores alteran mucho el F1.",
                tabla(pd.concat([ft.head(3),ft.tail(3)]).drop_duplicates(),["clase","soporte","predichos","precision","recall","f1"]),
                "[Desglose de todos los modelos](por_clase.csv)",
                "## Confusiones","![Matriz de DistilBERT normalizada por la clase real](confusion_distilbert.png)"]
    if nivel=="nivel2":
        secciones.append(tabla(tipos,["modelo","errores","hermanas","entre_areas","fraccion_hermanas"]))
        r=tipos[tipos.modelo=="finetuning_texto"].iloc[0]
        if r.errores:
            secciones.append(f"En DistilBERT, {r.hermanas} de {r.errores} errores ({100*r.fraccion_hermanas:.1f} %) "
                             f"comparten área de nivel 1. Los otros {r.entre_areas} cruzan áreas. "
                             "Cruzar áreas indica distancia taxonómica; el proyecto puede ser interdisciplinar.")
        if "predicha_es_alternativa" in ej and len(ej):
            n=int(ej.predicha_es_alternativa.sum())
            secciones.append(f"En {n} de los {len(ej)} desaciertos ({100*n/len(ej):.1f} %), "
                             "la predicción coincide con otra etiqueta de nivel 2 del proyecto.")
    secciones+=["Pares dirigidos más frecuentes para DistilBERT. La fracción usa el soporte de la clase de origen.",
                tabla(pares[pares.modelo=="finetuning_texto"].head(8),["real","predicha","tipo","casos","fraccion_de_clase_real"]),
                "[Confusiones de todos los modelos](confusiones.csv) · [Ejemplos con ID de proyecto](ejemplos_errores.csv)"]
    if nivel=="nivel2" and len(ej):
        muestra=ej.sort_values("projectID").groupby("tipo",sort=False).head(2)
        columnas=["projectID","nivel2","finetuning_texto","tipo"]
        if "title" in ej:
            columnas.append("title")
        secciones+=["Ejemplos de test, seleccionados por menor ID de cada tipo de error.",
                    tabla(muestra,columnas)]
    secciones += ["## Configuración seleccionada por validación de nivel 2",
                  "![Matriz de la configuración seleccionada](confusion_seleccion_validacion.png)"]
    (out/"INFORME.md").write_text("\n\n".join(secciones)+"\n",encoding="utf-8")


def granularidad(out,p2,p1):
    p1=p1.set_index("projectID",verify_integrity=True)
    if set(p1.index)!=set(p2.projectID):
        raise ValueError("Los niveles no contienen los mismos ID de test.")
    p1=p1.loc[p2.projectID].reset_index()
    if not p1[["nivel1","nivel2"]].equals(p2[["nivel1","nivel2"]].reset_index(drop=True)):
        raise ValueError("El orden o las etiquetas difieren entre niveles.")
    r2=pd.read_csv(out/"nivel2/modelos.csv")
    r1=pd.read_csv(out/"nivel1/modelos.csv")
    comp=r2.merge(r1,on="modelo",suffixes=("_39","_6"))
    for m in ["accuracy","f1_macro"]:
        comp[f"delta_{m}"]=comp[f"{m}_6"]-comp[f"{m}_39"]
    comp.to_csv(out/"comparacion_niveles.csv",index=False)
    parrafos=["# Efecto de la granularidad",f"Se evalúan los mismos {len(p1)} proyectos en ambos niveles. "
              "En el nivel 1 se entrenan clasificadores de seis salidas. Se mantienen los hiperparámetros "
              "seleccionados en validación en el 4.3 para cada familia y representación. "
              "DistilBERT vuelve a partir de sus pesos públicos con la configuración seleccionada. "
              "Cada tarea tiene su propia clase mayoritaria y promedia el F1 sobre un inventario distinto.",
              tabla(comp,["modelo","accuracy_39","accuracy_6","f1_macro_39","f1_macro_6","delta_f1_macro"])]
    for familia in ["clasico","red"]:
        sub=comp[comp.modelo.str.startswith(familia+"_")]
        a=sub.sort_values("f1_macro_39",ascending=False).modelo.tolist()
        b=sub.sort_values("f1_macro_6",ascending=False).modelo.tolist()
        nombres=lambda seq:" > ".join(n.split("_",1)[1] for n in seq)
        parrafos.append(f"**{familia}.** Con 39 clases: {nombres(a)}. Con seis clases: {nombres(b)}. "
                        f"El orden observado {'se mantiene' if a==b else 'cambia'}. "
                        "Consulta los intervalos dentro de cada nivel para valorar la separación entre posiciones.")
    fig,ax=plt.subplots(figsize=(8,4.7))
    pos=np.arange(len(comp))
    ax.barh(pos-.18,comp.f1_macro_39,.36,label="39 clases",color="#246958")
    ax.barh(pos+.18,comp.f1_macro_6,.36,label="6 áreas",color="#8bbecb")
    ax.set_yticks(pos,labels=[NOMBRE[m] for m in comp.modelo])
    ax.set(xlabel="F1 macro",xlim=(0,1))
    ax.legend()
    guardar(fig,out/"granularidad.png")
    parrafos+=["![Comparación por granularidad](granularidad.png)", "[Informe de 39 clases](nivel2/INFORME.md) · [Informe de seis áreas](nivel1/INFORME.md)"]
    (out/"INFORME_4_4.md").write_text("\n\n".join(parrafos)+"\n",encoding="utf-8")


def ajustar_mlp(cfg, train, y, test, args):
    torch, dev = anterior.device_for(args.dispositivo)
    anterior.seed_all(torch)
    best = cfg["mejor"]
    k = len(np.unique(y))
    modelo = anterior.mlp(torch, train.shape[1], best["oculta"], k).to(dev)
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3)
    perdida = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(anterior.SEED)
    lote = cfg["opciones"]["lote_red"]
    for ep in range(best["epoca"]):
        modelo.train()
        orden = rng.permutation(len(y))
        for i in range(0, len(y), lote):
            ids = orden[i:i+lote]
            opt.zero_grad(set_to_none=True)
            salida = modelo(anterior.batch(torch, train, ids, dev))
            loss = perdida(salida, torch.as_tensor(y[ids], dtype=torch.long, device=dev))
            loss.backward()
            opt.step()
        print(f"  época {ep+1}/{best['epoca']}", flush=True)
    return anterior.predict_mlp(torch, modelo, test, dev, lote)


def ajustar_distilbert(base, cfg, train, test, enc, yt, args):
    torch, dev = anterior.device_for(args.dispositivo)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
    anterior.seed_all(torch)
    modelo_base, rev = cfg["modelo_base"], cfg["revision"]
    tok = AutoTokenizer.from_pretrained(modelo_base, revision=rev)
    mapa = dict(enumerate(enc.classes_.tolist()))
    modelo = AutoModelForSequenceClassification.from_pretrained(
        modelo_base, revision=rev, num_labels=len(mapa), id2label=mapa,
        label2id={v:k for k,v in mapa.items()}).to(dev)
    docs = anterior.summaries(base, pd.concat([train.projectID, test.projectID], ignore_index=True))
    dt = anterior.tokenized(tok, docs[:len(train)], yt)
    # Las etiquetas de test solo se usan para puntuar, después de la inferencia.
    dx = anterior.tokenized(tok, docs[len(train):], np.zeros(len(test), dtype=int))
    collate = DataCollatorWithPadding(tok)
    lote = cfg["opciones"]["lote_ft"]
    loader = torch.utils.data.DataLoader(dt, batch_size=lote, shuffle=True, collate_fn=collate,
                                         generator=torch.Generator().manual_seed(anterior.SEED))
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg["mejor"]["lr"], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=dev=="cuda")
    for ep in range(cfg["mejor"]["epoca"]):
        modelo.train()
        for paso, bloque in enumerate(loader, 1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev, enabled=dev=="cuda"):
                loss = modelo(**{k:v.to(dev) for k,v in bloque.items()}).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
            if paso % 200 == 0 or paso == len(loader):
                print(f"  época {ep+1}/{cfg['mejor']['epoca']} · lote {paso}/{len(loader)}",flush=True)
    dl = torch.utils.data.DataLoader(dx, batch_size=lote, collate_fn=collate)
    return anterior.predict_hf(torch, modelo, dl, dev)


def entrenar_nivel1(base, out, args, modelos):
    train, val, test = (anterior.labels(base, s) for s in ("train", "val", "test"))
    if len(set(train.projectID) | set(val.projectID) | set(test.projectID)) != len(train)+len(val)+len(test):
        raise ValueError("Hay proyectos compartidos por las particiones.")
    enc = LabelEncoder().fit(train.nivel1)
    if len(enc.classes_) != 6:
        raise ValueError("Se esperaban seis áreas en el entrenamiento.")
    yt = enc.transform(train.nivel1)
    destino = out / "nivel1"
    destino.mkdir(exist_ok=True, parents=True)
    preds = test.copy()
    preds["baseline"] = enc.classes_[np.bincount(yt).argmax()]
    for nombre in modelos[1:]:
        ficha = base / "resultados_4_3" / nombre / "seleccion.json"
        cfg = json.loads(ficha.read_text(encoding="utf-8"))
        if (cfg["firma_train"],cfg["firma_val"]) != (anterior.digest(train),anterior.digest(val)):
            raise ValueError(f"{nombre}: las particiones han cambiado desde el 4.3.")
        if cfg["familia"] != "finetuning" and cfg.get("generacion") != anterior.generacion(base, cfg["representacion"]):
            raise ValueError(f"{nombre}: regenera su selección en el 4.3.")
        # El identificador incluye configuración, áreas y orden de ambas particiones.
        huella = hashlib.sha256(ficha.read_bytes() + pd.concat([train,test])[["projectID","nivel1"]]
                                .to_csv(index=False, lineterminator="\n").encode()).hexdigest()
        ruta = destino / f"{nombre}.csv"
        if ruta.exists() and not args.repetir:
            guardado = pd.read_csv(ruta)
            if (guardado.huella.eq(huella).all() and guardado.projectID.equals(test.projectID)
                    and guardado.pred.isin(enc.classes_).all()):
                preds[nombre] = guardado.pred
                print(f"Reutilizando {nombre}", flush=True)
                continue
        print(f"Entrenando nivel 1: {nombre} · {cfg['mejor']}", flush=True)
        if cfg["familia"] == "finetuning":
            p = ajustar_distilbert(base,cfg,train,test,enc,yt,args)
        else:
            xt = anterior.matrix(base,cfg["representacion"],"train",len(train))
            xx = anterior.matrix(base,cfg["representacion"],"test",len(test))
            if cfg["familia"] == "red":
                p = ajustar_mlp(cfg,xt,yt,xx,args)
            else:
                modelo = OneVsRestClassifier(LogisticRegression(C=cfg["mejor"]["C"],solver="liblinear",
                                                                 max_iter=500,random_state=anterior.SEED))
                with threadpool_limits(limits=1):
                    modelo.fit(xt,yt)
                    p = modelo.predict(xx)
        preds[nombre] = enc.inverse_transform(np.asarray(p,dtype=int))
        temp = ruta.with_suffix(".tmp")
        pd.DataFrame({"projectID":test.projectID,"pred":preds[nombre],"huella":huella}).to_csv(temp,index=False)
        temp.replace(ruta)
    temporal = destino / "predicciones.tmp"
    preds.to_csv(temporal,index=False)
    temporal.replace(destino / "predicciones_test.csv")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accion",choices=["analizar","nivel1","todo"])
    parser.add_argument("--proyecto",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--dispositivo",choices=["auto","cpu","cuda"],default="auto")
    parser.add_argument("--replicas",type=int,default=5000)
    parser.add_argument("--repetir",action="store_true",help="Reentrenar modelos de seis clases completados")
    args=parser.parse_args()
    if args.replicas<1000:
        parser.error("Para el informe utiliza al menos 1000 réplicas.")
    base=args.proyecto.resolve()
    out=base/"resultados_4_4"
    out.mkdir(exist_ok=True)
    if args.accion in ["nivel1","todo"]:
        entrenar_nivel1(base, out, args, MODELOS)
    p2=pd.read_csv(base/"resultados_4_3/predicciones_test.csv")
    resultado=evaluar_nivel(p2,"nivel2",out/"nivel2",base,args.replicas)
    informe_nivel(p2,"nivel2",out/"nivel2",resultado,args.replicas)
    ruta=out/"nivel1/predicciones_test.csv"
    if ruta.exists():
        p1=pd.read_csv(ruta)
        resultado=evaluar_nivel(p1,"nivel1",out/"nivel1",base,args.replicas)
        informe_nivel(p1,"nivel1",out/"nivel1",resultado,args.replicas)
        granularidad(out,p2,p1)
    print(f"Resultados guardados en {out}",flush=True)


if __name__=="__main__":
    main()
