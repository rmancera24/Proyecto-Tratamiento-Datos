"""CORDIS · Apartado 5. Ejecutar desde PowerShell con el Python del proyecto."""
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from apartado_4_2 import carpeta_datos, cargar_matriz, generacion, etiquetas as etiquetas_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from threadpoolctl import threadpool_limits

SEMILLA = 42
PARTICIONES = ("train", "val", "test")
NUMERICAS = ["totalCost", "ecMaxContribution", "duracion_dias", "n_paises"]
NOMBRES = {"baseline": "Clase mayoritaria", "metadatos": "Solo metadatos",
           "texto": "Solo resumen", "combinado": "Resumen y metadatos"}


def codigos(cadena):
    valores = {s.strip().upper() for s in cadena.split(";") if s.strip()}
    if any(not re.fullmatch(r"[A-Z]{2}", s) for s in valores):
        raise ValueError(f"Código de país inesperado: {cadena}")
    return valores


def numero_paises(cadena):
    paises = set()
    for par in cadena.split():
        clave, separador, _ = par.partition("|")
        if not separador:
            raise ValueError(f"Se esperaba país|importe en {par}")
        paises.update(codigos(clave))
    return len(paises) if paises else np.nan


def leer(base):
    campos = ["projectID", "totalCost", "ecMaxContribution", "startDate",
              "endDate", "countryContr", "coordinatorCountry"]
    origen = pd.read_excel(carpeta_datos(base) / "projects.xlsx", usecols=campos, keep_default_na=False)
    origen = origen.set_index("projectID", verify_integrity=True)
    grupos, vistos = {}, set()
    for nombre in PARTICIONES:
        ruta = base / "resultados_4_2" / f"proyectos_{nombre}.csv"
        etiquetas = etiquetas_split(base, nombre)[["projectID", "nivel2"]].set_index("projectID", verify_integrity=True)
        if etiquetas.empty or etiquetas.index.hasnans or etiquetas.nivel2.isna().any():
            raise ValueError(f"Partición vacía o con etiquetas o ID ausentes: {ruta}")
        if vistos.intersection(etiquetas.index) or not etiquetas.index.isin(origen.index).all():
            raise ValueError(f"ID compartidos entre particiones o sin correspondencia en el Excel: {ruta}")
        vistos.update(etiquetas.index)
        tabla = etiquetas.join(origen, how="left")
        for campo in ["totalCost", "ecMaxContribution"]:
            tabla[campo] = pd.to_numeric(tabla[campo].replace("", np.nan), errors="raise")
        fechas = [pd.to_datetime(tabla[c].mask(tabla[c].eq(""))) for c in ["startDate", "endDate"]]
        tabla["duracion_dias"] = (fechas[1] - fechas[0]).dt.days
        tabla["n_paises"] = tabla.countryContr.map(numero_paises)
        if tabla[NUMERICAS].lt(0).any().any():
            raise ValueError("Hay valores negativos en los metadatos. Comprueba el origen.")
        grupos[nombre] = tabla
        print(f"{nombre}: {len(tabla)} proyectos", flush=True)
    return grupos


def matrices(base, grupos):
    generacion(base, "tfidf")
    train = grupos["train"]
    numeros = {n: np.log1p(g[NUMERICAS].to_numpy(dtype=float)) for n, g in grupos.items()}
    imputar = SimpleImputer(strategy="median", add_indicator=True).fit(numeros["train"])
    escalar = StandardScaler().fit(imputar.transform(numeros["train"]))
    paises = {n: [{s: 1 for s in codigos(c) or {"(ausente)"}} for c in g.coordinatorCountry]
              for n, g in grupos.items()}
    categorias = DictVectorizer().fit(paises["train"])
    meta = {}
    for n in grupos:
        meta[n] = sparse.hstack([escalar.transform(imputar.transform(numeros[n])),
                                 categorias.transform(paises[n])], format="csr")
    # El bloque administrativo tiene norma cuadrática media unitaria en entrenamiento.
    factor = np.sqrt(meta["train"].power(2).sum() / len(train))
    datos = {nombre: {} for nombre in ["metadatos", "texto", "combinado"]}
    for n, g in grupos.items():
        m = meta[n] / factor
        t = cargar_matriz(base, "tfidf", n)
        if t.shape[0] != len(g) or not np.isfinite(t.data).all():
            raise ValueError(f"Revisa la matriz TF-IDF y el CSV de {n}.")
        if n != "train" and t.shape[1] != datos["texto"]["train"].shape[1]:
            raise ValueError("Las matrices TF-IDF tienen distinto número de características.")
        datos["metadatos"][n] = m
        datos["texto"][n] = t
        datos["combinado"][n] = sparse.hstack([t, m], format="csr")
    return datos


def medir(y, pred, clases):
    return {"accuracy": accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, labels=clases, average="macro", zero_division=0)}


def seleccionar(datos, y, clases):
    elegidos, validacion = {}, []
    for nombre, x in datos.items():
        mejor = None
        for c in [0.1, 1., 10.]:
            modelo = OneVsRestClassifier(LogisticRegression(
                C=c, solver="liblinear", max_iter=500, random_state=SEMILLA))
            modelo.fit(x["train"], y["train"])
            metricas = medir(y["val"], modelo.predict(x["val"]), clases)
            fila = {"modelo": nombre, "C": c, **metricas}
            validacion.append(fila)
            print(f"{nombre:10s} C={c:4g}   F1 macro val={metricas['f1_macro']:.5f}", flush=True)
            criterio = (metricas["f1_macro"], metricas["accuracy"])
            if mejor is None or criterio > mejor:
                mejor = criterio
                elegidos[nombre] = (c, modelo)
    return elegidos, pd.DataFrame(validacion)


def intervalos(y, predicciones, k, repeticiones=5000):
    # Se muestrean los mismos proyectos para los tres modelos, con reposición dentro de clase.
    grupos = [np.flatnonzero(y == c) for c in range(k)]
    grupos = [g for g in grupos if g.size]
    rng = np.random.default_rng(SEMILLA)
    pares = [("combinado", "texto"), ("texto", "metadatos")]
    codificados = {m: k * y + predicciones[m] for m in ["metadatos", "texto", "combinado"]}

    def metricas(codigos_proyecto):
        cm = np.bincount(codigos_proyecto, minlength=k*k).reshape(k, k)
        tp = cm.diagonal()
        denominador = np.maximum(1, cm.sum(axis=0) + cm.sum(axis=1))
        return np.array([tp.sum() / cm.sum(), (2 * tp / denominador).mean()])

    obs = {m: metricas(v) for m, v in codificados.items()}
    boot = np.empty((repeticiones, len(pares), 2))
    for i in range(repeticiones):
        ind = np.concatenate([g[rng.integers(g.size, size=g.size)] for g in grupos])
        replica = {m: metricas(v[ind]) for m, v in codificados.items()}
        for j, (a, b) in enumerate(pares):
            boot[i, j] = replica[a] - replica[b]
    filas = []
    for j, (a, b) in enumerate(pares):
        for i, metrica in enumerate(["accuracy", "f1_macro"]):
            bajo, alto = np.quantile(boot[:, j, i], [.025, .975])
            filas.append([a, b, metrica, (obs[a] - obs[b])[i], bajo, alto])
    return pd.DataFrame(filas, columns=["modelo_A", "modelo_B", "metrica", "A_menos_B", "IC95_inf", "IC95_sup"])


def figura(res, salida):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.8))
    posiciones = np.arange(len(res))
    for metrica, etiqueta, color, desp in [("f1_macro", "F1 macro", "#006e70", -.19),
                                          ("accuracy", "Exactitud", "#6091b5", .19)]:
        barras = ax.barh(posiciones + desp, res[metrica], .34, label=etiqueta, color=color)
        ax.bar_label(barras, fmt="%.3f", padding=4, fontsize=9)
    ax.set_yticks(posiciones, [NOMBRES[m] for m in res.modelo])
    ax.invert_yaxis()
    ax.set(xlim=(0, min(1.09, res[["f1_macro", "accuracy"]].max().max()+.13)),
           xlabel="Puntuación en test", title="Clasificación de proyectos en 39 disciplinas")
    ax.legend(loc="upper right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(salida / "comparacion.png", dpi=180)
    plt.close(fig)


def ejecutar(base):
    grupos = leer(base)
    etiquetas = LabelEncoder().fit(grupos["train"].nivel2)
    y = {n: etiquetas.transform(g.nivel2) for n, g in grupos.items()}
    k = len(etiquetas.classes_)
    clases = np.arange(k)
    datos = matrices(base, grupos)
    with threadpool_limits(limits=1):
        modelos, val = seleccionar(datos, y, clases)
        pred = {"baseline": np.full(len(y["test"]), np.bincount(y["train"]).argmax())}
        pred.update({m: mod.predict(datos[m]["test"]) for m, (_, mod) in modelos.items()})
    filas, por_clase = [], []
    for m, p in pred.items():
        filas.append({"modelo": m, "C": modelos[m][0] if m in modelos else None,
                      **medir(y["test"], p, clases)})
        prec, rec, f1, soporte = precision_recall_fscore_support(y["test"], p, labels=clases, zero_division=0)
        por_clase.append(pd.DataFrame({"modelo": m, "clase": etiquetas.classes_, "soporte": soporte,
                                       "precision": prec, "recall": rec, "f1": f1}))
    res = pd.DataFrame(filas)
    print(res.to_string(index=False), flush=True)
    ic = intervalos(y["test"], pred, k)
    print(ic.to_string(index=False), flush=True)
    salida = base / "resultados_5"
    salida.mkdir(exist_ok=True)
    pred_frame = grupos["test"][["nivel2"]].assign(**{m: etiquetas.inverse_transform(p) for m, p in pred.items()})
    tablas = {"test": res, "validacion": val, "por_clase": pd.concat(por_clase),
              "intervalos": ic, "predicciones": pred_frame.reset_index()}
    for nombre, tabla in tablas.items():
        tabla.to_csv(salida / f"{nombre}.csv", index=False, encoding="utf-8-sig")
    figura(res, salida)
    print(f"Resultados guardados en {salida}")


def generar_informe(base):
    """Escribe el PDF de la extensión a partir de las tablas guardadas."""
    from matplotlib import get_data_path
    import json
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak
    from xml.sax.saxutils import escape

    ruta = base / 'resultados_5'
    dest=ruta / 'Informe_CORDIS_5.pdf'
    partes=json.loads((ruta.parent/'resultados_4_2/particiones_agrupadas.json').read_text(encoding='utf-8'))['proyectos']
    r=pd.read_csv(ruta/'test.csv').set_index('modelo')
    ic=pd.read_csv(ruta/'intervalos.csv').set_index(['modelo_A','modelo_B','metrica'])
    p=pd.read_csv(ruta/'predicciones.csv')
    pc=pd.read_csv(ruta/'por_clase.csv')
    labels={'baseline':'Clase mayoritaria','metadatos':'Solo metadatos','texto':'Solo resumen (TF-IDF)','combinado':'Resumen y metadatos'}
    b,m,t,c=[r.loc[i] for i in labels]
    def num(x, n=2): return f'{x:.{n}f}'.replace('.',',')
    def dif(x): return ('+' if x>0 else '')+num(100*x)
    def entero(x): return f'{x:,}'.replace(',','.')
    for nombre,archivo in [('Regular','DejaVuSans'), ('Negrita','DejaVuSans-Bold'), ('Titulo','DejaVuSerif')]:
     pdfmetrics.registerFont(TTFont(nombre, str(Path(get_data_path())/"fonts/ttf"/f"{archivo}.ttf")))
    azul='#17354B'; verde='#006D69'; gris='#4C626F'
    parts=[]
    def style(name,fs,ld,color=azul,font='Regular',after=6):
     return ParagraphStyle(name,fontName=font,fontSize=fs,leading=ld,textColor=colors.HexColor(color),spaceAfter=after)
    styles={'over':style('over',9,14,verde,'Negrita',10),'title':style('title',24,30,azul,'Titulo',11),
     'sub':style('sub',13,17,azul,'Negrita',5),'body':style('body',10,15,azul,'Regular',8),
     'note':style('note',8.4,12,gris,'Regular',8)}
    def par(txt,st='body'): parts.append(Paragraph(escape(txt),styles[st]))
    def table(rows,widths):
     tbl=Table(rows,colWidths=widths,hAlign='LEFT',repeatRows=1)
     tbl.setStyle(TableStyle([('FONTNAME',(0,0),(-1,0),'Negrita'),('FONTNAME',(0,1),(-1,-1),'Regular'),
       ('FONTSIZE',(0,0),(-1,-1),9),('TEXTCOLOR',(0,0),(-1,0),colors.white),
       ('BACKGROUND',(0,0),(-1,0),colors.HexColor(azul)),('TEXTCOLOR',(0,1),(-1,-1),colors.HexColor(azul)),
       ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#EAF3F2'),colors.white]),
       ('ALIGN',(1,0),(-1,-1),'RIGHT'),('LEFTPADDING',(0,0),(-1,-1),8),
       ('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),6),
       ('BOTTOMPADDING',(0,0),(-1,-1),6)]))
     parts.extend([tbl,Spacer(1,10)])
    def page(canvas,doc):
     w,h=A4
     canvas.setStrokeColor(colors.HexColor('#BDD0D1'));canvas.line(48,43,w-48,43)
     canvas.setFillColor(colors.HexColor(gris));canvas.setFont('Regular',8)
     canvas.drawString(48,29,'TRATAMIENTO DE DATOS    /    CORDIS · EuroSciVoc')
     canvas.drawRightString(w-48,29,f'Extensión     {doc.page}')
    par('PROYECTO CORDIS   /   APARTADO 5','over')
    par('¿Qué aporta el resumen?','title')
    par('Se clasificaron proyectos en 39 disciplinas de segundo nivel de EuroSciVoc. Para aislar la aportación del resumen se mantuvieron el algoritmo, las particiones y el presupuesto de ajuste, variando únicamente la información que recibe el clasificador.')
    par(f"Resultados en los {entero(len(p))} proyectos de prueba",'sub')
    table([['Entrada','C','Exactitud','F1 macro']]+[
     [lbl, '—' if key=='baseline' else str(float(r.loc[key,'C'])).rstrip('0').rstrip('.').replace('.',','),num(100*r.loc[key,'accuracy'])+' %',num(r.loc[key,'f1_macro'],4)] for key,lbl in labels.items()], [192,60,104,104])
    par('La referencia predice siempre biological sciences, la clase más frecuente en entrenamiento. El F1 macro asigna el mismo peso a cada disciplina. La exactitud indica la proporción de proyectos cuya disciplina se ha predicho correctamente.','note')
    par('¿Cuánto se consigue sin los resúmenes?','sub')
    par(f'Los metadatos alcanzan un F1 macro de {num(m.f1_macro,4)}, frente a {num(t.f1_macro,4)} con el resumen. Una vez descontado el baseline, los metadatos recuperan el {num(100*(m.f1_macro-b.f1_macro)/(t.f1_macro-b.f1_macro),1)} % de la mejora del modelo de texto. Este porcentaje compara puntuaciones en esta prueba. No estima la fracción de proyectos cuya disciplina viene determinada por datos administrativos.')
    contraste=ic.loc[('texto','metadatos','f1_macro')]
    par(f'La ventaja del resumen sobre los metadatos es de {num(100*contraste.A_menos_B)} puntos de F1 macro sobre 100. El intervalo pareado del 95 % va de {num(100*contraste.IC95_inf)} a {num(100*contraste.IC95_sup)} puntos.','note')
    par('¿Qué cambia al incorporar los metadatos al texto?','sub')
    d=ic.loc[('combinado','texto','f1_macro')]
    ac=ic.loc[('combinado','texto','accuracy')]
    g=int(((p.combinado==p.nivel2)&(p.texto!=p.nivel2)).sum())
    l=int(((p.combinado!=p.nivel2)&(p.texto==p.nivel2)).sum())
    par(f'El modelo combinado corrige {g} errores de la variante de texto y pierde {l} aciertos de esa misma variante. La diferencia neta es de {g-l:+d} proyectos. El cambio en F1 macro es de {dif(d.A_menos_B)} puntos sobre 100.')
    table([['Diferencia en test','Cambio (puntos)','IC del 95 % (puntos)']]+[[label,dif(row.A_menos_B),f'[{dif(row.IC95_inf)}, {dif(row.IC95_sup)}]'] for label,row in [('Combinado − texto · F1 macro',d),('Combinado − texto · exactitud',ac)]],[200,100,160])
    par('El intervalo del F1 macro incluye cero. Con este test, la dirección de la diferencia entre el combinado y el modelo de texto queda abierta.' if d.IC95_inf<=0<=d.IC95_sup else ('El intervalo del F1 macro queda por encima de cero. Añadir metadatos mejora el F1 macro en estas particiones.' if d.IC95_inf>0 else 'El intervalo del F1 macro queda por debajo de cero. En esta prueba el texto solo obtiene mejor F1 macro que la combinación.'),'note')
    parts.append(PageBreak())
    par('DISEÑO DEL EXPERIMENTO   /   INTERPRETACIÓN','over')
    par('Cómo se hizo la comparación','title')
    par('Muestra y selección','sub')
    par(f"De los 35.378 registros originales, 31.982 tienen etiqueta válida de nivel 2. Se usaron {entero(partes['train'])} para entrenamiento, {entero(partes['val'])} para validación y {entero(partes['test'])} para test. Se agruparon los resúmenes iguales tras normalizar mayúsculas y espacios. Cada grupo e identificador pertenece a una única partición.")
    par('Se entrenó una regresión logística uno contra el resto para cada entrada (liblinear, semilla 42). Se probaron tres valores de C (0,1, 1 y 10) y se eligió el mayor F1 macro de validación, usando exactitud en caso de empate. Las métricas finales proceden de los modelos ajustados en entrenamiento con el C seleccionado.')
    par('Qué recibe cada modelo','sub')
    par('Metadatos. Coste total, contribución máxima de la UE, duración en días y número de países distintos registrados en countryContr. Se contó cada país una vez, incluso con importe cero. Se añadió el país coordinador con una columna binaria por código. Las cuatro variables numéricas recibieron log(1 + x), imputación por mediana con indicadores de ausencia y estandarización. Faltaba la duración en 11 proyectos etiquetados.')
    par('Texto. Únicamente el resumen, transformado con el TF-IDF del 4.2 mediante minúsculas, stopwords inglesas, unigramas y bigramas, mínimo de tres documentos, máximo del 95 %, 30.000 términos como máximo, frecuencia sublineal y norma L2.')
    par('Combinación. Se concatenaron las columnas de TF-IDF y los metadatos. Antes de unirlos se dividió el bloque administrativo por la raíz de la media de sus normas cuadráticas en entrenamiento. Así sus normas tienen una escala comparable a la del texto. Todo el preprocesamiento se ajustó exclusivamente en entrenamiento.')
    par('Qué explican los errores','sub')
    fm=pc[pc.modelo=='metadatos'].copy()
    sin=int((fm.recall==0).sum())
    top=fm.sort_values(['f1','soporte'],ascending=False).iloc[0]
    par(f'Con metadatos solos, {sin} de las 39 disciplinas quedaron sin ningún acierto en test. La disciplina con mayor F1 para esta variante fue {top.clase} (F1 {num(top.f1,3)}, {int(top.soporte)} proyectos reales). Un presupuesto o una duración similares pueden corresponder a áreas científicas muy distintas.')
    par('El contraste principal compara el F1 macro de la combinación con el del resumen mediante 5.000 réplicas bootstrap pareadas y estratificadas por clase real. Los intervalos son percentiles del 95 % y reflejan la variabilidad de los proyectos de test con los modelos y los soportes de clase fijados. Otras convocatorias podrían presentar asociaciones distintas entre financiación y disciplina.','note')
    SimpleDocTemplate(str(dest),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=46,bottomMargin=54,
     title='¿Qué aporta el resumen? · Extensión CORDIS',author='Proyecto CORDIS | Tratamiento de datos').build(parts,onFirstPage=page,onLaterPages=page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proyecto", type=Path, default=Path(__file__).resolve().parent,
                        help="Carpeta que contiene datos y resultados_4_2.")
    parser.add_argument("--solo-informe", action="store_true", help="Regenerar el PDF a partir de los CSV existentes.")
    args = parser.parse_args()
    base = args.proyecto.resolve()
    if not args.solo_informe:
        ejecutar(base)
    generar_informe(base)
