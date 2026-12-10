"""CORDIS. Ejecuta el análisis 4.1 por defecto o el proyecto completo con la acción todo."""
import argparse
from apartado_4_2 import carpeta_datos
import ast
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

GENERAL = "Todos"
VALIDOS = "Con etiqueta"
AZUL = "#235878"
VERDE = "#087d77"
TIPOS = {
    "projectID": "Identificador entero", "acronym": "Texto", "title": "Texto",
    "summary": "Texto", "startDate": "Fecha", "endDate": "Fecha",
    "totalCost": "Número decimal", "ecMaxContribution": "Número decimal",
    "masterCall": "Texto", "subCall": "Texto", "fundingScheme": "Texto",
    "rcn": "Identificador entero", "topic": "Texto", "topic_title": "Texto",
    "countryContr": "Texto (país e importe)", "coordinatorCountry": "Código de país",
    "euroSciVocCode": "Lista de códigos en texto",
    "publicationID": "Lista de ID en texto", "patentID": "Lista de ID en texto",
}
# Patrón léxico separado de la medida de longitud (palabras separadas por espacios).
TOKEN = re.compile(r"\b[a-z]{3,}\b")
PASO = math.pi * (3 - math.sqrt(5))


def leer_proyectos(ruta):
    # "NA" puede ser un código literal. Solo se tratan como ausentes las celdas vacías.
    df = pd.read_excel(ruta, keep_default_na=False).replace(r"^\s*$", pd.NA, regex=True)
    for col in ["startDate", "endDate"]:
        df[col] = pd.to_datetime(df[col], errors="raise")
    if df.projectID.isna().any() or df.projectID.duplicated().any():
        raise ValueError("Revisa los projectID ausentes o repetidos.")
    return df


def obtener_etiquetas(proyectos, ruta_taxonomia):
    tax = pd.read_excel(ruta_taxonomia, dtype={"code": "Int64"})
    rutas = {}
    for fila in tax.dropna(subset=["code"]).itertuples():
        niveles = fila.full_path.strip("/").split("/")
        if len(niveles) >= 2:
            rutas[int(fila.code)] = tuple(niveles[:2])
    filas = []
    for bruto in proyectos.euroSciVocCode:
        codigos = [] if pd.isna(bruto) else ast.literal_eval(bruto)
        validos = [int(c) for c in codigos if int(c) in rutas]
        if validos:
            codigo = validos[0]
            nivel1, nivel2 = rutas[codigo]
            otras = list(dict.fromkeys(rutas[c][1] for c in validos if rutas[c][1] != nivel2))
            filas.append((codigo, nivel1, nivel2, " | ".join(otras), "Válido",
                          int(codigos[0]) != codigo))
        else:
            motivo = "Sin códigos" if not codigos else "Sin ancestro válido"
            filas.append((None, None, None, "", motivo, False))
    return pd.DataFrame(filas, index=proyectos.index,
                        columns=["codigo_elegido", "nivel1", "nivel2", "otras_nivel2",
                                 "estado", "recuperado_con_codigo_posterior"]
                        ).astype({"codigo_elegido": "Int64"})


def paises_distintos(valor):
    if pd.isna(valor):
        return []
    return list(dict.fromkeys(p.strip() for p in valor.split(";") if p.strip()))


def contar_palabras(resumenes):
    frecuencias = Counter()
    for resumen in resumenes.dropna():
        frecuencias.update(t for t in TOKEN.findall(resumen.lower()) if t not in ENGLISH_STOP_WORDS)
    return frecuencias


def nube(frecuencias, archivo):
    """Sitúa los términos en espiral, con tamaño creciente con su frecuencia."""
    palabras = frecuencias.most_common(65)
    ancho, alto = 1400, 670
    lienzo = Image.new("RGB", (ancho, alto), "white")
    dibujo = ImageDraw.Draw(lienzo)
    fuente = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    cajas = []
    colores = [AZUL, VERDE, "#735581", "#466679", "#99652e"]
    for i, (termino, n) in enumerate(palabras):
        size = round(15 + 65 * (n / palabras[0][1])**0.8)
        font = ImageFont.truetype(str(fuente), size)
        left, top, right, bottom = dibujo.textbbox((0, 0), termino, font=font)
        w, h = right - left, bottom - top
        for k in range(6500):
            radio = math.sqrt(k) * 5.4
            x = round(ancho/2 + 1.65 * radio * math.cos(k*PASO + i) - w/2)
            y = round(alto/2 + radio * math.sin(k*PASO + i) - h/2)
            if x < 5 or y < 5 or x+w+5 > ancho or y+h+5 > alto:
                continue
            if any(x < b+4 and x+w+4 > a and y < d+4 and y+h+4 > c for a,c,b,d in cajas):
                continue
            dibujo.text((x-left, y-top), termino, font=font, fill=colores[i % len(colores)])
            cajas.append((x, y, x+w, y+h))
            break
    lienzo.save(archivo)


def guardar_figura(fig, ruta):
    fig.tight_layout()
    fig.savefig(ruta, dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def barras(serie, xlabel, ruta, tamano):
    fig, ax = plt.subplots(figsize=tamano)
    barras = ax.barh(serie.index, serie.values, color=VERDE)
    ax.invert_yaxis()
    ax.bar_label(barras, padding=4, fontsize=8)
    ax.margins(x=.16)
    ax.set_xlabel(xlabel)
    guardar_figura(fig, ruta)


def analizar(datos, salida):
    tablas = salida / "tablas"
    figs = salida / "figuras"
    local = salida / "salidas_locales"
    for carpeta in [tablas, figs, local]:
        carpeta.mkdir(parents=True, exist_ok=True)

    def tabla(nombre, frame):
        frame.to_csv(tablas / (nombre + ".csv"), index=False, encoding="utf-8-sig")

    original = leer_proyectos(datos / "projects.xlsx")
    ficha = pd.DataFrame({"tipo": pd.Series(TIPOS), "dtype_pandas": original.dtypes.astype(str),
                          "ausentes": original.isna().sum()})
    ficha["ausentes_pct"] = (100 * ficha.ausentes / len(original)).round(2)
    tabla("variables", ficha.rename_axis("variable").reset_index())
    etiq = obtener_etiquetas(original, datos / "SciVocCodes.xlsx")
    df = original.join(etiq)
    df["palabras"] = df.summary.str.split().str.len()
    df["caracteres"] = df.summary.str.len()
    validos = df.dropna(subset=["nivel2"])
    df[["projectID", *etiq.columns]].to_csv(local / "etiquetas.csv", index=False,
                                           encoding="utf-8-sig")
    tabla("seleccion", df.estado.value_counts().rename_axis("estado").reset_index(name="proyectos"))
    recuperados = validos.loc[validos.recuperado_con_codigo_posterior]
    tabla("codigos_posteriores", recuperados[["projectID", "euroSciVocCode", "codigo_elegido", "nivel2"]])
    clases = validos.groupby(["nivel1","nivel2"]).size().rename("proyectos").reset_index()
    clases = clases.sort_values(["proyectos","nivel2"], ascending=[False, True])
    clases["porcentaje"] = (100 * clases.proyectos / len(validos)).round(3)
    tabla("clases", clases)
    p = clases.proyectos.iloc[0] / len(validos)
    k = len(clases)
    tabla("baseline", pd.DataFrame([{
        "clase_predicha": clases.nivel2.iloc[0], "proyectos_evaluados": len(validos),
        "aciertos": clases.proyectos.iloc[0], "accuracy": p, "macro_f1": 2*p/(1+p)/k,
        "razon_max_min": clases.proyectos.iloc[0] / clases.proyectos.iloc[-1]}]))
    grupos = {GENERAL: df, VALIDOS: validos}
    estadisticas = []
    for nombre, grupo in grupos.items():
        for columna in ["palabras", "caracteres"]:
            valores = grupo[columna].dropna()
            estadisticas.append({"conjunto": nombre, "unidad": columna, "n": len(valores),
                                 "media": valores.mean(), "desv_tipica": valores.std(),
                                 "min": valores.min(), "p25": valores.quantile(.25),
                                 "mediana": valores.median(), "p75": valores.quantile(.75),
                                 "max": valores.max()})
    tabla("longitudes", pd.DataFrame(estadisticas).round(2))
    anios = pd.DataFrame({n:g.startDate.dt.year.astype("Int64").value_counts()
                          for n,g in grupos.items()}).sort_index().fillna(0).astype(int)
    paises = pd.DataFrame({n:g.coordinatorCountry.map(paises_distintos).explode().value_counts()
                           for n,g in grupos.items()}).fillna(0).astype(int).sort_values(GENERAL, ascending=False)
    tabla("anios", anios.rename_axis("año_inicio").reset_index())
    tabla("paises", paises.rename_axis("pais_coordinador").reset_index())
    terminos = contar_palabras(validos.summary)
    top = pd.DataFrame(terminos.most_common(100), columns=["termino","apariciones"])
    tabla("terminos", top)
    # Dos proyectos por clase, por ID, para poder recuperar los ejemplos en el Excel.
    ej = validos.sort_values(["nivel2","projectID"]).groupby("nivel2").head(2).copy()
    ej["fragmento"] = ej.summary.fillna("").str.split().map(lambda s: " ".join(s[:42]) + ("…" if len(s)>42 else ""))
    tabla("ejemplos", ej[["nivel1","nivel2","projectID","title","fragmento"]])

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "font.size": 10})
    barras(clases.set_index("nivel2").proyectos, "Proyectos con etiqueta válida",
           figs / "clases.png", (10.5, 11))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = range(0, int(df.palabras.max())+11, 10)
    for nombre, grupo in grupos.items():
        ax.hist(grupo.palabras.dropna(), bins=bins, histtype="step", linewidth=1.8,
                color=AZUL if nombre == GENERAL else VERDE, label=nombre)
    ax.set(xlabel="Palabras por resumen (intervalos de 10)", ylabel="Proyectos")
    ax.legend(frameon=False)
    guardar_figura(fig, figs / "longitudes.png")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    anios.plot.bar(ax=ax, color=[AZUL, VERDE], rot=0, width=.8)
    ax.set(xlabel="Año de inicio", ylabel="Proyectos")
    ax.legend(frameon=False)
    guardar_figura(fig, figs / "anios.png")
    barras(paises[GENERAL].head(12), "Proyectos del conjunto original",
           figs / "paises.png", (7.2, 4))
    barras(top.head(15).set_index("termino").apariciones, "Apariciones en los resúmenes con etiqueta",
           figs / "terminos.png", (7.2, 4.5))
    nube(terminos, figs / "nube.png")
    print(f"Origen: {len(df)} proyectos y {len(original.columns)} variables")
    print(f"Con etiqueta: {len(validos)} ({len(validos)/len(df):.2%}) | {k} clases de nivel 2")
    print(f"Mayoritaria: {clases.nivel2.iloc[0]} | Accuracy: {p:.4%} | F1 macro: {2*p/(1+p)/k:.5f}")
    print(f"Tablas y figuras: {salida.resolve()}")


def ejecutar_todo(base, dispositivo):
    """Ejecuta cada apartado en orden con el mismo intérprete de Python."""
    equipo_torch = "cuda" if dispositivo == "gpu" else dispositivo
    etapas = [
        ("apartado_4_2.py", "todos", "--dispositivo", dispositivo),
        ("apartado_4_3.py", "clasico"),
        ("apartado_4_3.py", "red", "--dispositivo", equipo_torch),
        ("apartado_4_3.py", "finetuning", "--dispositivo", equipo_torch),
        ("apartado_4_3.py", "evaluar", "--dispositivo", equipo_torch),
        ("apartado_4_4.py", "todo", "--dispositivo", equipo_torch),
        ("apartado_5.py",),
    ]
    analizar(carpeta_datos(base), base)
    for script, *opciones in etapas:
        print("Ejecutando", script, *opciones, flush=True)
        subprocess.run([sys.executable, str(base / script), *opciones], cwd=base, check=True)


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accion", nargs="?", choices=("4.1", "todo"), default="4.1")
    parser.add_argument("--datos", type=Path, help="Carpeta con ambos Excel para el apartado 4.1.")
    parser.add_argument("--salida", type=Path, help="Directorio de resultados para el apartado 4.1.")
    parser.add_argument("--dispositivo", choices=("auto", "cpu", "gpu"), default="auto",
                        help="Dispositivo para los Transformers y redes en la ejecución completa.")
    args = parser.parse_args()
    if args.accion == "todo":
        if args.datos is not None or args.salida is not None:
            parser.error("Para todo, coloca los Excel en datos/ y ejecuta desde la copia de proyecto deseada. "
                         "--datos y --salida se aplican al apartado 4.1.")
        ejecutar_todo(base, args.dispositivo)
    else:
        analizar(args.datos or carpeta_datos(base), args.salida or base)
