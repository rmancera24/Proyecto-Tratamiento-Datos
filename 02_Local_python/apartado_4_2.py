"""CORDIS 4.2. Uso: python apartado_4_2.py transformer --dispositivo auto"""
import argparse
import hashlib
import json
import zlib
from uuid import uuid4
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import sparse

BASE = Path(__file__).resolve().parent
SALIDA = BASE / "resultados_4_2"
MODELO = "sentence-transformers/all-MiniLM-L6-v2"
LIMITE = 256
PARTICIONES = ("train", "val", "test")


COLUMNAS = ["projectID", "nivel1", "nivel2"]


def carpeta_datos(base):
    local = base / "datos"
    if local.is_dir() or not (base.parent / "datos").is_dir():
        return local
    return base.parent / "datos"


def sha256(ruta):
    huella = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1024 * 1024), b""):
            huella.update(bloque)
    return huella.hexdigest()


def ruta_matriz(carpeta, rep, split):
    extension = "npz" if rep == "tfidf" else "npy"
    return carpeta / f"{rep}_{split}.{extension}"


def etiquetas(base, split):
    carpeta = base / "resultados_4_2"
    ruta = carpeta / f"proyectos_{split}.csv"
    protocolo = carpeta / "particiones_agrupadas.json"
    if not protocolo.is_file():
        raise ValueError("Falta la partición agrupada. Ejecuta primero el nuevo 4.2.")
    firmas = json.loads(protocolo.read_text(encoding="utf-8"))["sha256_csv"]
    if sha256(ruta) != firmas[split]:
        raise ValueError(f"{ruta.name} difiere de la asignación del 4.2.")
    return pd.read_csv(ruta, usecols=COLUMNAS)[COLUMNAS]


def guardar_matriz(carpeta, rep, split, grupo, generacion, matriz):
    # Se calcula la huella del archivo temporal de esta ejecución antes de publicarlo.
    ruta = ruta_matriz(carpeta, rep, split)
    with NamedTemporaryFile(dir=carpeta, suffix=ruta.suffix, delete=False) as salida:
        provisional = Path(salida.name)
    ficha_temporal = None
    try:
        if rep == "tfidf":
            sparse.save_npz(provisional, matriz)
        else:
            np.save(provisional, matriz)
        ficha = {"generacion": generacion, "sha256": sha256(provisional),
                 "filas": grupo[COLUMNAS].to_dict(orient="split")["data"]}
        with NamedTemporaryFile("w", dir=carpeta, delete=False, encoding="utf-8") as f:
            ficha_temporal = Path(f.name)
            json.dump(ficha, f, ensure_ascii=False)
        provisional.replace(ruta)
        ficha_temporal.replace(ruta.with_suffix(".filas.json"))
    finally:
        provisional.unlink(missing_ok=True)
        if ficha_temporal is not None:
            ficha_temporal.unlink(missing_ok=True)


def ficha_matriz(carpeta, rep, split):
    ruta = ruta_matriz(carpeta, rep, split).with_suffix(".filas.json")
    if not ruta.is_file():
        raise ValueError(f"Falta {ruta.name}. Regenera {rep} con el 4.2 actualizado.")
    return json.loads(ruta.read_text(encoding="utf-8"))


def generacion(base, rep):
    carpeta = base / "resultados_4_2"
    lotes = {ficha_matriz(carpeta, rep, s)["generacion"] for s in PARTICIONES}
    if len(lotes) != 1:
        raise ValueError(f"Las tres matrices de {rep} proceden de ejecuciones distintas.")
    return lotes.pop()


def cargar_matriz(base, rep, split):
    carpeta = base / "resultados_4_2"
    ruta = ruta_matriz(carpeta, rep, split)
    ficha = ficha_matriz(carpeta, rep, split)
    esperado = etiquetas(base, split)
    filas = pd.DataFrame(ficha["filas"], columns=COLUMNAS)
    if not filas.equals(esperado) or sha256(ruta) != ficha["sha256"]:
        raise ValueError(f"{ruta.name}: el contenido, el orden de ID o las etiquetas difieren del 4.2.")
    x = sparse.load_npz(ruta).tocsr() if rep == "tfidf" else np.load(ruta, mmap_mode="r")
    if x.ndim != 2 or x.shape[0] != len(esperado):
        raise ValueError(f"Número de filas inesperado en {ruta.name}.")
    return x


def preparar_particiones():
    from sklearn.model_selection import StratifiedGroupKFold

    columnas = COLUMNAS
    proyectos = pd.read_excel(carpeta_datos(BASE) / "projects.xlsx", usecols=["projectID", "summary"])
    tabla_etiquetas = pd.read_csv(BASE / "salidas_locales/etiquetas.csv", usecols=columnas)
    datos = tabla_etiquetas.dropna(subset=["nivel2"]).sort_values("projectID").reset_index(drop=True)
    datos = datos.merge(proyectos, on="projectID", how="left", validate="one_to_one")
    claves = datos.summary.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    if claves.isna().any() or claves.eq("").any() or datos[columnas].isna().any().any():
        raise ValueError("Hay resúmenes o etiquetas incompletos.")
    grupos = {}
    protocolo = SALIDA / "particiones_agrupadas.json"
    archivo = lambda n: SALIDA / f"proyectos_{n}.csv"
    if protocolo.exists():
        for n in PARTICIONES:
            grupo = etiquetas(BASE, n)
            grupos[n] = grupo.merge(datos, on=columnas, how="left", validate="one_to_one")
        anterior = json.loads(protocolo.read_text(encoding="utf-8"))
        if anterior["firma_textos"] != firma_textos(datos):
            raise ValueError("Los textos o etiquetas han cambiado. Usa otra carpeta para este experimento.")
    else:
        if any(archivo(n).exists() for n in PARTICIONES):
            raise ValueError("Se encontraron particiones sin protocolo. Extrae el ZIP en una carpeta nueva.")
        bloques = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
        asignacion = np.full(len(datos), "train", dtype=object)
        for i, (_, indices) in enumerate(bloques.split(datos, datos.nivel2, groups=claves)):
            if i < 2:
                asignacion[indices] = ("test", "val")[i]
        grupos = {n: datos.loc[asignacion == n].reset_index(drop=True) for n in PARTICIONES}

    vistos, textos = set(), set()
    for n, g in grupos.items():
        ids = set(g.projectID)
        claves_g = set(g.summary.str.lower().str.replace(r"\s+", " ", regex=True).str.strip())
        if (len(ids) != len(g) or vistos & ids or textos & claves_g or g.summary.isna().any()
                or set(g.nivel2) != set(datos.nivel2)):
            raise ValueError(f"{n}: solapamiento, clase ausente o datos incompletos.")
        vistos.update(ids)
        textos.update(claves_g)
    if vistos != set(datos.projectID):
        raise ValueError("La partición no cubre todos los ID válidos.")
    if not protocolo.exists():
        for n, g in grupos.items():
            g[columnas].to_csv(archivo(n), index=False)
        resumen = {"metodo": "StratifiedGroupKFold", "semilla": 42, "bloques": 7,
                   "proyectos": {n: len(g) for n, g in grupos.items()},
                   "grupos_repetidos": int((claves.value_counts() > 1).sum()),
                   "resumenes_compartidos": 0, "firma_textos": firma_textos(datos),
                   "sha256_csv": {n: sha256(archivo(n)) for n in PARTICIONES}}
        protocolo.write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    print("Particiones sin resúmenes compartidos:", {n: len(g) for n,g in grupos.items()}, flush=True)
    return grupos


def firma_textos(datos):
    contenido = datos[["projectID", "nivel1", "nivel2", "summary"]].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(contenido.encode("utf-8")).hexdigest()


def tfidf(grupos):
    ejecucion = uuid4().hex
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizador = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                                  min_df=3, max_df=0.95, max_features=30000, sublinear_tf=True,
                                  norm="l2", dtype=np.float32)
    vectorizador.fit(grupos["train"].summary)
    joblib.dump(vectorizador, SALIDA / "vectorizador_tfidf.joblib")
    for n, grupo in grupos.items():
        matriz = vectorizador.transform(grupo.summary)
        guardar_matriz(SALIDA, "tfidf", n, grupo, ejecucion, matriz)
        print(f"TF-IDF {n}: {matriz.shape}", flush=True)


def hash_estable(palabra):
    return zlib.crc32(palabra.encode("utf-8"))


def word2vec(grupos):
    ejecucion = uuid4().hex
    import joblib
    from sklearn.preprocessing import StandardScaler
    from gensim.models import Word2Vec
    from sklearn.feature_extraction.text import TfidfVectorizer
    analizar = TfidfVectorizer(lowercase=True, stop_words="english").build_analyzer()
    corpus = [analizar(s) for s in grupos["train"].summary]
    from gensim.models.callbacks import CallbackAny2Vec

    class Progreso(CallbackAny2Vec):
        def __init__(self):
            self.epoca = 0

        def on_epoch_end(self, modelo):
            self.epoca += 1
            print(f"Word2Vec: época {self.epoca}/10 completada", flush=True)

    print("Word2Vec en CPU: 100 dimensiones y 10 épocas.", flush=True)
    modelo = Word2Vec(callbacks=[Progreso()], sentences=corpus, vector_size=100, window=5, min_count=3, sg=1,
                      epochs=10, workers=1, seed=42, hashfxn=hash_estable)
    del corpus
    modelo.wv.save(str(SALIDA / "vectores_palabras.kv"))
    filas = []
    escalador = StandardScaler()
    for n in PARTICIONES:
        grupo = grupos[n]
        matriz = np.zeros((len(grupo), 100), dtype=np.float32)
        total = oov = vacios = 0
        for i, texto in enumerate(grupo.summary):
            palabras = analizar(texto)
            conocidas = [p for p in palabras if p in modelo.wv]
            total += len(palabras)
            oov += len(palabras) - len(conocidas)
            if conocidas:
                matriz[i] = modelo.wv[conocidas].mean(axis=0)
            else:
                vacios += 1
        if n == "train":
            escalador.fit(matriz)
            joblib.dump(escalador, SALIDA / "escalador_word2vec.joblib")
        matriz = escalador.transform(matriz)
        guardar_matriz(SALIDA, "word2vec", n, grupo, ejecucion, matriz)
        filas.append(dict(particion=n, tokens=total, tokens_oov=oov, porcentaje_oov=100*oov/max(1,total),
                          documentos_sin_vector=vacios))
        print(f"Word2Vec {n}: {matriz.shape}", flush=True)
    pd.DataFrame(filas).to_csv(SALIDA / "cobertura_word2vec.csv", index=False)


def crear_sesion(ruta, dispositivo, perfil=None):
    import onnxruntime as ort
    opciones = ort.SessionOptions()
    providers = ["CPUExecutionProvider"]
    if dispositivo == "gpu":
        opciones.enable_mem_pattern = False
        opciones.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opciones.enable_profiling = True
        opciones.profile_file_prefix = str(perfil)
        providers.insert(0, ("DmlExecutionProvider", {"device_id": 0}))
    return ort.InferenceSession(ruta, sess_options=opciones, providers=providers)


def calcular(textos, tokenizer, sesion):
    tokens = tokenizer.encode_batch(textos)
    mascara = np.asarray([t.attention_mask for t in tokens], dtype=np.int64)
    entradas = {"input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
                "attention_mask": mascara,
                "token_type_ids": np.asarray([t.type_ids for t in tokens], dtype=np.int64)}
    feed = {dato.name: entradas[dato.name] for dato in sesion.get_inputs()}
    ocultos = sesion.run(["last_hidden_state"], feed)[0]
    pesos = mascara[:, :, None].astype(np.float32)
    media = (ocultos * pesos).sum(axis=1) / np.maximum(pesos.sum(axis=1), 1)
    vectores = media / np.maximum(np.linalg.norm(media, axis=1, keepdims=True), 1e-12)
    if vectores.shape != (len(textos), 384) or not np.isfinite(vectores).all():
        raise ValueError("El modelo produjo vectores inesperados.")
    return vectores, sum(bool(t.overflowing) for t in tokens)


def preparar_transformer(modo):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(hf_hub_download(MODELO, "tokenizer.json"))
    tok.enable_truncation(max_length=LIMITE)
    tok.enable_padding(length=LIMITE, pad_id=tok.token_to_id("[PAD]"), pad_token="[PAD]")
    ruta = hf_hub_download(MODELO, "onnx/model.onnx")
    muestra = ["A European research project about communications."]
    if modo == "gpu" and "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("DirectML no está disponible. Usa --dispositivo cpu o auto.")
    if modo != "cpu" and "DmlExecutionProvider" in ort.get_available_providers():
        try:
            with TemporaryDirectory() as carpeta:
                sesion = crear_sesion(ruta, "gpu", Path(carpeta) / "directml")
                calcular(muestra, tok, sesion)
                eventos = json.loads(Path(sesion.end_profiling()).read_text(encoding="utf-8"))
                if not any(e.get("args", {}).get("provider") == "DmlExecutionProvider" for e in eventos):
                    raise RuntimeError("La prueba no registró operaciones en DirectML.")
            return ruta, tok, sesion, "gpu"
        except Exception as error:
            if modo == "gpu":
                raise
            print(f"Prueba DirectML fallida. Se utilizará CPU. Detalle: {error}", flush=True)
    sesion = crear_sesion(ruta, "cpu")
    calcular(muestra, tok, sesion)
    return ruta, tok, sesion, "cpu"


def transformer(args):
    ejecucion = uuid4().hex
    ruta, tok, sesion, dispositivo = preparar_transformer(args.dispositivo)
    print(f"Prueba correcta: {dispositivo.upper()} | Dimensión: 384", flush=True)
    if args.prueba:
        return
    grupos = preparar_particiones()
    lote = args.lote or (32 if dispositivo == "gpu" else 8)
    filas = []
    for n, grupo in grupos.items():
        matriz = np.empty((len(grupo), 384), dtype=np.float32)
        pos = truncados = 0
        while pos < len(grupo):
            textos = grupo.summary.iloc[pos:pos+lote].tolist()
            try:
                vectores, recorte = calcular(textos, tok, sesion)
            except Exception as error:
                if args.dispositivo != "auto" or dispositivo != "gpu":
                    raise
                print(f"DirectML falló en {n}, fila {pos}. Se continúa en CPU: {error}", flush=True)
                sesion = crear_sesion(ruta, "cpu")
                dispositivo = "cpu"
                lote = min(lote, 8)
                continue
            matriz[pos:pos+len(textos)] = vectores
            truncados += recorte
            pos += len(textos)
            if pos % (20*lote) == 0:
                print(f"{n}: {pos}/{len(grupo)}", flush=True)
        guardar_matriz(SALIDA, "transformer", n, grupo, ejecucion, matriz)
        filas.append(dict(particion=n, documentos=pos, documentos_truncados=truncados,
                          porcentaje_truncado=100*truncados/pos))
        print(f"Transformer {n}: {matriz.shape}", flush=True)
    temporal = SALIDA / "truncado_transformer.tmp.csv"
    pd.DataFrame(filas).to_csv(temporal, index=False)
    temporal.replace(SALIDA / "truncado_transformer.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metodo", choices=("tfidf", "word2vec", "transformer", "todos"))
    parser.add_argument("--dispositivo", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--lote", type=int, help="Resúmenes por lote del Transformer")
    parser.add_argument("--prueba", action="store_true", help="Probar el Transformer con una frase")
    args = parser.parse_args()
    if args.lote is not None and args.lote < 1:
        parser.error("--lote debe ser positivo")
    if args.prueba and args.metodo != "transformer":
        parser.error("--prueba se usa con el método transformer")
    SALIDA.mkdir(exist_ok=True)
    if args.metodo in ("tfidf", "word2vec", "todos"):
        grupos = preparar_particiones()
        if args.metodo in ("tfidf", "todos"):
            tfidf(grupos)
        if args.metodo in ("word2vec", "todos"):
            word2vec(grupos)
    if args.metodo in ("transformer", "todos"):
        transformer(args)


if __name__ == "__main__":
    main()
