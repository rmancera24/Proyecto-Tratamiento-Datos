"""Modelado CORDIS. python apartado_4_3.py --help"""
import argparse
import hashlib
import json
import random
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import mkdtemp

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits
from apartado_4_2 import carpeta_datos, etiquetas as labels, generacion, cargar_matriz

REPS = ("tfidf", "word2vec", "transformer")
SEED = 42
HF_MODEL = "distilbert/distilbert-base-uncased"
HF_REV = "12040accade4e8a0f71eabdb258fecc2e7e948be"


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)



def digest(df):
    return hashlib.sha256(df[["projectID", "nivel2"]].to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def matrix(base, rep, split, length):
    x = cargar_matriz(base, rep, split)
    if x.shape[0] != length:
        raise ValueError(f"{rep}_{split}: longitud incompatible con las etiquetas.")
    return x


def curva(filas, familia, destino):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    if familia == "clasico":
        ax.semilogx(filas.C, filas.f1_macro, "o-")
        ax.set_xlabel("Regularización C")
    else:
        parametro = "lr" if familia == "finetuning" else "oculta"
        for valor, g in filas.groupby(parametro):
            ax.plot(g.epoca, g.f1_macro, "o-", label=f"{parametro} = {valor:g}")
        ax.legend(frameon=False)
        ax.set_xlabel("Época")
    ax.set_ylabel("F1 macro en validación")
    ax.set_title(destino.parent.parent.name.replace("_", " · "))
    fig.tight_layout()
    fig.savefig(destino, dpi=160)
    plt.close(fig)


def summaries(base, ids):
    df = pd.read_excel(carpeta_datos(base) / "projects.xlsx", usecols=["projectID", "summary"])
    docs = ids.map(df.set_index("projectID", verify_integrity=True).summary)
    if docs.isna().any():
        raise ValueError("Hay proyectos sin resumen para los ID de la partición.")
    return docs.tolist()


def score(y, pred, k):
    return {"accuracy": float(accuracy_score(y, pred)),
            "f1_macro": float(f1_score(y, pred, labels=np.arange(k), average="macro", zero_division=0))}


def wins(row, best):
    return best is None or (row["f1_macro"], row["accuracy"]) > (best["f1_macro"], best["accuracy"])


def classical(xt, yt, xv, yv, k, folder):
    rows, best = [], None
    for c in (0.1, 1.0, 10.0):
        model = OneVsRestClassifier(LogisticRegression(C=c, solver="liblinear", max_iter=500,
                                                        random_state=SEED))
        with threadpool_limits(limits=1):
            model.fit(xt, yt)
            pred = model.predict(xv)
        row = {"C": c, **score(yv, pred, k)}
        rows.append(row)
        print(row, flush=True)
        if wins(row, best):
            joblib.dump(model, folder / "modelo.joblib", compress=3)
            best = row
    return rows, best


def device_for(mode):
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise SystemExit(f"PyTorch no se ha podido cargar. Usa el cuaderno Colab o un entorno con PyTorch funcional.\n{exc}")
    if mode == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA solicitada y no disponible. Usa --dispositivo cpu o auto.")
    dev = "cuda" if mode != "cpu" and torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    print("Dispositivo:", dev, flush=True)
    return torch, dev


def seed_all(torch):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def mlp(torch, size, width, k):
    nn = torch.nn
    return nn.Sequential(nn.Linear(size, width), nn.ReLU(), nn.Dropout(0.25), nn.Linear(width, k))


def batch(torch, x, idx, dev):
    part = x[idx]
    if sparse.issparse(part):
        part = part.toarray()  # Densifica un único minibatch de TF-IDF.
    return torch.tensor(part, dtype=torch.float32, device=dev)


def predict_mlp(torch, model, x, dev, bs):
    model.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, x.shape[0], bs):
            logits = model(batch(torch, x, slice(i, i + bs), dev))
            preds.extend(logits.argmax(dim=1).cpu().tolist())
    return np.asarray(preds)


def neural(xt, yt, xv, yv, k, folder, args):
    torch, dev = device_for(args.dispositivo)
    rows, best = [], None
    for width in (64, 128):
        seed_all(torch)
        rng = np.random.default_rng(SEED)
        model = mlp(torch, xt.shape[1], width, k).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = torch.nn.CrossEntropyLoss()
        local, stale = None, 0
        for epoch in range(1, args.epocas_red + 1):
            model.train()
            order = rng.permutation(len(yt))
            loss_sum = 0.
            for i in range(0, len(yt), args.lote_red):
                idx = order[i:i + args.lote_red]
                opt.zero_grad(set_to_none=True)
                logits = model(batch(torch, xt, idx, dev))
                loss = criterion(logits, torch.as_tensor(yt[idx], dtype=torch.long, device=dev))
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(idx)
            pred = predict_mlp(torch, model, xv, dev, args.lote_red)
            row = dict(oculta=width, epoca=epoch, perdida_train=loss_sum / len(yt), **score(yv, pred, k))
            rows.append(row)
            print(row, flush=True)
            if wins(row, best):
                torch.save(model.state_dict(), folder / "pesos.pt")
                best = row
            if wins(row, local):
                local, stale = row, 0
            else:
                stale += 1
                if stale >= 3:
                    break
    return rows, best


def tokenized(tok, docs, y):
    items = []
    for i in range(0, len(docs), 256):
        block = tok(docs[i:i + 256], truncation=True, max_length=256)
        for j in range(len(block["input_ids"])):
            items.append({**{k: v[j] for k, v in block.items()}, "labels": int(y[i + j])})
    return items


def predict_hf(torch, model, loader, dev):
    model.eval()
    pred = []
    with torch.inference_mode():
        for b in loader:
            x = {k: v.to(dev) for k, v in b.items() if k != "labels"}
            pred.extend(model(**x).logits.argmax(dim=1).cpu().tolist())
    return np.asarray(pred)


def tuning(base, train, val, yt, yv, classes, folder, args):
    torch, dev = device_for(args.dispositivo)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
    tok = AutoTokenizer.from_pretrained(HF_MODEL, revision=HF_REV)
    collate = DataCollatorWithPadding(tok)
    docs = summaries(base, pd.concat([train.projectID, val.projectID], ignore_index=True))
    dt = tokenized(tok, docs[:len(yt)], yt)
    dv = tokenized(tok, docs[len(yt):], yv)
    val_loader = torch.utils.data.DataLoader(dv, batch_size=args.lote_ft, collate_fn=collate)
    rows, best = [], None
    id2label = dict(enumerate(classes.tolist()))
    for lr in (2e-5, 5e-5):
        seed_all(torch)
        model = AutoModelForSequenceClassification.from_pretrained(
            HF_MODEL, revision=HF_REV, num_labels=len(classes), id2label=id2label,
            label2id={name: i for i, name in id2label.items()}).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        loader = torch.utils.data.DataLoader(dt, batch_size=args.lote_ft, shuffle=True, collate_fn=collate,
                                             generator=torch.Generator().manual_seed(SEED))
        scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
        for epoch in range(1, args.epocas_ft + 1):
            loss_sum = 0.
            model.train()
            for step, b in enumerate(loader, 1):
                b = {k: v.to(dev) for k, v in b.items()}
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev, enabled=(dev == "cuda")):
                    loss = model(**b).loss
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(opt)
                scaler.update()
                loss_sum += loss.item() * len(b["labels"])
                if step % 200 == 0:
                    print(f"lr={lr:g}, época {epoch}, lote {step}/{len(loader)}", flush=True)
            pred = predict_hf(torch, model, val_loader, dev)
            row = dict(lr=lr, epoca=epoch, perdida_train=loss_sum / len(dt), **score(yv, pred, len(classes)))
            rows.append(row)
            print(row, flush=True)
            if wins(row, best):
                model.save_pretrained(folder / "modelo_hf")
                tok.save_pretrained(folder / "modelo_hf")
                best = row
        del model, opt
    return rows, best


def selections(out):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*/seleccion.json"))]


def train_models(base, args):
    t, v = labels(base, "train"), labels(base, "val")
    if set(t.projectID) & set(v.projectID):
        raise ValueError("Hay proyectos compartidos por entrenamiento y validación.")
    enc = LabelEncoder().fit(t.nivel2)
    yt, yv = enc.transform(t.nivel2), enc.transform(v.nivel2)
    out = base / "resultados_4_3"
    out.mkdir(exist_ok=True)
    k = len(enc.classes_)
    majority = int(np.bincount(yt).argmax())
    ref = {"clase": str(enc.classes_[majority]), **score(yv, np.full(len(yv), majority), k)}
    write_json(out / "baseline_validacion.json", ref)
    print(f"Entrenamiento {len(t)}, validación {len(v)}, clases {k}. Baseline: {ref}", flush=True)
    for rep in (["texto"] if args.accion == "finetuning" else args.reps):
        root = out / f"{args.accion}_{rep}"
        root.mkdir(exist_ok=True)
        run = Path(mkdtemp(prefix="ajuste_", dir=root))
        print(f"Ajustando {args.accion} con {rep}", flush=True)
        if args.accion == "finetuning":
            rows, best = tuning(base, t, v, yt, yv, enc.classes_, run, args)
        else:
            lote_matrices = generacion(base, rep)
            xt, xv = matrix(base, rep, "train", len(t)), matrix(base, rep, "val", len(v))
            if xt.shape[1] != xv.shape[1]:
                raise ValueError("Las matrices de entrenamiento y validación tienen dimensiones distintas.")
            if args.accion == "clasico":
                rows, best = classical(xt, yt, xv, yv, k, run)
            else:
                rows, best = neural(xt, yt, xv, yv, k, run, args)
        historial = pd.DataFrame(rows)
        historial.to_csv(run / "curva_validacion.csv", index=False)
        curva(historial, args.accion, run / "curva_validacion.png")
        versions = {}
        for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "transformers"):
            try:
                versions[pkg] = version(pkg)
            except PackageNotFoundError:
                pass
        meta = dict(familia=args.accion, representacion=rep, mejor=best, clases=enc.classes_.tolist(),
                    semilla=SEED, n_train=len(t), n_val=len(v), mayoritaria=majority, ejecucion=run.name,
                    firma_train=digest(t), firma_val=digest(v), opciones={**vars(args), "proyecto": "."}, versiones=versions)
        if args.accion == "finetuning":
            meta.update(modelo_base=HF_MODEL, revision=HF_REV)
        else:
            meta["generacion"] = lote_matrices
            meta["dimension"] = int(xt.shape[1])
        write_json(run / "configuracion.json", meta)
        write_json(root / "seleccion.json", meta)
        summary = [dict(familia=f["familia"], representacion=f["representacion"], **f["mejor"])
                   for f in selections(out)]
        pd.DataFrame(summary).to_csv(out / "comparacion_validacion.csv", index=False)
        print(f"Selección {args.accion}/{rep}: {best}", flush=True)


def final_test(base, args):
    out = base / "resultados_4_3"
    names = [f"{family}_{rep}" for family in ("clasico", "red") for rep in REPS] + ["finetuning_texto"]
    missing = [n for n in names if not (out / n / "seleccion.json").is_file()]
    if missing:
        raise SystemExit("Antes de la comparación final faltan estas selecciones: " + ", ".join(missing))
    configs = {n: json.loads((out / n / "seleccion.json").read_text(encoding="utf-8")) for n in names}
    t, v, test = (labels(base, s) for s in ("train", "val", "test"))
    if set(test.projectID) & (set(t.projectID) | set(v.projectID)):
        raise ValueError("Test comparte ID con otra partición.")
    enc = LabelEncoder().fit(t.nivel2)
    for cfg in configs.values():
        if ((digest(t), digest(v)) != (cfg["firma_train"], cfg["firma_val"])
                or enc.classes_.tolist() != cfg["clases"]):
            raise ValueError("Las configuraciones seleccionadas corresponden a particiones distintas.")
    y = enc.transform(test.nivel2)
    k = len(enc.classes_)
    predictions = test.copy()
    scores, details = [], []

    def record(name, pred):
        predictions[name] = enc.inverse_transform(np.asarray(pred, dtype=int))
        scores.append({"modelo": name, **score(y, pred, k)})
        report = classification_report(y, pred, labels=np.arange(k), output_dict=True, zero_division=0)
        for i, label in enumerate(enc.classes_):
            details.append({"modelo": name, "clase": label, **report[str(i)]})

    record("baseline", np.full(len(y), next(iter(configs.values()))["mayoritaria"]))
    for name, cfg in configs.items():
        folder = out / name / cfg["ejecucion"]
        if cfg["familia"] != "finetuning":
            if cfg.get("generacion") != generacion(base, cfg["representacion"]):
                raise ValueError(f"Vuelve a ajustar {name} con las representaciones actuales.")
            x = matrix(base, cfg["representacion"], "test", len(test))
            if x.shape[1] != cfg["dimension"]:
                raise ValueError(f"{name}: dimensión de test incompatible.")
        if cfg["familia"] == "clasico":
            with threadpool_limits(limits=1):
                pred = joblib.load(folder / "modelo.joblib").predict(x)
        elif cfg["familia"] == "red":
            torch, dev = device_for(args.dispositivo)
            model = mlp(torch, cfg["dimension"], cfg["mejor"]["oculta"], k).to(dev)
            model.load_state_dict(torch.load(folder / "pesos.pt", map_location=dev, weights_only=True))
            pred = predict_mlp(torch, model, x, dev, args.lote_red)
        else:
            torch, dev = device_for(args.dispositivo)
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
            tok = AutoTokenizer.from_pretrained(folder / "modelo_hf")
            model = AutoModelForSequenceClassification.from_pretrained(folder / "modelo_hf").to(dev)
            items = tokenized(tok, summaries(base, test.projectID), y)
            loader = torch.utils.data.DataLoader(items, batch_size=args.lote_ft, collate_fn=DataCollatorWithPadding(tok))
            pred = predict_hf(torch, model, loader, dev)
        record(name, pred)
    summary = pd.DataFrame(scores)
    summary.to_csv(out / "comparacion_test.csv", index=False)
    predictions.to_csv(out / "predicciones_test.csv", index=False)
    pd.DataFrame(details).to_csv(out / "test_por_clase.csv", index=False)
    print(f"Test: {len(test)} proyectos\n", summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accion", choices=["clasico", "red", "finetuning", "evaluar"])
    parser.add_argument("--proyecto", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--representacion", dest="reps", nargs="+", choices=REPS, default=list(REPS))
    parser.add_argument("--dispositivo", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epocas-red", type=int, default=12)
    parser.add_argument("--epocas-ft", type=int, default=3)
    parser.add_argument("--lote-red", type=int, default=128)
    parser.add_argument("--lote-ft", type=int, default=16)
    args = parser.parse_args()
    if min(args.epocas_red, args.epocas_ft, args.lote_red, args.lote_ft) < 1:
        parser.error("Las épocas y tamaños de lote deben ser positivos.")
    base = Path(args.proyecto).expanduser().resolve()
    if args.accion == "evaluar":
        final_test(base, args)
    else:
        train_models(base, args)


if __name__ == "__main__":
    main()
