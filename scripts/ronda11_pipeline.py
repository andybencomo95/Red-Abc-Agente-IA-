"""Ronda 11: embebe GBIF (no Commons: etiquetas no verificadas), filtro de
autoconsistencia, fusion ext5_, indice canonico con dedup, benchmarks.

Lecciones aplicadas (ronda 8): escaneo canonico de tiles/ como unica fuente de
verdad, asserts de puntero, dedup por sim > 0.9995 contra no-ext4 de la clase,
benchmarks con el conjunto fijo exacto, Common despachado por etiquetas falsas.
"""
import csv
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
WEB = RAIZ.parent / "agente-datos" / "imagenes" / "externas_web2"
MANIFIESTO = WEB / "manifiesto_web2.csv"
EMBEDS = RAIZ / "modelos" / "tiles_embeds.npy"
ETIQUETAS = RAIZ / "modelos" / "tiles_labels.json"
BIO_CACHE = RAIZ / "modelos" / "tiles_embeds_bioclip2.npy"
V3_CACHE = RAIZ / "modelos" / "tiles_embeds_v3raw.npy"
V3_RUTAS = RAIZ / "modelos" / "v3_rutas.json"
CACHE_GBIF = RAIZ / "modelos" / "tiles_embeds_wwraw.npy"
FILTRO_CSV = WEB / "filtro_web2.csv"
PISO = 0.80
MARGEN = 0.15
UMBRAL_DUPO = 0.9995

MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def gbif_fotos():
    filas = []
    with open(MANIFIESTO, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["fuente"] == "gbif-mundial":
                filas.append(r)
    return [(WEB / r["clase"].replace(" ", "_") / r["archivo"], r["clase"]) for r in filas]


def embeber(rutas, modelo):
    import torch
    from PIL import Image
    vecs = []
    t0 = time.time()
    for inicio in range(0, len(rutas), 16):
        bloque = []
        for f in rutas[inicio:inicio + 16]:
            try:
                with Image.open(f) as im:
                    an, al = im.size
                    e = 224 / min(an, al)
                    im = im.convert("RGB").resize((round(an * e), round(al * e)), Image.BICUBIC)
                    an2, al2 = im.size
                    x = np.asarray(im.crop(((an2 - 224) // 2, (al2 - 224) // 2, (an2 - 224) // 2 + 224,
                                            (al2 - 224) // 2 + 224)), dtype=np.float32) / 255.0
                bloque.append((x - MEDIA) / STD)
            except Exception:
                bloque.append(np.zeros((224, 224, 3), dtype=np.float32))
        px = torch.from_numpy(np.stack(bloque)).permute(0, 3, 1, 2)
        with torch.inference_mode():
            salida = modelo.encode_image(px)
        vecs.append(torch.nn.functional.normalize(salida.float(), dim=-1).numpy())
        if (inicio // 16) % 100 == 0:
            hechos = min(inicio + 16, len(rutas))
            print(f"  [{hechos}/{len(rutas)}] {hechos/(time.time()-t0):.2f} img/s", flush=True)
    return np.vstack(vecs)


def main():
    torch_set = __import__("torch").set_num_threads(8)
    rutas_gbif = gbif_fotos()
    print(f"fotos GBIF mundial a procesar: {len(rutas_gbif)}", flush=True)
    if not CACHE_GBIF.exists():
        import open_clip
        modelo, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
        modelo.eval()
        matriz_g = embeber([r for r, _ in rutas_gbif], modelo)
        np.save(CACHE_GBIF, matriz_g)
        del modelo
        print(f"cache gbif guardado ({matriz_g.shape})", flush=True)
    matriz_g = np.load(CACHE_GBIF)
    assert len(matriz_g) == len(rutas_gbif)

    # filtro autoconsistencia por clase
    por_clase = defaultdict(list)
    for i, (_, clase) in enumerate(rutas_gbif):
        por_clase[clase].append(i)
    ok = []
    filas_csv = []
    for clase, ixs in sorted(por_clase.items()):
        v = matriz_g[ixs]
        if len(ixs) >= 3:
            centro = v.mean(0, keepdims=True)
            centro /= np.linalg.norm(centro)
        else:
            centro = v[:1]
        sims = (v @ centro.T).ravel()
        mediana = float(np.median(sims))
        for ix, s in zip(ixs, sims):
            aprobar = s >= max(mediana - MARGEN, PISO)
            filas_csv.append({"clase": clase, "archivo": rutas_gbif[ix][0].name,
                              "sim_centro": round(float(s), 4), "mediana": round(mediana, 4),
                              "decision": "guardada" if aprobar else "descartada"})
            if aprobar:
                ok.append(ix)
    with open(FILTRO_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clase", "archivo", "sim_centro", "mediana", "decision"])
        w.writeheader()
        w.writerows(filas_csv)
    print(f"filtro gbif: {len(ok)} guardadas / {len(filas_csv)-len(ok)} descartadas", flush=True)

    # fusion ext5_ (el manifiesto web guarda clases con espacios; tiles/ usa guiones bajos)
    for ix in ok:
        ruta, clase = rutas_gbif[ix]
        shutil.copy2(ruta, TILES / clase.replace(" ", "_") / f"ext5_{ruta.name}")
    print("fusion ext5_ lista", flush=True)

    # indice canonico: escaneo unico; viejos (png/ext_/ext2_/ext3_) desde caches secuenciales
    bio = np.load(BIO_CACHE)
    v3 = np.load(V3_CACHE)
    rutas3 = json.loads(V3_RUTAS.read_text(encoding="utf-8"))
    pos3 = {(r.split("/")[0], Path(r).name): i for i, r in enumerate(rutas3)}
    # rama ext4_: referencias GBIF de la ronda 9, cuyo vector vive en su cache propio
    # (g9 = TODAS las filas gbif del manifiesto en orden original; los archivos que el
    # dedup r9 borro simplemente no se buscan)
    g9 = np.load(RAIZ / "modelos" / "tiles_embeds_gbifraw.npy")
    pos4r9 = {}
    with open(RAIZ.parent / "agente-datos" / "imagenes" / "externas_web" / "manifiesto_web.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["fuente"] == "gbif":
                pos4r9[(r["clase"].replace(" ", "_"), f"ext4_{r['archivo']}")] = len(pos4r9)
    # indice para ext4: (carpeta_tiles, "ext5_"+archivo) -> fila del cache gbif
    pos4 = {(clase.replace(" ", "_"), f"ext5_{Path(r).name}"): i
            for i, (r, clase) in enumerate(rutas_gbif)}
    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if carpeta.is_dir():
            for a in sorted(carpeta.iterdir()):
                if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    orden.append(a)
    vecs, labels, es_ext4 = [], [], []
    pb = pv = pw = 0
    for a in orden:
        clase = a.parent.name.replace("_", " ")
        if a.name.startswith("ext5_"):
            i = pos4.get((a.parent.name, a.name))
            assert i is not None, f"ext4 sin cache gbif: {a}"
            vecs.append(matriz_g[i])
            pw += 1
            es_ext4.append(True)
        elif a.name.startswith("ext4_"):
            i = pos4r9.get((a.parent.name, a.name))
            assert i is not None, f"ext4 sin cache r9: {a}"
            vecs.append(g9[i])
            es_ext4.append(False)
        elif a.name.startswith("ext3_"):
            i = pos3.get((a.parent.name, a.name.removeprefix("ext3_")))
            assert i is not None, f"ext3 sin cache v3: {a}"
            vecs.append(v3[i])
            pv += 1
            es_ext4.append(False)
        else:
            vecs.append(bio[pb])
            pb += 1
            es_ext4.append(False)
        labels.append(clase)
    assert pb == len(bio), f"bio cache: {pb} vs {len(bio)}"
    assert pv <= len(v3), f"v3 cache: {pv} vs {len(v3)}"
    assert pw <= len(matriz_g), f"ww cache: {pw} vs {len(matriz_g)}"
    matriz = np.vstack(vecs)
    print(f"matriz canonica: {matriz.shape}", flush=True)

    # dedup ext4 contra no-ext4 de su clase
    por_clase = defaultdict(list)
    for i, c in enumerate(labels):
        por_clase[c].append(i)
    duplicados = set()
    for c, ixs in por_clase.items():
        nuevos = [i for i in ixs if es_ext4[i]]
        viejos = [i for i in ixs if not es_ext4[i]]
        if nuevos and viejos:
            sims = matriz[nuevos] @ matriz[viejos].T
            for k, i in enumerate(nuevos):
                if sims[k].max() > UMBRAL_DUPO:
                    duplicados.add(i)
    for i in duplicados:
        rutas_fila = orden[i]
        if rutas_fila.exists() and rutas_fila.name.startswith("ext5_"):
            rutas_fila.unlink()
    mask = np.ones(len(labels), dtype=bool)
    for i in duplicados:
        mask[i] = False
    print(f"duplicados ext4 eliminados: {len(duplicados)}", flush=True)
    matriz = matriz[mask]
    labels = [l for l, m in zip(labels, mask) if m]
    np.save(EMBEDS, matriz)
    ETIQUETAS.write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    print(f"indice limpio: {len(labels)} refs / {len(set(labels))} taxones", flush=True)

    # rescaneo para benchmarks
    orden2 = []
    for carpeta in sorted(TILES.iterdir()):
        if carpeta.is_dir():
            for a in sorted(carpeta.iterdir()):
                if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    orden2.append(a)
    assert len(orden2) == len(labels), f"desalineo {len(orden2)} vs {len(labels)}"

    def benchmark(condicion, nombre):
        consultas = [i for i, a in enumerate(orden2) if condicion(labels[i], a.name)]
        if not consultas:
            return {"consultas": 0}
        Q = matriz[consultas]
        a1 = a3 = a5 = 0
        for inicio in range(0, len(consultas), 512):
            fin = min(inicio + 512, len(consultas))
            sims = Q[inicio:fin] @ matriz.T
            for r, iq in enumerate(range(inicio, fin)):
                sims[r, consultas[iq]] = -1
            top5 = np.argsort(-sims, axis=1)[:, :5]
            for r, iq in enumerate(range(inicio, fin)):
                et = labels[consultas[iq]]
                tops = [labels[j] for j in top5[r]]
                a1 += tops[0] == et
                a3 += et in tops[:3]
                a5 += et in tops
        n = len(consultas)
        r = {"consultas": n, "top1": round(100 * a1 / n, 1), "top3": round(100 * a3 / n, 1),
             "top5": round(100 * a5 / n, 1)}
        print(f"  {nombre}: {r}", flush=True)
        return r

    pngs = defaultdict(int)
    for a, e in zip(orden2, labels):
        if a.suffix.lower() == ".png":
            pngs[e] += 1
    r1 = benchmark(lambda e, n: n.lower().endswith(".png") and pngs[e] >= 2, "GUIA FIJA")
    r2 = benchmark(lambda e, n: n.lower().startswith("ext2_"), "CAMPO ext2")
    r3 = benchmark(lambda e, n: n.lower().startswith("ext5_"), "WEB ext4")
    n = len(labels)
    a1 = a5 = 0
    t0 = time.time()
    for inicio in range(0, n, 512):
        fin = min(inicio + 512, n)
        s = matriz[inicio:fin] @ matriz.T
        s[np.arange(fin - inicio), np.arange(inicio, fin)] = -1
        top5 = np.argsort(-s, axis=1)[:, :5]
        for r, i in enumerate(range(inicio, fin)):
            tops = [labels[j] for j in top5[r]]
            a1 += tops[0] == labels[i]
            a5 += labels[i] in tops
    print(f"tasa declarada: top1={100*a1/n:.1f}% top5={100*a5/n:.1f}% ({time.time()-t0:.0f}s)", flush=True)
    rep = json.loads((RAIZ / "modelos" / "metrica.json").read_text(encoding="utf-8"))
    rep.update({"tiles": n, "taxones": len(set(labels)),
                "top1": f"{a1}/{n} ({round(100*a1/n,1)}%)", "top5": f"{a5}/{n} ({round(100*a5/n,1)}%)",
                "tasa_top1": round(a1 / n, 3),
                "benchmark_fijo_r11": r1, "campo_r11": r2, "web_r11": r3})
    (RAIZ / "modelos" / "metrica.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    lineas = [f"RONDA 9 (BioCLIP2 + gbif ext4): indice {n} refs / {len(set(labels))} taxones",
              f"guia fija: {r1}", f"campo ext2: {r2}", f"web ext4: {r3}",
              f"tasa declarada: {100*a1/n:.1f}%"]
    (RAIZ / "modelos" / "eval_ronda11.log").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print("\n".join(lineas), flush=True)


if __name__ == "__main__":
    main()
