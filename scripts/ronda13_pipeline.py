"""Ronda 13: fusion de iNat de paises vecinos (externas_vecinos) al indice.

Lecciones aplicadas: filtro de autoconsistencia (r7), dedup por sim > 0,9995 contra
las referencias existentes de la clase (iNat/GBIF incluyen imagenes repetidas),
caches mapeados por nombre de archivo (no por posicion), asserts de puntero.
El embedding usa el mismo BioCLIP2 ONNX de produccion (paridad cos=1.000000),
con hilos capados y cache reanudable por ruta.
"""
import csv
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
WEB3 = RAIZ.parent / "agente-datos" / "imagenes" / "externas_vecinos"
MANIFIESTO = WEB3 / "manifiesto_vecinos.csv"
CACHE_V = RAIZ / "modelos" / "tiles_embeds_vecraw.npy"
RUTAS_V = RAIZ / "modelos" / "vec_rutas.json"
FILTRO_CSV = WEB3 / "filtro_vecinos.csv"
PISO = 0.80
MARGEN = 0.15
UMBRAL_DUPO = 0.9995
MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def preparar(imagen):
    """Same preprocessing as agente.vision.preprocesar (CLIP 224 center crop)."""
    imagen = imagen.convert("RGB")
    an, al = imagen.size
    e = 224 / min(an, al)
    imagen = imagen.resize((max(224, round(an * e)), max(224, round(al * e))), Image.BICUBIC)
    an2, al2 = imagen.size
    imagen = imagen.crop(((an2 - 224) // 2, (al2 - 224) // 2,
                          (an2 - 224) // 2 + 224, (al2 - 224) // 2 + 224))
    x = np.asarray(imagen, dtype=np.float32) / 255.0
    return ((x - MEDIA) / STD).transpose(2, 0, 1)


def rutas_vecinos():
    """Manifest-backed routes only: unlisted files cannot enter the index."""
    pares = set()
    with open(MANIFIESTO, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            clase = (r.get("clase") or "").strip()
            archivo = (r.get("archivo") or "").strip()
            assert clase and archivo, "fila de manifiesto incompleta"
            par = (clase, archivo)
            assert par not in pares, f"duplicado en manifiesto: {par}"
            assert (WEB3 / clase / archivo).exists(), f"manifiesto sin archivo: {par}"
            pares.add(par)
    return [f"{clase}/{archivo}" for clase, archivo in sorted(pares)]


def cargar_g3():
    rutas = rutas_vecinos()
    prev = {}
    if CACHE_V.exists() and RUTAS_V.exists():
        viejas = json.loads(RUTAS_V.read_text(encoding="utf-8"))
        Mv = np.load(CACHE_V)
        if len(Mv) == len(viejas):
            # una fila en ceros es una ruta aun no embebida (la cache se escribe
            # completa cada 200): no debe contar como cache valido al reanudar
            prev = {r: Mv[i] for i, r in enumerate(viejas)
                    if np.isfinite(Mv[i]).all() and float(np.linalg.norm(Mv[i])) > 1e-6}
    faltan = [i for i, r in enumerate(rutas) if r not in prev]
    if not faltan:
        M = np.stack([prev[r] for r in rutas]).astype(np.float32)
        return M, rutas
    import onnxruntime as ort
    print(f"embebiendo {len(faltan)}/{len(rutas)} fotos vecinos (cache previo: "
          f"{len(rutas)-len(faltan)})...", flush=True)
    hilos = int(os.environ.get("VEC_THREADS", "3"))
    opciones = ort.SessionOptions()
    opciones.intra_op_num_threads = hilos
    opciones.inter_op_num_threads = 1
    opciones.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    modelo = ort.InferenceSession(str(RAIZ / "modelos" / "bioclip2.onnx"),
                                  sess_options=opciones, providers=["CPUExecutionProvider"])
    dim = modelo.get_outputs()[0].shape[-1]
    if not isinstance(dim, int):
        dim = 768
    M = np.zeros((len(rutas), dim), dtype=np.float32)
    hechos = 0
    for i, r in enumerate(rutas):
        if r in prev:
            M[i] = prev[r]
            continue
    t0 = time.time()
    pendientes = [i for i, r in enumerate(rutas) if r not in prev]
    for n, i in enumerate(pendientes):
        r = rutas[i]
        try:
            with Image.open(WEB3 / r) as im:
                x = preparar(im)[None, ...]
            v = modelo.run(None, {"pixel_values": x})[0][0].astype(np.float32)
            norma = float(np.linalg.norm(v))
            M[i] = v / norma if norma else v
            hechos += 1
        except Exception as e:
            print(f"  fallo {r}: {e}", flush=True)
        if (n + 1) % 200 == 0:
            np.save(CACHE_V, M)
            RUTAS_V.write_text(json.dumps(rutas, ensure_ascii=False), encoding="utf-8")
            ritmo = hechos / max(time.time() - t0, 0.1)
            restante = (len(pendientes) - n - 1) / max(ritmo, 0.01) / 60
            print(f"  [{n+1}/{len(pendientes)}] {ritmo:.2f} img/s | falta ~{restante:.0f} min",
                  flush=True)
    # nunca fusionar rutas sin vector (fallo de imagen o embedding)
    validos = [i for i in range(len(rutas))
               if np.isfinite(M[i]).all() and float(np.linalg.norm(M[i])) > 1e-6]
    if len(validos) != len(rutas):
        fallidos = sorted(set(range(len(rutas))) - set(validos))
        print("excluidos sin vector:", [rutas[i] for i in fallidos], flush=True)
        rutas = [rutas[i] for i in validos]
        M = M[validos]
    assert len(M) == len(rutas), "cache vecinos desalineado"
    np.save(CACHE_V, M)
    RUTAS_V.write_text(json.dumps(rutas, ensure_ascii=False), encoding="utf-8")
    print(f"vecinos embebidos: {len(rutas)} ({hechos} nuevos; {time.time()-t0:.0f}s)", flush=True)
    return M, rutas


def main():
    etiquetas = json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))
    Mb = np.load(RAIZ / "modelos" / "tiles_embeds.npy")
    M3, rutas3 = cargar_g3()
    assert len(M3) == len(rutas3), "cache vecinos desalineado"
    # Orden actual de tiles (debe alinear con tiles_labels.json): identifica filas ext6_
    # ya fusionadas en produccion (v17+) para no compararlas contra si mismas al re-ejecutar.
    orden_tiles = []
    for carpeta in sorted(TILES.iterdir()):
        if carpeta.is_dir():
            for a in sorted(carpeta.iterdir()):
                if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    orden_tiles.append(a)
    assert len(orden_tiles) == len(etiquetas), (len(orden_tiles), len(etiquetas))
    prod_por_archivo = {}
    for j, a in enumerate(orden_tiles):
        if a.name.startswith("ext6_"):
            prod_por_archivo[(a.parent.name.replace("_", " "), a.name)] = j
    por_clase_prod = defaultdict(list)
    for j, e in enumerate(etiquetas):
        por_clase_prod[e].append(j)
    por_carpeta = defaultdict(list)
    for i, r in enumerate(rutas3):
        por_carpeta[r.split("/")[0].replace(" ", "_")].append(i)
    aprobadas = []
    filas_csv = []
    for i, r in enumerate(rutas3):
        clase = r.split("/")[0]
        carpeta = clase.replace(" ", "_")
        cands = [c for c in por_carpeta.get(carpeta, []) if c != i]
        idx_ext6 = prod_por_archivo.get((clase, f"ext6_{Path(r).name}"))
        ya_fusionada = idx_ext6 is not None
        propios = [j for j in por_clase_prod.get(clase, []) if j != idx_ext6]
        sims_nuevos = (M3[cands] @ M3[i]) if cands else np.array([0.0])
        sims_prod = (Mb[propios] @ M3[i]) if propios else np.array([0.0])
        dup = max(float(sims_nuevos.max()) if len(cands) else 0.0,
                  float(sims_prod.max()) if len(propios) else 0.0) > UMBRAL_DUPO
        nuevo_centro = M3[[c for c in por_carpeta.get(carpeta, []) if c != i]]
        if len(nuevo_centro) >= 2:
            centro = nuevo_centro.mean(0)
            norma = np.linalg.norm(centro)
            centro = centro / norma if norma else centro
            sc = float(M3[i] @ centro)
            mediana = float(np.median(nuevo_centro @ centro))
            consistente = sc >= max(mediana - MARGEN, PISO)
        else:
            sc, consistente = -1.0, True
        # una ruta ya fusionada se conserva (no se expulsa del indice en re-ejecuciones)
        decision = ("guardada" if ya_fusionada or not (dup or not consistente)
                    else "descartada")
        filas_csv.append({"clase": clase, "archivo": Path(r).name, "sim": round(sc, 4),
                          "decision": decision})
        if decision == "guardada":
            aprobadas.append(i)
    with open(FILTRO_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clase", "archivo", "sim", "decision"])
        w.writeheader()
        w.writerows(filas_csv)
    print(f"vecinos: {len(aprobadas)} guardadas / {len(rutas3)-len(aprobadas)} descartadas", flush=True)

    # copia solo si no existe ya el mismo archivo (reanudable sin duplicar)
    for i in aprobadas:
        r = rutas3[i]
        clase = r.split("/")[0]
        destino = TILES / clase.replace(" ", "_") / f"ext6_{Path(r).name}"
        destino.parent.mkdir(parents=True, exist_ok=True)
        if not destino.exists():
            shutil.copy2(WEB3 / r, destino)
    print("fusion ext6_ lista", flush=True)

    # reconstruccion canonica: bio secuencial para no-ext; v3/g9/g3 por nombre
    bio = np.load(RAIZ / "modelos" / "tiles_embeds_bioclip2.npy")
    v3 = np.load(RAIZ / "modelos" / "tiles_embeds_v3raw.npy")
    g9 = np.load(RAIZ / "modelos" / "tiles_embeds_gbifraw.npy")
    rutas3h = json.loads((RAIZ / "modelos" / "v3_rutas.json").read_text(encoding="utf-8"))
    pos3 = {(r.split("/")[0], Path(r).name): i for i, r in enumerate(rutas3h)}
    pos4 = {}
    with open(RAIZ.parent / "agente-datos" / "imagenes" / "externas_web" / "manifiesto_web.csv",
              encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["fuente"] == "gbif":
                pos4[(r["clase"].replace(" ", "_"), f"ext4_{r['archivo']}")] = len(pos4)
    # ext5_ viene de la ronda 12 (cache g3); ext6_ de esta ronda (cache vecinos).
    # Sin la rama ext5_ sus 9.446 filas caen al consumo secuencial de bio y lo agotan.
    g3 = np.load(RAIZ / "modelos" / "tiles_embeds_g3raw.npy")
    rutas_g3 = json.loads((RAIZ / "modelos" / "g3_rutas.json").read_text(encoding="utf-8"))
    pos5 = {(r.split("/")[0].replace(" ", "_"), f"ext5_{Path(r).name}"): i
            for i, r in enumerate(rutas_g3)}
    # reconstruccion: todo ext6_ presente en tiles debe tener su ruta en el manifiesto
    # (v17 + nuevas aprobadas); no depender solo de 'aprobadas' en re-ejecuciones.
    pos6 = {}
    for i, r in enumerate(rutas3):
        clase = r.split("/")[0]
        clave = (clase.replace(" ", "_"), f"ext6_{Path(r).name}")
        if (TILES / clave[0] / clave[1]).exists():
            pos6[clave] = i
    # las 9 copias del curador son PNG dentro de class folders: su vector sale de
    # curador_vecs.json, NO del consumo secuencial de bio (si no, desalinean).
    curador = json.loads((RAIZ / "modelos" / "curador_vecs.json").read_text(encoding="utf-8"))

    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if carpeta.is_dir():
            for a in sorted(carpeta.iterdir()):
                if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    orden.append(a)
    vecs, labels, pb = [], [], 0
    for a in orden:
        n = a.name
        clave = (a.parent.name.replace(" ", "_"), n)
        clave_c = n.replace(".png", "")
        if clave_c in curador and not n.startswith("ext"):
            vecs.append(np.array(curador[clave_c], dtype=np.float32))
        elif n.startswith("ext6_"):
            i = pos6.get(clave)
            assert i is not None, f"ext6 sin cache: {a}"
            vecs.append(M3[i])
        elif n.startswith("ext5_"):
            i = pos5.get(clave)
            assert i is not None, f"ext5 sin cache: {a}"
            vecs.append(g3[i])
        elif n.startswith("ext4_"):
            i = pos4.get(clave)
            assert i is not None, f"ext4 sin cache: {a}"
            vecs.append(g9[i])
        elif n.startswith("ext3_"):
            i = pos3.get((a.parent.name.replace(" ", "_"), n.removeprefix("ext3_")))
            assert i is not None, f"ext3 sin cache: {a}"
            vecs.append(v3[i])
        else:
            vecs.append(bio[pb]); pb += 1
        labels.append(a.parent.name.replace("_", " "))
    assert pb == len(bio) - 105, f"bio: {pb} vs {len(bio)-105} (los 105 desconocido finales no se consumen)"
    matriz_nueva = np.vstack(vecs)
    np.save(RAIZ / "modelos" / "tiles_embeds.npy", matriz_nueva)
    (RAIZ / "modelos" / "tiles_labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    print(f"indice ronda 13: {len(labels)} refs / {len(set(labels))} taxones", flush=True)


if __name__ == "__main__":
    main()
