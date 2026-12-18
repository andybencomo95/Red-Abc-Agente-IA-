"""Ronda 12: fusion de la cosecha GBIF profunda (externas_gbif3) al indice.

Lecciones aplicadas: filtro de autoconsistencia (r7), dedup por sim > 0,9995 contra
las referencias existentes de la clase (GBIF incluye imagenes originadas en iNat),
caches mapeados por nombre de archivo (no por posicion), asserts de puntero.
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
import torch  # noqa: E402
torch.set_num_threads(3)
from PIL import Image  # noqa: E402

TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
WEB3 = RAIZ.parent / "agente-datos" / "imagenes" / "externas_gbif3"
MANIFIESTO = WEB3 / "manifiesto_gbif3.csv"
CACHE_G3 = RAIZ / "modelos" / "tiles_embeds_g3raw.npy"
RUTAS_G3 = RAIZ / "modelos" / "g3_rutas.json"
FILTRO_CSV = WEB3 / "filtro_gbif3.csv"
PISO = 0.80
MARGEN = 0.15
UMBRAL_DUPO = 0.9995
MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def preparar(imagen):
    imagen = imagen.convert("RGB")
    an, al = imagen.size
    e = 224 / min(an, al)
    imagen = imagen.resize((round(an * e), round(al * e)), Image.BICUBIC)
    an2, al2 = imagen.size
    imagen = imagen.crop(((an2 - 224) // 2, (al2 - 224) // 2, (an2 - 224) // 2 + 224, (al2 - 224) // 2 + 224))
    x = np.asarray(imagen, dtype=np.float32) / 255.0
    return (x - MEDIA) / STD


def cargar_g3():
    if CACHE_G3.exists() and RUTAS_G3.exists():
        M = np.load(CACHE_G3)
        rutas = json.loads(RUTAS_G3.read_text(encoding="utf-8"))
        if len(M) == len(rutas):
            return M, rutas
    import open_clip
    import torch.nn.functional as F
    modelo, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    modelo = modelo.float().eval()
    rutas = []
    for clase in sorted(WEB3.iterdir()):
        if clase.is_dir():
            for f in sorted(clase.glob("*.jpg")):
                rutas.append(str(f.relative_to(WEB3)))
    print(f"embebiendo {len(rutas)} fotos gbif3...", flush=True)
    vecs, t0 = [], time.time()
    with torch.inference_mode():
        for i in range(0, len(rutas), 16):
            arr = []
            for r in rutas[i:i + 16]:
                try:
                    with Image.open(WEB3 / r) as im:
                        arr.append(preparar(im))
                except Exception:
                    arr.append(np.zeros((224, 224, 3), dtype=np.float32))
            px = torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).float()
            v = modelo.encode_image(px)
            vecs.append(F.normalize(v.float(), dim=-1).numpy())
            if (i // 16) % 200 == 0:
                print(f"  [{i+16}/{len(rutas)}] {time.time()-t0:.0f}s", flush=True)
    M = np.vstack(vecs)
    np.save(CACHE_G3, M)
    RUTAS_G3.write_text(json.dumps(rutas, ensure_ascii=False), encoding="utf-8")
    return M, rutas


def main():
    etiquetas = json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))
    matriz = np.load(RAIZ / "modelos" / "tiles_embeds.npy")
    M3, rutas3 = cargar_g3()
    por_clase = defaultdict(list)
    for i, e in enumerate(etiquetas):
        por_clase[e].append(i)
    indices_prod = {r: i for i, r in enumerate(rutas3)}

    # filtro + dedup por clase (contra dos matrices: lote nuevo M3 y produccion Mb)
    Mb = np.load(RAIZ / "modelos" / "tiles_embeds.npy")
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
        propios = por_clase_prod.get(clase, [])
        sims_nuevos = (M3[cands] @ M3[i]) if cands else np.array([0.0])
        sims_prod = (Mb[propios] @ M3[i]) if propios else np.array([0.0])
        dup = max(float(sims_nuevos.max()) if len(cands) else 0.0,
                  float(sims_prod.max()) if len(propios) else 0.0) > UMBRAL_DUPO
        nuevo_centro = M3[[c for c in por_carpeta.get(carpeta, []) if c != i]]
        if len(nuevo_centro) >= 2:
            centro = nuevo_centro.mean(0)
            centro /= np.linalg.norm(centro)
            sc = float(M3[i] @ centro)
            mediana = float(np.median(nuevo_centro @ centro))
            consistente = sc >= max(mediana - MARGEN, PISO)
        else:
            sc, consistente = -1.0, True
        decision = "descartada" if (dup or not consistente) else "guardada"
        filas_csv.append({"clase": clase, "archivo": Path(r).name, "sim": round(sc, 4),
                          "decision": decision})
        if decision == "guardada":
            aprobadas.append(i)
    with open(FILTRO_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clase", "archivo", "sim", "decision"])
        w.writeheader()
        w.writerows(filas_csv)
    print(f"gbif3: {len(aprobadas)} guardadas / {len(rutas3)-len(aprobadas)} descartadas", flush=True)

    for i in aprobadas:
        r = rutas3[i]
        clase = r.split("/")[0]
        shutil.copy2(WEB3 / r, TILES / clase.replace(" ", "_") / f"ext5_{Path(r).name}")
    print("fusion ext5_ lista", flush=True)

    # reconstruccion canonica: bio secuencial para no-ext; v3/g9/g3 por nombre
    bio = np.load(RAIZ / "modelos" / "tiles_embeds_bioclip2.npy")
    v3 = np.load(RAIZ / "modelos" / "tiles_embeds_v3raw.npy")
    g9 = np.load(RAIZ / "modelos" / "tiles_embeds_gbifraw.npy")
    rutas3h = json.loads((RAIZ / "modelos" / "v3_rutas.json").read_text(encoding="utf-8"))
    pos3 = {(r.split("/")[0], Path(r).name): i for i, r in enumerate(rutas3h)}
    pos4 = {}
    with open(RAIZ.parent / "agente-datos" / "imagenes" / "externas_web" / "manifiesto_web.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["fuente"] == "gbif":
                pos4[(r["clase"].replace(" ", "_"), f"ext4_{r['archivo']}")] = len(pos4)
    pos5 = {}
    for i in aprobadas:
        r = rutas3[i]
        pos5[(r.split("/")[0].replace(" ", "_"), f"ext5_{Path(r).name}")] = i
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
        elif n.startswith("ext5_"):
            vecs.append(M3[pos5[clave]])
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
    print(f"indice ronda 12: {len(labels)} refs / {len(set(labels))} taxones", flush=True)


if __name__ == "__main__":
    main()