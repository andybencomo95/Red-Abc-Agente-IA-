"""Experimento decisivo de fase 2: embeddings CONGELADOS de modelos fundacionales
(DINOv2-small/base) sobre las 22.125 referencias del indice, medidos con los dos
benchmarks exactos de la ronda 7. No toca produccion: escribe embeddings con
sufijo propio y solo imprime resultados.

Referencias a superar (r2 CLIP + indice ronda 7):
  benchmark fijo 11.376 (guia): top-1 35.5% | top-3 51.7%
  foto de campo 8.961:          top-1 40.9% | top-3 56.1%

Preprocesado DINOv2 estandar: resize borde corto a 256, center crop 224,
normalizacion ImageNet. Embedding = token CLS, L2-normalizado.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

RAIZ = Path(__file__).resolve().parent.parent
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
LOGBASE = RAIZ / "modelos"

IMAGENET_MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preparar(imagen: Image.Image) -> np.ndarray:
    an, al = imagen.size
    escala = 256 / min(an, al)
    imagen = imagen.resize((round(an * escala), round(al * escala)), Image.BICUBIC)
    an, al = imagen.size
    izq, arriba = (an - 224) // 2, (al - 224) // 2
    imagen = imagen.crop((izq, arriba, izq + 224, arriba + 224))
    x = np.asarray(imagen, dtype=np.float32) / 255.0
    return (x - IMAGENET_MEDIA) / IMAGENET_STD


def archivos_indice():
    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if not carpeta.is_dir():
            continue
        for archivo in sorted(carpeta.iterdir()):
            if archivo.suffix.lower() in (".png", ".jpg", ".jpeg"):
                orden.append(archivo)
    return orden


def embebe_todos(rutas, modelo, procesador, lote=32):
    vecs = []
    t0 = time.time()
    for inicio in range(0, len(rutas), lote):
        bloque = []
        for f in rutas[inicio:inicio + lote]:
            try:
                with Image.open(f) as im:
                    bloque.append(preparar(im.convert("RGB")))
            except Exception:
                bloque.append(np.zeros((224, 224, 3), dtype=np.float32))
        px = torch.from_numpy(np.stack(bloque)).permute(0, 3, 1, 2)
        with torch.inference_mode():
            salida = modelo(pixel_values=px).last_hidden_state[:, 0]
        vecs.append(torch.nn.functional.normalize(salida, dim=-1).float().numpy())
        if (inicio // lote) % 50 == 0:
            hechos = inicio + len(bloque)
            print(f"  [{hechos}/{len(rutas)}] {hechos/(time.time()-t0):.1f} img/s", flush=True)
    return np.vstack(vecs)


def benchmark(matriz, etiquetas, orden, condicion, nombre):
    """Consultas definidas por condicion(etiqueta, nombre_archivo); deja fuera la fila misma."""
    consultas = [i for i, a in enumerate(orden) if condicion(etiquetas[i], a.name)]
    if not consultas:
        return None
    Q = matriz[consultas]
    a1 = a3 = a5 = 0
    for inicio in range(0, len(consultas), 512):
        fin = min(inicio + 512, len(consultas))
        sims = Q[inicio:fin] @ matriz.T
        for r, iq in enumerate(range(inicio, fin)):
            sims[r, consultas[iq]] = -1
        top5 = np.argsort(-sims, axis=1)[:, :5]
        for r, iq in enumerate(range(inicio, fin)):
            et = etiquetas[consultas[iq]]
            tops = [etiquetas[j] for j in top5[r]]
            a1 += tops[0] == et
            a3 += et in tops[:3]
            a5 += et in tops
    n = len(consultas)
    r = {"consultas": n, "top1": round(100 * a1 / n, 1), "top3": round(100 * a3 / n, 1),
         "top5": round(100 * a5 / n, 1)}
    print(f"  {nombre}: top1={r['top1']}% top3={r['top3']}% top5={r['top5']}%", flush=True)
    return r


def main():
    torch.set_num_threads(8)
    orden = archivos_indice()
    # etiquetas: derivadas de la carpeta (misma convencion del indice de produccion)
    etiquetas = [a.parent.name.replace("_", " ") for a in orden]
    print(f"referencias: {len(orden)} | taxones: {len(set(etiquetas))}", flush=True)
    pngs = defaultdict(int)
    for e in etiquetas:
        pngs[e] += 0
    # conteo de pngs por clase para el benchmark fijo (>=2 pngs)
    pngs = defaultdict(int)
    for a, e in zip(orden, etiquetas):
        if a.suffix.lower() == ".png":
            pngs[e] += 1
    lineas = []
    for nombre_modelo in (sys.argv[1:] or ["facebook/dinov2-small", "facebook/dinov2-base"]):
        sufijo = nombre_modelo.split("/")[-1].replace("-", "_")
        archivo_emb = LOGBASE / f"tiles_embeds_{sufijo}.npy"
        print(f"=== {nombre_modelo} ===", flush=True)
        t0 = time.time()
        if archivo_emb.exists():
            matriz = np.load(archivo_emb)
            assert len(matriz) == len(orden), "embeds viejos desalineados"
            print(f"  embeds en cache: {archivo_emb.name}", flush=True)
        else:
            proc = AutoImageProcessor.from_pretrained(nombre_modelo)
            modelo = AutoModel.from_pretrained(nombre_modelo)
            modelo.eval()
            matriz = embebe_todos(orden, modelo, proc)
            np.save(archivo_emb, matriz)
            del modelo
            print(f"  embeds guardados: {archivo_emb.name} ({time.time()-t0:.0f}s)", flush=True)
        r1 = benchmark(matriz, etiquetas, orden,
                       lambda e, n: n.lower().endswith(".png") and pngs[e] >= 2, "BENCHMARK GUIA (11.376)")
        r2 = benchmark(matriz, etiquetas, orden, lambda e, n: n.lower().startswith("ext2_"), "FOTO DE CAMPO (ext2)")
        lineas.append(f"{nombre_modelo} | guia: top1={r1['top1']}% top3={r1['top3']}% | campo: top1={r2['top1']}% top3={r2['top3']}%")
    texto = ("REFERENCIA r2+indice r7: guia top1=35.5% top3=51.7% | campo top1=40.9% top3=56.1%\n"
             + "\n".join(lineas) + "\n")
    print(texto, flush=True)
    (LOGBASE / "eval_fundacion.log").write_text(texto, encoding="utf-8")


if __name__ == "__main__":
    main()
