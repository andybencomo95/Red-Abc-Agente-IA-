"""Experimento 2 de fase 2: BioCLIP2 (ViT-L/14, entrenado con 1.17M fotos de
Lepidoptera) CONGELADO + k-NN sobre las 22.125 referencias, medido con los
mismos benchmarks exactos de la ronda 7. No toca produccion.

Requiere el par torch 2.13.0+cpu + torchvision 0.29.2/0.28.0+cpu (parejas
estables; el torch 2.15 previo era una build sin torchvision compatible).
Preprocesado OpenAI CLIP 224 px con PIL.
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import open_clip  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
LOGBASE = RAIZ / "modelos"
MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def preparar(imagen: Image.Image) -> np.ndarray:
    an, al = imagen.size
    escala = 224 / min(an, al)
    imagen = imagen.resize((round(an * escala), round(al * escala)), Image.BICUBIC)
    an, al = imagen.size
    izq, arriba = (an - 224) // 2, (al - 224) // 2
    imagen = imagen.crop((izq, arriba, izq + 224, arriba + 224))
    x = np.asarray(imagen, dtype=np.float32) / 255.0
    return (x - MEDIA) / STD


def archivos_indice():
    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if not carpeta.is_dir():
            continue
        for archivo in sorted(carpeta.iterdir()):
            if archivo.suffix.lower() in (".png", ".jpg", ".jpeg"):
                orden.append(archivo)
    return orden


def embebe_todos(rutas, modelo, lote=16):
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
            salida = modelo.encode_image(px)
        vecs.append(torch.nn.functional.normalize(salida.float(), dim=-1).numpy())
        hechos = min(inicio + lote, len(rutas))
        if (inicio // lote) % 25 == 0:
            ritmo = hechos / (time.time() - t0)
            restante = (len(rutas) - hechos) / max(ritmo, 0.01) / 60
            print(f"  [{hechos}/{len(rutas)}] {ritmo:.2f} img/s | falta ~{restante:.0f} min", flush=True)
    return np.vstack(vecs)


def benchmark(matriz, etiquetas, orden, condicion, nombre):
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
    print(f"  {nombre}: top1={100*a1/n:.1f}% top3={100*a3/n:.1f}% top5={100*a5/n:.1f}%", flush=True)
    return {"consultas": n, "top1": round(100 * a1 / n, 1), "top3": round(100 * a3 / n, 1),
            "top5": round(100 * a5 / n, 1)}


def main():
    torch.set_num_threads(8)
    orden = archivos_indice()
    etiquetas = [a.parent.name.replace("_", " ") for a in orden]
    pngs = defaultdict(int)
    for a, e in zip(orden, etiquetas):
        if a.suffix.lower() == ".png":
            pngs[e] += 1
    print(f"referencias: {len(orden)} | taxones: {len(set(etiquetas))}", flush=True)
    archivo_emb = LOGBASE / "tiles_embeds_bioclip2.npy"
    t0 = time.time()
    if archivo_emb.exists() and len(np.load(archivo_emb, mmap_mode="r")) == len(orden):
        matriz = np.load(archivo_emb)
        print(f"embeds en cache: {archivo_emb.name}", flush=True)
    else:
        print("cargando BioCLIP2 (hf-hub:imageomics/bioclip-2)...", flush=True)
        modelo, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
        modelo.eval()
        matriz = embebe_todos(orden, modelo)
        np.save(archivo_emb, matriz)
        del modelo
        print(f"embeds guardados: {archivo_emb.name} ({time.time()-t0:.0f}s)", flush=True)
    r1 = benchmark(matriz, etiquetas, orden,
                   lambda e, n: n.lower().endswith(".png") and pngs[e] >= 2, "BENCHMARK GUIA (11.376)")
    r2 = benchmark(matriz, etiquetas, orden, lambda e, n: n.lower().startswith("ext2_"), "FOTO DE CAMPO (ext2)")
    texto = ("REFERENCIA r2+indice r7: guia top1=35.5% top3=51.7% | campo top1=40.9% top3=56.1%\n"
             f"BioCLIP2 congelado | guia: top1={r1['top1']}% top3={r1['top3']}% | campo: top1={r2['top1']}% top3={r2['top3']}%\n")
    print(texto, flush=True)
    (LOGBASE / "eval_bioclip2.log").write_text(texto, encoding="utf-8")


if __name__ == "__main__":
    main()
