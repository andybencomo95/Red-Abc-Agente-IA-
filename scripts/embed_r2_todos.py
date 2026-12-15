"""Ronda 10, paso 1: embeddings r2 (fine_tuned.onnx) de TODAS las referencias
actuales en orden canonico, para evaluar fusion RRF r2+BioCLIP2.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
SALIDA = RAIZ / "modelos" / "tiles_embeds_r2full.npy"
MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
DESV = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

sesion = ort.InferenceSession(str(RAIZ / "modelos" / "fine_tuned.onnx"), providers=["CPUExecutionProvider"])


def preparar(imagen):
    w, h = imagen.size
    e = 224 / min(w, h)
    img = imagen.convert("RGB").resize((max(224, round(w * e)), max(224, round(h * e))), Image.BICUBIC)
    w2, h2 = img.size
    img = img.crop(((w2 - 224) // 2, (h2 - 224) // 2, (w2 + 224) // 2, (h2 + 224) // 2))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return ((arr - MEDIA) / DESV).transpose(2, 0, 1)[None, ...]


def main():
    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if carpeta.is_dir():
            for a in sorted(carpeta.iterdir()):
                if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    orden.append(a)
    print(f"archivos: {len(orden)}", flush=True)
    vecs = []
    t0 = time.time()
    for i, f in enumerate(orden):
        try:
            with Image.open(f) as im:
                v = sesion.run(None, {"pixel_values": preparar(im)})[0][0]
        except Exception:
            v = np.zeros(512, dtype=np.float32)
        n = np.linalg.norm(v)
        vecs.append(v / n if n else v)
        if (i + 1) % 2000 == 0:
            ritmo = (i + 1) / (time.time() - t0)
            print(f"[{i+1}/{len(orden)}] {ritmo:.1f} img/s | falta ~{(len(orden)-i-1)/ritmo/60:.0f} min", flush=True)
    matriz = np.vstack(vecs).astype(np.float32)
    np.save(SALIDA, matriz)
    # el orden canonico debe coincidir con tiles_labels.json (mismo escaneo)
    etiquetas = json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))
    labels_scan = [a.parent.name.replace("_", " ") for a in orden]
    assert labels_scan == etiquetas, "escaneo desalineado con tiles_labels.json"
    print(f"r2 completo: {matriz.shape} alineado con tiles_labels.json ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
