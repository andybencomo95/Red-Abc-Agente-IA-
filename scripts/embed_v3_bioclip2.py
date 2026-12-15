"""Ronda 8, paso 1: embebe TODAS las fotos v3 con BioCLIP2 congelado (pase unico).

Guarda vectores + la lista de rutas relativas para que el filtro y la fusion
del indice reutilicen este cache sin volver a pasar por las imagenes.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
V3 = RAIZ.parent / "agente-datos" / "imagenes" / "externas_v3"
EMB_SALIDA = RAIZ / "modelos" / "tiles_embeds_v3raw.npy"
RUTAS_SALIDA = RAIZ / "modelos" / "v3_rutas.json"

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


def main():
    torch.set_num_threads(8)
    rutas = sorted(p for p in V3.rglob("*.jpg"))
    print(f"fotos v3: {len(rutas)}", flush=True)
    import open_clip
    modelo, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    modelo.eval()
    vecs = []
    t0 = time.time()
    for inicio in range(0, len(rutas), 16):
        bloque = []
        for f in rutas[inicio:inicio + 16]:
            try:
                with Image.open(f) as im:
                    bloque.append(preparar(im.convert("RGB")))
            except Exception:
                bloque.append(np.zeros((224, 224, 3), dtype=np.float32))
        px = torch.from_numpy(np.stack(bloque)).permute(0, 3, 1, 2)
        with torch.inference_mode():
            salida = modelo.encode_image(px)
        vecs.append(torch.nn.functional.normalize(salida.float(), dim=-1).numpy())
        hechos = min(inicio + 16, len(rutas))
        if (inicio // 16) % 100 == 0:
            ritmo = hechos / (time.time() - t0)
            print(f"[{hechos}/{len(rutas)}] {ritmo:.2f} img/s | falta ~{(len(rutas)-hechos)/max(ritmo,0.01)/60:.0f} min", flush=True)
    matriz = np.vstack(vecs)
    np.save(EMB_SALIDA, matriz)
    RUTAS_SALIDA.write_text(json.dumps([str(p.relative_to(V3)) for p in rutas]), encoding="utf-8")
    print(f"cache listo: {EMB_SALIDA.name} {matriz.shape} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
