#!/usr/bin/env python3
"""Export the fine-tuned encoder to ONNX with the same contract as the base one
(pixel_values -> image_embeds), then re-measure the tile index and the deployment metric."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPVisionModel

BASE = Path(__file__).resolve().parents[1]
SALIDA = BASE / "modelos"
TILES = BASE.parent / "agente-datos" / "imagenes" / "tiles"
MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
DESV = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
TAM = 224

def main():
    import os
    PREFIJO = os.environ.get("PREFIJO", "")
    if not (SALIDA / f"fine_tuned_{PREFIJO or 'base'}.pt").exists():
        print(f"no existe modelos/fine_tuned_{PREFIJO or 'base'}.pt; corra primero scripts/entrenar_foto.py")
        return 1
    ck = torch.load(str(SALIDA / f"fine_tuned_{PREFIJO or 'base'}.pt"), map_location="cpu", weights_only=False)
    modelo = CLIPVisionModel.from_pretrained(str(SALIDA / "clip_vision_hf"))
    modelo.load_state_dict(ck["modelo"])
    modelo.eval()

    clase = None
    dummy = torch.zeros(1, 3, TAM, TAM)
    ruta = SALIDA / f"fine_tuned_{PREFIJO or 'base'}.onnx"
    # trazar hasta los embeddings (post_layernorm del CLS): mismas salidas que el base
    class Codificador(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, pixel_values):
            salida = self.m.vision_model(pixel_values=pixel_values) if hasattr(self.m, "vision_model") \
                else self.m(pixel_values=pixel_values)
            oculta = salida.last_hidden_state if hasattr(salida, "last_hidden_state") else salida[0]
            return self.m.post_layernorm(oculta[:, 0, :])
    torch.onnx.export(Codificador(modelo), dummy, str(ruta),
                      input_names=["pixel_values"], output_names=["image_embeds"],
                      opset_version=14, dynamo=False)
    print("exportado", ruta, ruta.stat().st_size // 1024 // 1024, "MB")

    # medir con onnxruntime: indice y evaluacion de despliegue sobre las fotos etiquetadas
    import onnxruntime as ort
    sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])

    def embed(archivo):
        img = Image.open(archivo).convert("RGB")
        w, h = img.size
        e = TAM / min(w, h)
        img = img.resize((max(TAM, round(w*e)), max(TAM, round(h*e))), Image.BICUBIC)
        w2, h2 = img.size
        img = img.crop(((w2-TAM)//2, (h2-TAM)//2, (w2+TAM)//2, (h2+TAM)//2))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - MEDIA) / DESV
        v = sesion.run(None, {"pixel_values": arr.transpose(2, 0, 1)[None]})[0][0]
        return v / np.linalg.norm(v)

    vectores, etiquetas = [], []
    for carpeta in sorted(TILES.iterdir()):
        if not carpeta.is_dir():
            continue
        for archivo in sorted(carpeta.iterdir()):
            if archivo.suffix.lower() in (".png", ".jpg", ".jpeg"):
                vectores.append(embed(archivo))
                etiquetas.append(carpeta.name.replace("_", " "))
    X = np.vstack(vectores)
    por_especie = {}
    for i, et in enumerate(etiquetas):
        por_especie.setdefault(et, []).append(i)
    a1 = a3 = a5 = total = 0
    for et, ixs in por_especie.items():
        if len(ixs) < 2:
            continue
        for i in ixs:
            mascara = np.ones(len(etiquetas), dtype=bool)
            mascara[i] = False
            M = X[mascara]
            labs = [etiquetas[k] for k in np.where(mascara)[0]]
            sims = M @ X[i]
            orden = np.argsort(-sims)
            total += 1
            top3 = [labs[j] for j in orden[:3]]
            if top3[0] == et: a1 += 1
            if et in top3: a3 += 1
            if et in [labs[j] for j in orden[:5]]: a5 += 1
    print(f"FINE-TUNED (despliegue, {total} consultas): top-1 {round(100*a1/total,1)}% | "
          f"top-3 {round(100*a3/total,1)}% | top-5 {round(100*a5/total,1)}%")
    print("BASELINE: top-1 17,8% | top-3 30,6% | top-5 37,4%")
    return 0

if __name__ == "__main__":
    sys.exit(main())