"""Exporta la torre visual de BioCLIP2 (ViT-L/14) a ONNX para el server.

Contrato identico al pipeline actual: entrada "pixel_values" (1,3,224,224,
normalizacion OpenAI CLIP que vision.py ya aplica), salida "image_embeds"
(768, SIN normalizar — vision.py normaliza despues).
"""
import sys
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
import open_clip  # noqa: E402

DESTINO = RAIZ / "modelos" / "bioclip2.onnx"


def main():
    torch.set_num_threads(8)
    print("cargando BioCLIP2...", flush=True)
    modelo, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    modelo.eval()
    visual = modelo.visual
    dummy = torch.from_numpy(np.random.rand(1, 3, 224, 224).astype(np.float32))
    print("exportando a ONNX (opset 17)...", flush=True)
    torch.onnx.export(
        visual, dummy, str(DESTINO), opset_version=17,
        input_names=["pixel_values"], output_names=["image_embeds"],
        dynamo=False)
    print(f"guardado: {DESTINO} ({DESTINO.stat().st_size//1_000_000} MB)", flush=True)
    # paridad torch vs onnx sobre fotos reales
    import onnxruntime as ort
    from PIL import Image
    MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    sesion = ort.InferenceSession(str(DESTINO), providers=["CPUExecutionProvider"])
    tiles = sorted((RAIZ.parent / "agente-datos" / "imagenes" / "tiles").glob("*/*.png"))[:3]
    for f in tiles:
        with Image.open(f) as im:
            an, al = im.size
            e = 224 / min(an, al)
            im = im.convert("RGB").resize((round(an * e), round(al * e)), Image.BICUBIC)
            an, al = im.size
            x = np.asarray(im.crop(((an - 224) // 2, (al - 224) // 2, (an - 224) // 2 + 224,
                                    (al - 224) // 2 + 224)), dtype=np.float32) / 255.0
        x = ((x - MEDIA) / STD).transpose(2, 0, 1)[None]
        with torch.inference_mode():
            t = visual(torch.from_numpy(x)).numpy()[0]
        o = sesion.run(["image_embeds"], {"pixel_values": x})[0][0]
        cos = float(t @ o / (np.linalg.norm(t) * np.linalg.norm(o)))
        print(f"paridad {f.name}: cos={cos:.6f}", flush=True)
        assert cos > 0.999, "paridad insuficiente"


if __name__ == "__main__":
    main()
