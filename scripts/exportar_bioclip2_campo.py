"""Exporta el especialista de campo (checkpoint open_clip) a ONNX para evaluacion.

Entrada pixel_values (1,3,224,224, normalizacion CLIP), salida image_embeds (768,
SIN normalizar — vision.py normaliza despues). Incluye paridad torch-vs-onnx.
"""
import sys
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

DESTINO = RAIZ / "modelos" / "bioclip2_campo.onnx"
CKPT = RAIZ / "modelos" / "bioclip2_campo.pt"


def main():
    import open_clip
    torch.set_num_threads(8)
    print("cargando BioCLIP2 base...", flush=True)
    modelo, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    ck = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    modelo.visual.load_state_dict(ck["visual"])
    modelo.eval()
    print(f"checkpoint epoca {ck['epoca']} test_acc {ck.get('test_acc')}", flush=True)

    class Torre(torch.nn.Module):
        def __init__(self, visual):
            super().__init__()
            self.visual = visual

        def forward(self, pixel_values):
            salida = self.visual(pixel_values)
            if hasattr(salida, "image_embeds"):
                return salida.image_embeds
            if isinstance(salida, tuple):
                return salida[0]
            return salida

    torre = Torre(modelo.visual).eval()
    dummy = torch.from_numpy(np.random.rand(1, 3, 224, 224).astype(np.float32))
    print("exportando ONNX...", flush=True)
    torch.onnx.export(torre, dummy, str(DESTINO), opset_version=17, dynamo=False,
                      input_names=["pixel_values"], output_names=["image_embeds"])
    print(f"guardado {DESTINO.name} ({DESTINO.stat().st_size//1_000_000} MB)", flush=True)

    import onnxruntime as ort
    from PIL import Image
    sesion = ort.InferenceSession(str(DESTINO), providers=["CPUExecutionProvider"])
    MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    fotos = sorted((RAIZ.parent / "agente-datos" / "imagenes" / "tiles").glob("*/ext2_v2_0*.jpg"))[:3]
    for f in fotos:
        with Image.open(f) as im:
            an, al = im.size
            e = 224 / min(an, al)
            im = im.convert("RGB").resize((round(an * e), round(al * e)), Image.BICUBIC)
            an2, al2 = im.size
            x = np.asarray(im.crop(((an2-224)//2, (al2-224)//2, (an2+224)//2+1, (al2-224)//2+1)),
                           dtype=np.float32) / 255.0
        x = ((x - MEDIA) / STD).transpose(2, 0, 1)[None]
        with torch.inference_mode():
            t = torre(torch.from_numpy(x)).numpy()[0]
        o = sesion.run(["image_embeds"], {"pixel_values": x})[0][0]
        cos = float(t @ o / (np.linalg.norm(t) * np.linalg.norm(o)))
        print(f"paridad {f.parent.name}: cos={cos:.6f}", flush=True)
        assert cos > 0.999, "paridad insuficiente"


if __name__ == "__main__":
    main()