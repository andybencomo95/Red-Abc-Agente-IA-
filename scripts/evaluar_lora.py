"""Evalua el especialista LoRA (modelos/lora_campo.pt) contra el backbone
BioCLIP2 CONGELADO en los mismos conjuntos (leave-one-out sobre ext2_/ext3_/ext4_).

Protocolo honesto: el LoRA solo se propone para dominio campo+museo; la guia se
sigue evaluando aparte para detectar dano colateral. Sin ONNX: evaluacion en
torch directo (3 hilos).
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
torch.set_num_threads(3)


def preparar(imagen):
    imagen = imagen.convert("RGB")
    an, al = imagen.size
    e = 224 / min(an, al)
    imagen = imagen.resize((round(an * e), round(al * e)), Image.BICUBIC)
    an2, al2 = imagen.size
    imagen = imagen.crop(((an2 - 224) // 2, (al2 - 224) // 2, (an2 - 224) // 2 + 224, (al2 - 224) // 2 + 224))
    x = np.asarray(imagen, dtype=np.float32) / 255.0
    return (x - MEDIA) / STD


MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
from PIL import Image  # noqa: E402


def construir_lora(modelo_visual, ckpt, rango=16, alfa=32.0, ultimos=6):
    from scripts.entrenar_lora_campo import aplicar_lora, LoRALinear
    n = aplicar_lora(modelo_visual, rango, alfa, ultimos)
    faltan = {k: v for k, v in ckpt["visual"].items()}
    # cargar solo las llaves de adaptadores (A/B)
    estado_lora = {}
    for k, v in ckpt["visual"].items():
        estado_lora[k] = v
    modelo_visual.load_state_dict(estado_lora, strict=False)
    return modelo_visual


def main():
    import open_clip
    import torch.nn.functional as F
    ckpt_path = RAIZ / "modelos" / "lora_campo.pt"
    if not ckpt_path.exists():
        print("no existe lora_campo.pt")
        return
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    print(f"checkpoint: epoca {ck.get('epoca')} | paso {ck.get('paso_global')} | test_acc {ck.get('test_acc')}", flush=True)
    modelo, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    modelo = modelo.float()
    for p in modelo.parameters():
        p.requires_grad_(False)
    construir_lora(modelo.visual, ck)
    modelo.eval()

    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if carpeta.is_dir():
            for a in sorted(carpeta.iterdir()):
                if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    orden.append(a)
    etiquetas = [a.parent.name.replace("_", " ") for a in orden]
    etiquetas_prod = json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))
    assert etiquetas == etiquetas_prod, "desalineo de orden con el indice de produccion"
    Mb = np.load(RAIZ / "modelos" / "tiles_embeds.npy")

    cache = RAIZ / "modelos" / "lora_embeds.npy"
    if cache.exists() and len(np.load(cache, mmap_mode="r")) == len(orden):
        Ml = np.load(cache)
        print("lora embeds desde cache", flush=True)
    else:
        vecs = []
        t0 = time.time()
        with torch.inference_mode():
            for i in range(0, len(orden), 16):
                bloque = []
                for f in orden[i:i + 16]:
                    try:
                        with Image.open(f) as im:
                            bloque.append(preparar(im))
                    except Exception:
                        bloque.append(np.zeros((224, 224, 3), dtype=np.float32))
                px = torch.from_numpy(np.stack(bloque)).permute(0, 3, 1, 2).float()
                v = modelo.encode_image(px)
                vecs.append(F.normalize(v.float(), dim=-1).numpy())
                if (i // 16) % 300 == 0:
                    print(f"  [{i+16}/{len(orden)}] {time.time()-t0:.0f}s", flush=True)
        Ml = np.vstack(vecs)
        np.save(cache, Ml)
    print(f"embeds LoRA listos: {Ml.shape}", flush=True)

    def loo(matriz, nombre, condicion):
        pngs = defaultdict(int)
        for a, e in zip(orden, etiquetas):
            if a.suffix.lower() == ".png":
                pngs[e] += 1
        consultas = [i for i, a in enumerate(orden) if condicion(etiquetas[i], a.name, pngs)]
        a1 = a3 = 0
        for ini in range(0, len(consultas), 512):
            fin = min(ini + 512, len(consultas))
            sims = matriz[consultas[ini:fin]] @ matriz.T
            for r, iq in enumerate(range(ini, fin)):
                sims[r, consultas[iq]] = -1
            top3 = np.argsort(-sims, axis=1)[:, :3]
            for r, iq in enumerate(range(ini, fin)):
                et = etiquetas[consultas[iq]]
                tops = [etiquetas[j] for j in top3[r]]
                a1 += tops[0] == et
                a3 += et in tops[:3]
        n = len(consultas)
        print(f"  {nombre}: top1={100*a1/n:.1f}% top3={100*a3/n:.1f}% ({n})", flush=True)
        return {"top1": round(100 * a1 / n, 1), "top3": round(100 * a3 / n, 1)}

    resumen = {}
    for nombre, matriz in (("congelado", Mb), ("lora", Ml)):
        r = {}
        r["campo"] = loo(matriz, f"{nombre} CAMPO", lambda e, n, p: n.startswith("ext2_"))
        r["ext3"] = loo(matriz, f"{nombre} EXT3", lambda e, n, p: n.startswith("ext3_"))
        r["web"] = loo(matriz, f"{nombre} WEB", lambda e, n, p: n.startswith("ext4_"))
        r["guia"] = loo(matriz, f"{nombre} GUIA", lambda e, n, p: n.endswith(".png") and p[e] >= 2)
        resumen[nombre] = r
    (RAIZ / "modelos" / "eval_lora.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(resumen, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()