"""Evalua el especialista de campo (fine_tuned_campo.onnx) vs BioCLIP2 en su dominio:
leave-one-out sobre ext2_/ext3_/ext4_ (campo + museos) con ambos espacios.
Si el especialista gana con margen, se abre el enrutamiento por dominio (v15).
"""
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
TAM = 224
MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
DESV = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

sesion = ort.InferenceSession(str(RAIZ / "modelos" / "fine_tuned_campo.onnx"),
                              providers=["CPUExecutionProvider"])


def embed_campo(imagen):
    w, h = imagen.size
    e = TAM / min(w, h)
    img = imagen.convert("RGB").resize((max(TAM, round(w * e)), max(TAM, round(h * e))), Image.BICUBIC)
    w2, h2 = img.size
    img = img.crop(((w2 - TAM) // 2, (h2 - TAM) // 2, (w2 + TAM) // 2, (h2 + TAM) // 2))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEDIA) / DESV
    v = sesion.run(None, {"pixel_values": arr.transpose(2, 0, 1)[None]})[0][0]
    return v / np.linalg.norm(v)


def main():
    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if carpeta.is_dir():
            for a in sorted(carpeta.iterdir()):
                if a.suffix.lower() in (".png", ".jpg", ".jpeg") and a.name.startswith(("ext2_", "ext3_", "ext4_")):
                    orden.append(a)
    print(f"fotos de dominio campo/web: {len(orden)}", flush=True)
    cache = RAIZ / "modelos" / "campo_embeds.npy"
    if cache.exists() and len(np.load(cache, mmap_mode="r")) == len(orden):
        Mc = np.load(cache)
        print(f"campo desde cache: {Mc.shape}", flush=True)
    else:
        vecs = []
        t0 = time.time()
        for i, f in enumerate(orden):
            try:
                with Image.open(f) as im:
                    vecs.append(embed_campo(im))
            except Exception:
                vecs.append(np.zeros(512, dtype=np.float32))
            if (i + 1) % 2000 == 0:
                ritmo = (i + 1) / (time.time() - t0)
                print(f"[{i+1}/{len(orden)}] {ritmo:.1f} img/s | falta ~{(len(orden)-i-1)/ritmo/60:.0f} min", flush=True)
        Mc = np.vstack(vecs)
        np.save(cache, Mc)
    etiquetas = [a.parent.name.replace("_", " ") for a in orden]

    Mb = np.load(RAIZ / "modelos" / "tiles_embeds.npy")
    etiquetas_b = json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))
    # full scan en el mismo orden que la reconstruccion de produccion (mismo escaneo)
    full_orden = []
    for carpeta in sorted(TILES.iterdir()):
        if carpeta.is_dir():
            for a in sorted(carpeta.iterdir()):
                if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    full_orden.append(a)
    assert len(full_orden) == len(etiquetas_b), f"full scan {len(full_orden)} vs labels {len(etiquetas_b)}"
    assert [a.parent.name.replace("_", " ") for a in full_orden] == etiquetas_b, "desalineo full scan vs labels"
    pos_bio = {a: i for i, a in enumerate(full_orden)}
    filas_bio = np.array([pos_bio[a] for a in orden])
    Qb = Mb[filas_bio]
    assert len(filas_bio) == len(orden)
    consultas = np.arange(len(orden))

    def evaluar(nombre, matriz, Q, propios):
        # etiquetas_matriz: etiquetas de TODAS las filas de `matriz` (para mapear j -> clase)
        et_matriz = etiquetas_b if matriz.shape[0] == len(etiquetas_b) else etiquetas
        a1 = a3 = 0
        for inicio in range(0, len(orden), 512):
            fin = min(inicio + 512, len(orden))
            qb = Q[inicio:fin] if Q is not None else matriz[inicio:fin]
            sims = qb @ matriz.T
            for r, iq in enumerate(range(inicio, fin)):
                sims[r, propios[iq]] = -1
            top3 = np.argsort(-sims, axis=1)[:, :3]
            for r, iq in enumerate(range(inicio, fin)):
                et = etiquetas[iq]
                tops = [et_matriz[j] for j in top3[r]]
                a1 += tops[0] == et
                a3 += et in tops[:3]
        n = len(orden)
        print(f"  {nombre}: top1={100*a1/n:.1f}% top3={100*a3/n:.1f}% ({n})", flush=True)
        return {"top1": round(100 * a1 / n, 1), "top3": round(100 * a3 / n, 1)}

    print("=== leave-one-out sobre ext2/ext3/ext4 (dominio campo+museo) ===", flush=True)
    r_b = evaluar("bio (produccion)", Mb, Qb, filas_bio)
    r_c = evaluar("campo (fine-tuned)", Mc, None, consultas)
    (RAIZ / "modelos" / "eval_especialista_campo.log").write_text(
        f"consultas: {len(orden)}\nbio: {r_b}\ncampo: {r_c}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
