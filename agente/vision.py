"""Photo route (S3c): frozen BioCLIP2 (local ONNX) + nearest neighbours over labeled tiles.

Everything runs locally: the BioCLIP2 ViT-L/14 visual tower (Lepidoptera-trained foundation
model, frozen, exported to ONNX) and the labeled references from the 2024 photo guide plus
filtered iNaturalist CC field photos. No network at answer time, no external data (S6): the
candidate names come from our own labeled images, and the model only turns pixels into vectors.
Measured (ronda fase 2, benchmark fijo 11.376 guia / 8.961 campo): BioCLIP2 49.2%/57.9% top-1
vs 35.5%/40.9% del CLIP fine-tuned r2. Las similitudes de BioCLIP2 estan comprimidas (top-1
correcto ~0.95, top-1 fallido ~0.94): el umbral solo filtra basura; la honestidad vive en la
tasa declarada y en ofrecer candidatos, nunca en afirmar especie.
Requires the project venv (.venv, Python 3.12) where onnxruntime is installed.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
MODELO_BIO = BASE / "modelos" / "bioclip2.onnx"     # preferido: BioCLIP2 congelado (dominio Lepidoptera)
MODELO_FINO = BASE / "modelos" / "fine_tuned.onnx"  # respaldo: r2 fine-tuned CLIP
MODELO = BASE / "modelos" / "clip_vision_quant.onnx"  # respaldo: CLIP base cuantizado
EMBEDS = BASE / "modelos" / "tiles_embeds.npy"
ETIQUETAS = BASE / "modelos" / "tiles_labels.json"
TILES = BASE.parent / "agente-datos" / "imagenes" / "tiles"
TAM = 224
MEDIA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
DESV = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
# piso contra entradas sin mariposa; NO es una medida de confianza (sims de BioCLIP2
# comprimidas: correcto ~0.95 vs fallido ~0.94). La honestidad va en la tasa declarada.
UMBRAL = 0.60
PROMPT_EMBEDS = BASE / "modelos" / "prompt_embeds.npy"
PROMPT_NOMBRES = BASE / "modelos" / "prompt_embeds.json"
MARGEN_NO_MARIPOSA = 0.03  # el top de prompts no-mariposa debe superar a "mariposa" por este margen

_prompt_cache = None


def clasificar_organismo(vector):
    """Clasificacion de contenido por prompts de texto precalculados (BioCLIP2 multimodal).

    Devuelve (nombre_prompt_top, brecha_sobre_mariposa). Los prompts se codifican una
    sola vez offline; en runtime el costo es un producto punto, cero latencia extra.
    """
    global _prompt_cache
    if _prompt_cache is None:
        try:
            P = np.load(PROMPT_EMBEDS)
            nombres = json.loads(PROMPT_NOMBRES.read_text(encoding="utf-8"))
            _prompt_cache = (P, nombres)
        except (OSError, ValueError):
            _prompt_cache = (None, None)
    P, nombres = _prompt_cache
    if P is None:
        return "mariposa", 1.0
    sims = P @ vector
    orden = np.argsort(-sims)
    top = int(orden[0])
    i_mari = nombres.index("mariposa") if "mariposa" in nombres else 0
    brecha = float(sims[top] - sims[i_mari]) if top != i_mari else 0.0
    # claridad del nombre: brecha entre el top-1 y el top-2 de prompts (si es chiquita,
    # el llamador debe abstenerse sin nombrar el organismo)
    claridad = float(sims[orden[0]] - sims[orden[1]]) if len(orden) > 1 else 0.0
    return nombres[top], brecha, claridad

_sesion = None


def _sesion_onnx():
    """BioCLIP2 frozen when present (modelos/bioclip2.onnx), else fine-tuned r2, else quantized base."""
    global _sesion
    if _sesion is None:
        ruta = MODELO_BIO if MODELO_BIO.exists() else (MODELO_FINO if MODELO_FINO.exists() else MODELO)
        _sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
    return _sesion


def preprocesar(imagen):
    """CLIP preprocessing: resize shortest edge to 224, center crop, normalize."""
    if not isinstance(imagen, Image.Image):
        imagen = Image.open(imagen)
    w, h = imagen.size
    escala = TAM / min(w, h)
    img = imagen.convert("RGB").resize((max(TAM, round(w * escala)), max(TAM, round(h * escala))),
                                       Image.BICUBIC)
    w2, h2 = img.size
    img = img.crop(((w2 - TAM) // 2, (h2 - TAM) // 2, (w2 + TAM) // 2, (h2 + TAM) // 2))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEDIA) / DESV
    return arr.transpose(2, 0, 1)[None, ...]


def embed(imagen):
    vector = _sesion_onnx().run(None, {"pixel_values": preprocesar(imagen)})[0][0]
    norma = np.linalg.norm(vector)
    return vector / norma if norma else vector


class IndiceFotos:
    def __init__(self):
        if EMBEDS.exists() and ETIQUETAS.exists():
            self.matriz = np.load(EMBEDS)
            self.etiquetas = json.loads(ETIQUETAS.read_text(encoding="utf-8"))
            # si el cache no coincide con el modelo activo (cambio base->fine-tuned), se
            # reconstruye: evita errores de matmul silenciosos
            if MODELO_FINO.exists() and self.matriz.shape[1] != 768:
                self.construir()
        else:
            self.construir()

    def construir(self):
        vectores, etiquetas = [], []
        if TILES.exists():
            for carpeta in sorted(TILES.iterdir()):
                if not carpeta.is_dir():
                    continue
                for archivo in sorted(carpeta.iterdir()):
                    if archivo.suffix.lower() in (".png", ".jpg", ".jpeg"):
                        vectores.append(embed(archivo))
                        etiquetas.append(carpeta.name.replace("_", " "))
        self.matriz = np.vstack(vectores) if vectores else np.zeros((0, 512))
        self.etiquetas = etiquetas
        np.save(EMBEDS, self.matriz)
        ETIQUETAS.write_text(json.dumps(etiquetas, ensure_ascii=False), encoding="utf-8")

    def vecinos(self, vector, k=5):
        if not len(self.etiquetas):
            return []
        sims = self.matriz @ vector
        orden = np.argsort(-sims)[:k]
        return [(self.etiquetas[i], float(sims[i])) for i in orden]


def candidatos_por_foto(imagen, k=5):
    indice = _indice()
    vecinos = indice.vecinos(embed(imagen), k=k)
    if not vecinos or vecinos[0][1] < UMBRAL:
        return None, vecinos
    return vecinos[0], vecinos


_indice_cache = None


def _indice():
    global _indice_cache
    if _indice_cache is None:
        _indice_cache = IndiceFotos()
    return _indice_cache


METRICA = BASE / "modelos" / "metrica.json"


def evaluar(guardar=True):
    indice = _indice()
    aciertos1 = aciertos5 = 0
    sims = []
    for i, etiqueta in enumerate(indice.etiquetas):
        s = indice.matriz @ indice.matriz[i]
        s[i] = -1
        orden = np.argsort(-s)
        if indice.etiquetas[orden[0]] == etiqueta:
            aciertos1 += 1
            sims.append(float(s[orden[0]]))
        if any(indice.etiquetas[j] == etiqueta for j in orden[:5]):
            aciertos5 += 1
    n = len(indice.etiquetas)
    tasa1 = aciertos1 / max(1, n)
    reporte = {
        "tiles": n,
        "taxones": len(set(indice.etiquetas)),
        "top1": f"{aciertos1}/{n} ({round(100 * tasa1, 1)}%)",
        "top5": f"{aciertos5}/{n} ({round(100 * aciertos5 / max(1, n), 1)}%)",
        "similitud_correcta_mediana": round(float(np.median(sims)), 3) if sims else None,
        "tasa_top1": round(tasa1, 3),
        "umbral_actual": UMBRAL,
    }
    if guardar:
        METRICA.write_text(json.dumps(reporte, ensure_ascii=False, indent=1), encoding="utf-8")
    return reporte


def evaluar_despliegue():
    """The deployment number: query each tile against the index WITHOUT that exact tile, but
    WITH its sibling photos of the same species (the real use case: a new photo of a covered
    species). Confirms the leave-one-out numbers are not inflated: sibling tiles do NOT help,
    because within-species similarity (0.946) and between-species (0.941) are indistinguishable
    for a generic CLIP encoder on these butterflies."""
    indice = _indice()
    por_especie = defaultdict(list)
    for i, et in enumerate(indice.etiquetas):
        por_especie[et].append(i)
    a1 = a3 = a5 = total = 0
    for et, ixs in por_especie.items():
        if len(ixs) < 2:
            continue
        for i in ixs:
            mascara = np.ones(len(indice.etiquetas), dtype=bool)
            mascara[i] = False
            matriz = indice.matriz[mascara]
            etiquetas = [indice.etiquetas[k] for k in np.where(mascara)[0]]
            sims_i = matriz @ indice.matriz[i]
            orden = np.argsort(-sims_i)
            total += 1
            top3 = [etiquetas[j] for j in orden[:3]]
            if top3[0] == et:
                a1 += 1
            if et in top3:
                a3 += 1
            if et in [etiquetas[j] for j in orden[:5]]:
                a5 += 1
    return {
        "consultas": total,
        "top1": f"{a1}/{total} ({round(100*a1/max(1,total),1)}%)",
        "top3": f"{a3}/{total} ({round(100*a3/max(1,total),1)}%)",
        "top5": f"{a5}/{total} ({round(100*a5/max(1,total),1)}%)",
        "nota": "escenario real de despliegue: foto nueva de una especie cubierta",
    }


def tasa_declarada():
    """The measured top-1 rate, so the answer never inflates itself."""
    try:
        rep = json.loads(METRICA.read_text(encoding="utf-8"))
        return rep["produccion"]["tasa_declarada"]["tasa_top1"]
    except (OSError, KeyError, json.JSONDecodeError):
        pass
    try:
        return json.loads(METRICA.read_text(encoding="utf-8"))["tasa_top1"]
    except (OSError, KeyError, json.JSONDecodeError):
        return None




def evaluar_frio():
    """Cold-start honesty check: species NOT in the index (all its tiles removed).

    Measures what happens when a user brings a photo of a species the tile index does not cover:
    the agent will propose some other species. We record how similar the wrong top-1 is, because
    a high similarity is exactly what would mislead a user.
    """
    indice = _indice()
    desde = defaultdict(list)
    for i, etiqueta in enumerate(indice.etiquetas):
        desde[etiqueta].append(i)
    falsos_altos = 0
    sims = []
    consultados = 0
    for etiqueta, idxs in sorted(desde.items()):
        if len(idxs) < 3:
            continue
        consultados += 1
        permitidos = set(range(len(indice.etiquetas))) - set(idxs)
        if not permitidos:
            continue
        matriz = indice.matriz[list(permitidos)]
        etiquetas = [indice.etiquetas[i] for i in permitidos]
        for i in idxs[:2]:
            sim = matriz @ indice.matriz[i]
            j = int(np.argmax(sim))
            sims.append(float(sim[j]))
            if sim[j] >= UMBRAL:
                falsos_altos += 1
    return {
        "especies_consultadas": consultados,
        "consultas": len(sims),
        "top1_similitud_mediana": round(float(np.median(sims)), 3) if sims else None,
        "falsos_positivos_confiables": f"{falsos_altos}/{len(sims)}",
        "umbral": UMBRAL,
        "lectura": "un falso positivo confiable significa que el agente propondria una especie "
                   "incorrecta con similitud alta; por eso la respuesta nunca afirma la especie.",
    }


if __name__ == "__main__":
    import sys
    if "--construir" in sys.argv:
        IndiceFotos().construir()
        print("indice construido")
    print(json.dumps(evaluar(), ensure_ascii=False, indent=1))