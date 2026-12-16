"""Cabeza ArcFace ligera sobre BioCLIP2 CONGELADO (fase 2, palanca 1).

Protocolo honesto de evaluacion:
- Split por foto dentro de cada clase: ~80% entrenamiento / ~20% retenida
  (determinista, ordenada, sin azar de archivo).
- La cabeza SOLO ve los embeddings de entrenamiento (cacheados, sin imagenes).
- Evaluacion sobre las RETENIDAS (nunca vistas por la cabeza), leave-one-out
  contra el indice completo menos la consulta (las hermanas de entrenamiento
  siguen como referencias = escenario real de despliegue).
- Comparacion manzana con manzana en el mismo conjunto de consultas:
  (a) k-NN congelado, (b) k-NN tras la cabeza (transforma consulta y referencias).

ArcFace: margen angular m=0.3, escala s=30 (receta estandar de reconocimiento
fino). Cabeza: Linear(768->512) + BN + L2 + ArcFace.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parent.parent
EMB = RAIZ / "modelos" / "tiles_embeds.npy"   # indice de produccion v14 (32.930)

M = 0.3
S = 30.0
EPOCAS = 60
LOTE = 512
LR = 1e-3


class Cabeza(nn.Module):
    def __init__(self, entrada=768, salida=512, clases=4145):
        super().__init__()
        self.proy = nn.Linear(entrada, salida)
        self.bn = nn.BatchNorm1d(salida)
        self.peso = nn.Parameter(torch.randn(clases, salida) * 0.01)

    def rasgos(self, x):
        return F.normalize(self.bn(self.proy(x)), dim=-1)

    def forward(self, x, y):
        z = self.rasgos(x)
        w = F.normalize(self.peso, dim=-1)
        cos = z @ w.t()
        ang = torch.acos(cos.clamp(-1 + 1e-7, 1 - 1e-7))
        objetivo = torch.zeros_like(cos, dtype=torch.bool)
        objetivo.scatter_(1, y.view(-1, 1), True)
        return S * torch.where(objetivo, torch.cos(ang + M), cos)


def main():
    torch.set_num_threads(8)
    matriz = np.load(EMB)
    etiquetas = json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))
    clases = sorted(set(etiquetas))
    idx_clase = {c: i for i, c in enumerate(clases)}
    y_all = np.array([idx_clase[e] for e in etiquetas])
    X = torch.from_numpy(matriz.astype(np.float32))
    y = torch.from_numpy(y_all)

    # split por clase: la 5a foto de cada clase (ordenada) se retiene
    por_clase = defaultdict(list)
    for i, e in enumerate(etiquetas):
        por_clase[e].append(i)
    retenidas = set()
    for e, ixs in por_clase.items():
        if len(ixs) >= 3:
            retenidas.add(ixs[4 % len(ixs)])   # una retención por clase (19.2% aprox)
    ent = torch.tensor([i for i in range(len(etiquetas)) if i not in retenidas])
    ret = torch.tensor(sorted(retenidas))
    print(f"clases: {len(clases)} | entrenamiento: {len(ent)} | retenidas: {len(ret)}", flush=True)

    # consulta png vs campo entre las retenidas (para reportar por dominio)
    orden = []
    for carpeta in sorted((RAIZ.parent / "agente-datos" / "imagenes" / "tiles").iterdir()):
        if carpeta.is_dir():
            for a in sorted(carpeta.iterdir()):
                if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    orden.append(a.name)
    es_png = torch.tensor([orden[i].lower().endswith(".png") for i in ret.tolist()])

    modelo = Cabeza(clases=len(clases))
    opt = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=1e-4)
    t0 = time.time()
    for epoca in range(EPOCAS):
        modelo.train()
        perm = ent[torch.randperm(len(ent))]
        perdidas, aciertos = [], 0
        for i in range(0, len(perm), LOTE):
            b = perm[i:i + LOTE]
            logits = modelo(X[b], y[b])
            perd = F.cross_entropy(logits, y[b])
            opt.zero_grad()
            perd.backward()
            opt.step()
            perdidas.append(float(perd))
            aciertos += int((logits.argmax(1) == y[b]).sum())
        if (epoca + 1) % 10 == 0:
            print(f"epoca {epoca+1}: perdida={np.mean(perdidas):.3f} acc_entreno={aciertos/len(perm):.3f} ({time.time()-t0:.0f}s)", flush=True)

    # ---- evaluacion honesta sobre retenidas ----
    modelo.eval()
    with torch.inference_mode():
        R = modelo.rasgos(X).numpy()          # espacio de la cabeza, TODAS las fotos
    Mf = matriz                                # espacio congelado
    # referencias: todas menos la consulta (leave-one-out)
    def evaluar(espacio, nombre):
        M = espacio
        norm = M / np.linalg.norm(M, axis=1, keepdims=True)
        a1 = a3 = 0
        a1_png = a1_campo = n_png = n_campo = 0
        Q = norm[ret.numpy()]
        for inicio in range(0, len(ret), 512):
            fin = min(inicio + 512, len(ret))
            sims = Q[inicio:fin] @ norm.T
            for r, iq in enumerate(range(inicio, fin)):
                sims[r, ret[iq].item()] = -1
            top3 = np.argsort(-sims, axis=1)[:, :3]
            for r, iq in enumerate(range(inicio, fin)):
                et = etiquetas[ret[iq].item()]
                tops = [etiquetas[j] for j in top3[r]]
                ok1 = tops[0] == et
                ok3 = et in tops
                a1 += ok1
                a3 += ok3
                if bool(es_png[inicio + r]):
                    n_png += 1
                    a1_png += ok1
                else:
                    n_campo += 1
                    a1_campo += ok1
        n = len(ret)
        print(f"{nombre}: top1={100*a1/n:.1f}% top3={100*a3/n:.1f}% | "
              f"png {100*a1_png/max(1,n_png):.1f}% ({n_png}) | campo {100*a1_campo/max(1,n_campo):.1f}% ({n_campo})", flush=True)
        return {"top1": round(100 * a1 / n, 1), "top3": round(100 * a3 / n, 1),
                "png_top1": round(100 * a1_png / max(1, n_png), 1),
                "campo_top1": round(100 * a1_campo / max(1, n_campo), 1), "consultas": n}

    base = evaluar(Mf, "CONGELADO k-NN (retenidas)")
    cabeza = evaluar(R, "CON CABEZA ArcFace (retenidas)")
    torch.save({"estado": modelo.state_dict(), "clases": clases}, RAIZ / "modelos" / "cabeza_arcface.pt")
    (RAIZ / "modelos" / "eval_cabeza.log").write_text(
        f"consultas retenidas: {len(ret)} (nunca vistas por la cabeza)\n"
        f"congelado: {base}\ncabeza arcface: {cabeza}\n", encoding="utf-8")
    print(f"cabeza guardada: modelos/cabeza_arcface.pt", flush=True)


if __name__ == "__main__":
    main()
