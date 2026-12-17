"""Auditoria de etiquetas del indice con Cleanlab (confident learning).

Senal nueva vs el filtro de autoconsistencia (que detecta FOTO mala):
Cleanlab detecta ETIQUETA sospechosa — casos donde los vecinos dicen otra clase
con mas confianza que la asignada (identificaciones erróneas de iNat/GBIF).

Protocolo: pred_probs fuera de muestra por k-NN leave-one-out (k=15, ponderado),
find_label_issues con confident learning, y salida a CSV de revision SIN tocar
el indice (la decision de retiro se toma tras revisar los casos top).
"""
import csv
import json
import sys
import time
import warnings

warnings.filterwarnings("ignore", message=".*too few examples.*")
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
K = 15
SALIDA = RAIZ / "modelos" / "auditoria_etiquetas.csv"


def main():
    from cleanlab.filter import find_label_issues

    matriz = np.load(RAIZ / "modelos" / "tiles_embeds.npy")
    etiquetas = json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))
    clases = sorted(set(etiquetas))
    idx = {c: i for i, c in enumerate(clases)}
    y = np.array([idx[e] for e in etiquetas])
    C = len(clases)
    N = len(etiquetas)
    print(f"indice: {N} refs / {C} clases", flush=True)

    # pred_probs fuera de muestra: para cada fila, distribucion de clases entre sus
    # K vecinos (excluyendose a si misma), ponderada por similitud
    t0 = time.time()
    pred_probs = np.zeros((N, C), dtype=np.float32)
    for inicio in range(0, N, 512):
        fin = min(inicio + 512, N)
        sims = matriz[inicio:fin] @ matriz.T
        filas = np.arange(fin - inicio)
        sims[filas, np.arange(inicio, fin)] = -1
        top = np.argpartition(-sims, K, axis=1)[:, :K]
        for r, iq in enumerate(range(inicio, fin)):
            vecinos = top[r]
            pesos = np.maximum(sims[r, vecinos], 0) + 1e-6
            clases_v = y[vecinos]
            acum = np.bincount(clases_v, weights=pesos, minlength=C)
            pred_probs[iq] = acum / acum.sum()
        if (inicio // 512) % 20 == 0:
            print(f"[{fin}/{N}] {fin/(time.time()-t0):.0f} filas/s", flush=True)

    # normalizar a distribucion
    pred_probs /= pred_probs.sum(axis=1, keepdims=True)
    print(f"pred_probs listas ({time.time()-t0:.0f}s)", flush=True)

    issues = find_label_issues(labels=y, pred_probs=pred_probs, return_indices_ranked_by="self_confidence", n_jobs=1)
    print(f"issues detectados: {len(issues)} ({100*len(issues)/N:.2f}% del indice)", flush=True)

    # detalle: para cada issue, la clase sugerida por los vecinos
    filas = []
    conteo_clase = defaultdict(int)
    for i in issues:
        sugerida = clases[int(np.argmax(pred_probs[i]))]
        filas.append({"indice": int(i), "clase_actual": etiquetas[i],
                      "sugerida_vecinos": sugerida,
                      "prob_actual": round(float(pred_probs[i][y[i]]), 4),
                      "prob_sugerida": round(float(pred_probs[i][idx[sugerida]]), 4)})
        conteo_clase[etiquetas[i]] += 1
    filas.sort(key=lambda f: f["prob_actual"])
    with open(SALIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["indice", "clase_actual", "sugerida_vecinos",
                                          "prob_actual", "prob_sugerida"])
        w.writeheader()
        w.writerows(filas)
    print(f"guardado {SALIDA.name}", flush=True)
    print("clases con mas issues:", dict(sorted(conteo_clase.items(), key=lambda kv: -kv[1])[:12]), flush=True)


if __name__ == "__main__":
    main()
