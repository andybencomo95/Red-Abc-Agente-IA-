"""Fase B: metricas por nivel taxonomico del SPEC (familia >=95%, genero >=85%).

Mide la ruta por foto en tres niveles sobre:
(a) benchmark guia fijo (11.376 consultas leave-one-out), y
(b) banco de campo real (consultas nunca vistas del JSONL, sin Commons).

Genero/familia de cada clase: canonizacion al checklist (S6) -> columnas del
checklist. La abstencion correcta cuenta como acierto; aqui no hay abstencion
(en el benchmark todas las consultas tienen especie en el indice), pero se
reporta el nivel alcanzado tal como el protocolo lo entrega al usuario.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from agente.nucleo import _nombre_checklist  # noqa: E402

# tabla clase -> (genero, familia) via checklist
familia_de = {}
genero_de = {}
with open(RAIZ.parent / "agente-datos" / "data" / "checklist_2021.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["seccion"] in ("especies", "subespecies"):
            binomio = " ".join(r["taxon_autor_anio"].split()[:2]).lower()
            familia_de[binomio] = r.get("family", "")
            genero_de[binomio] = binomio.split()[0]


def nivel(nombre):
    """(genero, familia) canonizados; None si la clase no mapea al checklist."""
    aceptado = _nombre_checklist(nombre).lower()
    binomio = " ".join(aceptado.split()[:2])
    return genero_de.get(binomio), familia_de.get(binomio)


def evaluar_niveles(matriz, etiquetas, orden, consultas, nombre):
    """top-1 en especie/genero/familia para el conjunto dado."""
    Q = matriz[consultas]
    verd = [nivel(etiquetas[iq]) for iq in consultas]
    a1e = a1g = a1f = 0
    validez_f = validez_g = 0
    for inicio in range(0, len(consultas), 512):
        fin = min(inicio + 512, len(consultas))
        sims = Q[inicio:fin] @ matriz.T
        for r, iq in enumerate(range(inicio, fin)):
            sims[r, consultas[iq]] = -1
        top1 = np.argsort(-sims, axis=1)[:, 0]
        for r, iq in enumerate(range(inicio, fin)):
            ge, fe = verd[inicio + r]
            gp, fp = nivel(etiquetas[top1[r]])
            if fe and fp:
                validez_f += 1
                a1f += fp == fe
            if ge and gp:
                validez_g += 1
                a1g += gp == ge
            a1e += etiquetas[top1[r]] == etiquetas[consultas[iq]]
    n = len(consultas)
    f1 = 100 * a1f / max(1, validez_f)
    g1 = 100 * a1g / max(1, validez_g)
    e1 = 100 * a1e / n
    print(f"{nombre}: familia={f1:.1f}% genero={g1:.1f}% especie={e1:.1f}% "
          f"({n} consultas; familia valida en {validez_f})", flush=True)
    return {"familia": round(f1, 1), "genero": round(g1, 1), "especie": round(e1, 1), "n": n}


def main():
    matriz = np.load(RAIZ / "modelos" / "tiles_embeds.npy")
    etiquetas = json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))
    TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if carpeta.is_dir():
            for a in sorted(carpeta.iterdir()):
                if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    orden.append(a)
    assert len(orden) == len(etiquetas)
    pngs = defaultdict(int)
    for a, e in zip(orden, etiquetas):
        if a.suffix.lower() == ".png":
            pngs[e] += 1
    lineas = []
    r_guia = evaluar_niveles(matriz, etiquetas, orden,
                             [i for i, a in enumerate(orden)
                              if a.name.lower().endswith(".png") and pngs[etiquetas[i]] >= 2],
                             "GUIA FIJA (leave-one-out)")
    lineas.append(f"guia fija: {r_guia}")
    r_campo = evaluar_niveles(matriz, etiquetas, orden,
                              [i for i, a in enumerate(orden) if a.name.lower().startswith("ext2_")],
                              "CAMPO ext2")
    lineas.append(f"campo ext2: {r_campo}")
    # banco real (sin Commons: etiquetas falsas)
    filas = [json.loads(l) for l in (RAIZ / "modelos" / "prueba_campo_resultados.jsonl").read_text(encoding="utf-8").splitlines()]
    banco = [f for f in filas if "ok1" in f and f.get("fuente") != "commons"
             and f.get("top3") and not f.get("fuente", "").startswith("web-c")]
    print(f"banco real: {len(banco)} consultas (sin Commons)", flush=True)
    vf = vg = af = ag = ae = 0
    for f in banco:
        ge, fe = nivel(f["clase"])
        top1 = f.get("top1")
        if not top1:
            continue
        gp, fp = nivel(top1)
        ok_e = any(nivel(c)[0] == ge for c in f["top3"] if nivel(c)[0]) if False else None
        if fe and fp:
            vf += 1; af += fp == fe
        if ge and gp:
            vg += 1; ag += gp == ge
        ae += any((" ".join(_nombre_checklist(c).split()[:2]).lower()
                   == " ".join(_nombre_checklist(f["clase"]).split()[:2]).lower())
                  for c in f["top3"])
    n = len(banco)
    print(f"BANCO REAL: familia={100*af/max(1,vf):.1f}% genero={100*ag/max(1,vg):.1f}% especie_top3={100*ae/n:.1f}% ({n})", flush=True)
    lineas.append(f"banco real: familia={100*af/max(1,vf):.1f}% genero={100*ag/max(1,vg):.1f}% especie_top3={100*ae/n:.1f}% ({n})")
    (RAIZ / "modelos" / "metricas_niveles.log").write_text("\n".join(lineas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
