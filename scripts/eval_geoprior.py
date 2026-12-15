"""Medicion del prior geografico sobre fotos de campo (palanca publicada: +6-7 pt en iNat).

Para cada foto ext2 (con coordenadas publicas): top-10 vecinos del indice r2,
re-rankeo con bonus geografico: la especie candidata gana si tiene >=1 observacion
en manifiesto+coordenadas dentro de R km del punto de la consulta (excluyendo la
propia observacion). Re-ranking no necesita re-embeddear nada: usa el indice de
produccion. Cuadricula lambda x R para elegir configuracion honesta.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from agente.vision import EMBEDS, ETIQUETAS, TILES  # noqa: E402

V2 = RAIZ.parent / "agente-datos" / "imagenes" / "externas_v2"
TIERRA_R = 6371.0


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1)[:, None] * np.cos(p2)[None, :] * np.sin(dl / 2) ** 2
    return 2 * TIERRA_R * np.arcsin(np.sqrt(a))


def main():
    matriz = np.load(EMBEDS)
    etiquetas = json.loads(ETIQUETAS.read_text(encoding="utf-8"))
    # fotos v2 -> obs -> coords
    con_obs = {}
    with open(V2 / "manifiesto_v2.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            con_obs[r["archivo"]] = (r["clase"], r["obs_id"])
    coords = {}
    with open(V2 / "coordenadas_v2.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            coords[r["obs_id"]] = (float(r["lat"]), float(r["lon"]))
    # tabla especie -> puntos (de TODAS las fotos v2 con coords, por clase)
    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if not carpeta.is_dir():
            continue
        for a in sorted(carpeta.iterdir()):
            if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                orden.append(a)
    assert len(orden) == len(etiquetas)
    # consultas: ext2 con coords; excluir de la tabla de puntos SU propia obs
    consultas = []
    for i, a in enumerate(orden):
        if not a.name.startswith("ext2_"):
            continue
        info = con_obs.get(a.name.removeprefix("ext2_"))
        if info and info[1] in coords:
            consultas.append((i, a.name, info[0], info[1]))
    print(f"consultas con coordenadas: {len(consultas)}", flush=True)
    # puntos por especie (lat, lon, obs_id, etiqueta)
    puntos = defaultdict(list)
    for a_nombre, (clase, obs) in con_obs.items():
        if obs in coords:
            lat, lon = coords[obs]
            puntos[clase.replace("_", " ")].append((lat, lon, obs))

    def evaluar(lam, radio_km):
        a1 = a3 = 0
        for i, nombre, clase, obs in consultas:
            et = etiquetas[i]
            lat, lon = coords[obs]
            sims = matriz[i] @ matriz.T
            sims[i] = -1
            top10 = np.argsort(-sims)[:10]
            cands = []
            for j in top10:
                cj = etiquetas[j]
                bon = 0.0
                for plat, plon, pobs in puntos.get(cj, ()):
                    if pobs == obs:
                        continue
                    d = haversine(np.array([lat]), np.array([lon]), np.array([plat]), np.array([plon]))[0][0]
                    if d <= radio_km:
                        bon = 1.0
                        break
                cands.append((float(sims[j]) + lam * bon, cj))
            cands.sort(key=lambda t: -t[0])
            top3 = [c for _s, c in cands[:3]]
            a1 += top3[0] == et
            a3 += et in top3
        n = len(consultas)
        return 100 * a1 / n, 100 * a3 / n

    base1, base3 = evaluar(0.0, 0)
    print(f"SIN geo (re-rank neutro, {len(consultas)} consultas): top1={base1:.1f}% top3={base3:.1f}%", flush=True)
    lineas = [f"base sin geo: top1={base1:.1f}% top3={base3:.1f}% ({len(consultas)} consultas ext2 con coords)"]
    for radio in (25, 50, 100):
        for lam in (0.25, 0.5, 1.0):
            t1, t3 = evaluar(lam, radio)
            linea = f"lambda={lam} R={radio}km: top1={t1:.1f}% top3={t3:.1f}%"
            print(linea, flush=True)
            lineas.append(linea)
    (RAIZ / "modelos" / "eval_geoprior.log").write_text("\n".join(lineas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
