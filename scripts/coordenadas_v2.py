"""Descarga las coordenadas PUBLICAS de las observaciones iNat de las fotos v2
(manifiesto_v2.csv) para medir el prior geografico (cruce foto + region/altitud,
palanca publicada con +6-7 pt en iNat). Solo datos publicos de observaciones:
lat/lon tal como iNat las expone (especies sensibles vienen oscurecidas y eso
se respeta). Reanudable: salta obs ya descargadas.
"""
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
V2 = RAIZ.parent / "agente-datos" / "imagenes" / "externas_v2"
MANIFIESTO = V2 / "manifiesto_v2.csv"
SALIDA = V2 / "coordenadas_v2.csv"
API = "https://api.inaturalist.org/v1/observations"


def main():
    with open(MANIFIESTO, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    pares = [(r["archivo"], r["clase"], r["obs_id"]) for r in filas]
    obs_ids = sorted({p[2] for p in pares if p[2]})
    coords = {}
    if SALIDA.exists():
        with open(SALIDA, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                coords[str(r["obs_id"])] = (r["lat"], r["lon"])
    hechas = set(coords)
    pendientes = [o for o in obs_ids if o not in hechas]
    print(f"obs unicas: {len(obs_ids)} | pendientes: {len(pendientes)}", flush=True)
    for i in range(0, len(pendientes), 200):
        lote = pendientes[i:i + 200]
        url = f"{API}?id={','.join(lote)}&per_page=200"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "REDABC-agente/2.0 (investigacion)"})
            with urllib.request.urlopen(req, timeout=30) as r:
                for ob in json.load(r).get("results", []):
                    geo = ob.get("geojson") or {}
                    c = geo.get("coordinates")
                    if c:
                        coords[str(ob["id"])] = (round(c[1], 4), round(c[0], 4))
        except Exception as e:
            print(f"lote {i}: {type(e).__name__}", flush=True)
        if (i // 200) % 5 == 0:
            print(f"[{i+len(lote)}/{len(pendientes)}] con coords: {len(coords)}", flush=True)
        time.sleep(0.4)
    with open(SALIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["obs_id", "lat", "lon"])
        for oid, (lat, lon) in sorted(coords.items()):
            w.writerow([oid, lat, lon])
    cubiertas = sum(1 for a, c, o in pares if str(o) in coords)
    print(f"coordenadas_v2.csv: {len(coords)} obs con lat/lon publicas | fotos cubiertas: {cubiertas}/{len(pares)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
