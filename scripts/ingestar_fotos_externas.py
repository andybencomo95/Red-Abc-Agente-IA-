#!/usr/bin/env python3
"""Pilot: ingest CC-licensed iNaturalist photos for checklist species with zero tile coverage.

Ronda 4 training data. Species-level binomial labels (underscores), at most 6 photos per
species, ND licenses excluded, manifest with license + observation id (no personal data).
Network-bound and polite: sleeps between calls, retries once, hard runtime cap.
"""
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAIZ = BASE.parent
TILES = RAIZ / "agente-datos" / "imagenes" / "tiles"
SALIDA = RAIZ / "agente-datos" / "imagenes" / "externas"
CHECKLIST = RAIZ / "agente-datos" / "data" / "checklist_2021.csv"
MANIFIESTO = SALIDA / "manifiesto_externas.csv"
UA = {"User-Agent": "agente-mariposas-redabc/1.0 (research; contact via RedABC)"}
MAX_ESPECIES = 10_000  # full run: every uncovered species
MAX_FOTOS = 6
LICENCIAS_OK = {"cc0", "cc-by", "cc-by-nc", "cc-by-sa"}
LIMITE_SEG = 3 * 60 * 60  # hard runtime cap (full run)

t0 = time.time()

def get(url, timeout=20):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()

def get_json(url):
    ultimo_error = None
    for _ in range(2):  # one retry on transient failures
        try:
            return json.loads(get(url))
        except Exception as e:  # noqa: BLE001
            ultimo_error = e
            time.sleep(2)
    raise ultimo_error

def binomio_de(taxon):
    partes = taxon.replace("(", " ").split()
    return f"{partes[0]} {partes[1]}" if len(partes) >= 2 else None

def cubierto(binomio, dirnames, genero_anterior=""):
    """Covered if tiles exist under the current binomial OR the previous-genus one (same epithet)."""
    candidatos = [binomio]
    partes = binomio.split()
    if genero_anterior and len(partes) >= 2:
        candidatos.append(f"{genero_anterior} {partes[1]}")
    return any(
        d == c.replace(" ", "_") or d.startswith(c.replace(" ", "_") + "_")
        for c in candidatos for d in dirnames
    )

def main():
    # 1) species of the checklist without any tile directory (current or previous genus)
    especies = []
    for fila in csv.DictReader(open(CHECKLIST, newline="", encoding="utf-8")):
        if fila["seccion"] != "especies":
            continue
        binomio = binomio_de(fila["taxon_autor_anio"])
        if binomio:
            especies.append((binomio, fila.get("genero_anterior", "")))
    especies = sorted(set(especies))
    dirnames = {d.name for d in TILES.iterdir() if d.is_dir()}
    sin_cobertura = [b for b, ga in especies if not cubierto(b, dirnames, ga)]
    piloto = sin_cobertura[:MAX_ESPECIES]
    print(f"especies checklist {len(especies)} | sin cobertura {len(sin_cobertura)} | piloto {len(piloto)}", flush=True)

    # 2) Colombia place id
    lugares = get_json("https://api.inaturalist.org/v1/places/autocomplete?q=" + urllib.parse.quote("Colombia"))
    place = next((p for p in lugares.get("results", []) if p.get("place_type") in (12, "country") or "Colombia" in p.get("display_name", "")), None) or (lugares.get("results") or [{}])[0]
    place_id = place.get("id")
    print(f"place_id Colombia: {place_id} ({place.get('display_name', '?')})", flush=True)
    time.sleep(1.2)

    SALIDA.mkdir(parents=True, exist_ok=True)
    filas, sin_foto, fallos = [], [], []
    # resumable: keep existing manifest rows, skip species that already have downloaded photos
    if MANIFIESTO.exists():
        filas = list(csv.DictReader(open(MANIFIESTO, newline="", encoding="utf-8")))
        filas = [r for r in filas if (RAIZ / r["ruta_local"]).exists()]
    ya_bajadas = {r["nombre_taxon"] for r in filas}
    for i, binomio in enumerate(piloto, 1):
        if time.time() - t0 > LIMITE_SEG:
            print(f"corte por tiempo en {i}/{len(piloto)}", flush=True)
            break
        if binomio in ya_bajadas:
            continue
        try:
            q = urllib.parse.urlencode({
                "taxon_name": binomio, "place_id": place_id, "quality_grade": "research",
                "photos": "true", "per_page": 50, "order_by": "votes"})
            datos = get_json(f"https://api.inaturalist.org/v1/observations?{q}")
        except Exception as e:  # noqa: BLE001
            fallos.append((binomio, str(e)[:60])); time.sleep(1.2); continue
        bajadas = 0
        carpeta = SALIDA / binomio.replace(" ", "_")
        for obs in datos.get("results", []):
            if bajadas >= MAX_FOTOS:
                break
            for foto in obs.get("photos", []):
                if bajadas >= MAX_FOTOS:
                    break
                lic = (foto.get("license_code") or "").lower()
                if lic not in LICENCIAS_OK:
                    continue
                url = foto.get("url", "")
                for tam in ("large", "original"):
                    if f"/{tam}." in url:
                        break
                url = url.replace("/square.", f"/{tam}.").replace("/thumb.", f"/{tam}.").replace("/medium.", f"/{tam}.").replace("/small.", f"/{tam}.")
                try:
                    carpeta.mkdir(parents=True, exist_ok=True)
                    destino = carpeta / f"{bajadas+1:02d}.jpg"
                    destino.write_bytes(get(url, timeout=30))
                    if destino.stat().st_size < 10_000:  # broken/tiny response
                        destino.unlink(); continue
                    filas.append({
                        "nombre_taxon": binomio, "ruta_local": str(destino.relative_to(RAIZ)),
                        "url_foto": url, "licencia": lic,
                        "id_observacion": obs.get("id", ""), "fuente": "inaturalist"})
                    bajadas += 1
                    time.sleep(0.5)
                except Exception:  # noqa: BLE001
                    continue
        if bajadas == 0:
            sin_foto.append(binomio)
        if i % 10 == 0:
            print(f"  {i}/{len(piloto)} especies | fotos hasta ahora {len(filas)}", flush=True)
        time.sleep(1.2)

    with open(MANIFIESTO, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["nombre_taxon", "ruta_local", "url_foto", "licencia", "id_observacion", "fuente"])
        w.writeheader(); w.writerows(filas)

    lic_cont = Counter(r["licencia"] for r in filas)
    con_foto = len({r["nombre_taxon"] for r in filas})
    print("\n=== RESUMEN PILOTO ===", flush=True)
    print(f"especies intentadas: {min(len(piloto), i if 'i' in dir() else 0)} | con fotos: {con_foto} | fotos: {len(filas)}", flush=True)
    print(f"licencias: {dict(lic_cont)}", flush=True)
    print(f"sin foto ({len(sin_foto)}): {', '.join(sin_foto[:20])}{'...' if len(sin_foto) > 20 else ''}", flush=True)
    if fallos:
        print(f"fallos API ({len(fallos)}): {fallos[:5]}", flush=True)
    # verification: every manifest file exists, no ND licenses
    faltantes = [r["ruta_local"] for r in filas if not (RAIZ / r["ruta_local"]).exists()]
    nd = [r["licencia"] for r in filas if "nd" in r["licencia"]]
    print(f"verificacion: archivos faltantes {len(faltantes)} | licencias ND {len(nd)}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
