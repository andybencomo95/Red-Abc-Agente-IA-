"""Ronda 13: iNat de paises VECINOS (fotos de campo en rango natural).

Las especies colombianas ocurren en Peru, Ecuador, Brasil, Panama, Venezuela y Costa
Rica: fotos de campo de la MISMA especie, dominio donde el indice es mas debil
(campo 57% vs museo 74%). Excluye obs ya descargadas en cualquier manifiesto previo.
Reanudable; solo licencias CC sin ND.
"""
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
VEC = RAIZ.parent / "agente-datos" / "imagenes" / "externas_vecinos"
MANIFIESTO = VEC / "manifiesto_vecinos.csv"
API = "https://api.inaturalist.org/v1/observations"
UA = {"User-Agent": "REDABC-agente/2.0 (investigacion; contacto local)"}
LIC_OK = {"cc-by", "cc-by-nc", "cc0", "cc-by-sa"}
PAISES = {"Peru": 7513, "Ecuador": 7512, "Brasil": 6878,
          "Panama": 7003, "Venezuela": 1303, "CostaRica": 6924}
OBJETIVO_POR_CLASE = 6


def obs_vistas():
    vistas = set()
    for m in ("externas_v2/manifiesto_v2.csv", "externas_v3/manifiesto_v3.csv",
              "externas_web/manifiesto_web.csv", "externas_web2/manifiesto_web2.csv",
              "externas_gbif3/manifiesto_gbif3.csv", "consultas"):
        p = RAIZ.parent / "agente-datos" / "imagenes" / m
        if p.name == "consultas":
            for jpg in p.rglob("*.jpg"):
                vistas.add(jpg.name.split("_", 1)[1].split(".")[0])
            continue
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    vistas.add(r.get("fuente_id") or r.get("obs_id") or r.get("obs"))
    return vistas


def consultar(clase, pid):
    q = urllib.parse.quote(clase)
    url = f"{API}?place_id={pid}&taxon_name={q}&photos=true&per_page=20&order_by=votes"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25) as r:
            return json.load(r).get("results", [])
    except Exception:
        return []


def descargar(url, destino):
    destino.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r, \
                open(destino, "wb") as f:
            while True:
                b = r.read(65536)
                if not b:
                    break
                f.write(b)
        if destino.stat().st_size > 10_000:
            return True
        destino.unlink()
        return False
    except Exception:
        if destino.exists():
            destino.unlink()
        return False


def main():
    VEC.mkdir(parents=True, exist_ok=True)
    vistas = obs_vistas()
    etiquetas = sorted(set(json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))))
    print(f"clases: {len(etiquetas)} | obs ya vistas: {len(vistas)}", flush=True)
    filas, nuevas = [], 0
    for i, clase in enumerate(etiquetas):
        existentes = len([p for p in (VEC / clase).glob("*.jpg")
                          if p.stat().st_size > 10_000]) if (VEC / clase).exists() else 0
        if existentes >= OBJETIVO_POR_CLASE:
            continue
        n = existentes
        for nombre, pid in PAISES.items():
            if n >= OBJETIVO_POR_CLASE:
                break
            for ob in consultar(clase, pid):
                if n >= OBJETIVO_POR_CLASE:
                    break
                oid = str(ob.get("id"))
                if oid in vistas:
                    continue
                lic = (ob.get("license_code") or "").lower()
                fotos = ob.get("photos") or []
                if lic not in LIC_OK or not fotos:
                    continue
                for ph in fotos:
                    if n >= OBJETIVO_POR_CLASE:
                        break
                    url = ph.get("url", "").replace("square.", "large.")
                    destino = VEC / clase / f"v_{n+1}.jpg"
                    if destino.exists():
                        if destino.stat().st_size > 10_000:
                            n += 1
                            continue
                        destino.unlink()
                    if descargar(url, destino):
                        filas.append({"fuente": f"inat-{nombre}", "clase": clase,
                                      "archivo": destino.name, "url": url,
                                      "licencia": lic, "obs_id": oid})
                        n += 1
        if (i + 1) % 200 == 0:
            with open(MANIFIESTO, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["fuente", "clase", "archivo", "url",
                                                  "licencia", "obs_id"])
                if f.tell() == 0:
                    w.writeheader()
                w.writerows(filas)
                nuevas += len(filas)
                filas.clear()
            print(f"[{i+1}/{len(etiquetas)}] descargas OK: {nuevas} ({time.strftime('%H:%M')})", flush=True)
        time.sleep(0.25)
    with open(MANIFIESTO, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fuente", "clase", "archivo", "url", "licencia", "obs_id"])
        if f.tell() == 0:
            w.writeheader()
        w.writerows(filas)
    total = sum(1 for _ in VEC.rglob("*.jpg"))
    print(f"ronda 13 lista: {total} fotos en {len(list(VEC.glob('*')))} carpetas", flush=True)


if __name__ == "__main__":
    sys.exit(main())