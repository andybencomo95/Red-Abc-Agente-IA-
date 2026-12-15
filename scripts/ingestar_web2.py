"""Ronda 11: cosecha GBIF MUNDIAL (sin filtro de pais) — especimenes de museos
de todo el mundo + observaciones de otros paises de especies colombianas.
Hasta 8 fotos por clase, cadena de nombres (completo -> binomio), licencias CC
sin ND. Reutiliza descargar() y lic_ok() de ingestar_web.
"""
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingestar_web import descargar, lic_ok, UA  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
WEB2 = RAIZ.parent / "agente-datos" / "imagenes" / "externas_web2"
MANIFIESTO = WEB2 / "manifiesto_web2.csv"
GBIF = "https://api.gbif.org/v1/occurrence/search"
MAX_GBIF = 8


def gbif_mundial(nombre):
    q = urllib.parse.quote(nombre)
    url = f"{GBIF}?scientificName={q}&mediaType=StillImage&limit=25"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25) as r:
            out = []
            for ob in json.load(r).get("results", []):
                for m in ob.get("media") or []:
                    if m.get("type") == "StillImage" and lic_ok(m.get("license")):
                        u = m.get("identifier") or m.get("references") or ""
                        if u:
                            out.append({"url": u, "lic": m.get("license", ""), "id": ob.get("key")})
            return out
    except Exception:
        return []


def main():
    WEB2.mkdir(parents=True, exist_ok=True)
    hechas = set()
    if MANIFIESTO.exists():
        with open(MANIFIESTO, encoding="utf-8") as f:
            hechas = {r["archivo"] for r in csv.DictReader(f)}
    etiquetas = sorted(set(json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))))
    print(f"clases: {len(etiquetas)} | ya descargadas: {len(hechas)}", flush=True)
    filas, filas_nuevas = [], 0

    def guardar():
        nonlocal filas_nuevas
        if not filas:
            return
        with open(MANIFIESTO, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["fuente", "clase", "archivo", "url", "licencia", "fuente_id"])
            if f.tell() == 0:
                w.writeheader()
            w.writerows(filas)
        filas_nuevas += len(filas)
        filas.clear()

    for i, clase in enumerate(etiquetas):
        carpeta_clase = clase.replace(" ", "_")
        existentes = len(list((WEB2 / carpeta_clase).glob("*.jpg"))) if (WEB2 / carpeta_clase).exists() else 0
        if existentes >= MAX_GBIF:
            continue
        n = existentes
        b = " ".join(clase.split()[:2])
        for nombre in (clase, b):
            if n >= MAX_GBIF:
                break
            for c in gbif_mundial(nombre):
                if n >= MAX_GBIF:
                    break
                destino = WEB2 / carpeta_clase / f"w2_{n+1}.jpg"
                if destino.name in hechas or destino.exists():
                    n += 1
                    continue
                if descargar(c["url"], destino):
                    filas.append({"fuente": "gbif-mundial", "clase": clase, "archivo": destino.name,
                                  "url": c["url"], "licencia": c["lic"], "fuente_id": str(c["id"])})
                    n += 1
        if (i + 1) % 100 == 0:
            guardar()
            print(f"[{i+1}/{len(etiquetas)}] descargas OK: {filas_nuevas} ({time.strftime('%H:%M')})", flush=True)
        time.sleep(0.3)
    guardar()
    total = sum(1 for _ in WEB2.rglob("*.jpg"))
    print(f"cosecha mundial lista: {total} fotos en {len(list(WEB2.glob('*')))} carpetas | filas nuevas: {filas_nuevas}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
