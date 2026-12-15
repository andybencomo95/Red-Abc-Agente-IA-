"""Ronda 9, paso 1: cosecha de fotos de OTRAS fuentes web con licencia clara.

Fuentes: GBIF (ocurrencias de Colombia con imagen, licencia CC/CC0; agrega
museos y portales ciudadanos) y Wikimedia Commons (CC/PD por taxon).
Los foros especializados (BOA) bloquean agresivamente: fuera.
Reanudable: manifiesto por archivo; salta ya descargadas. Sin datos personales:
solo fuente, url, licencia y, para GBIF, id de ocurrencia.
Hasta 6 fotos por clase de GBIF + 2 de Commons. Fotos large (GBIF da el tamaño
que da; Commons se pide a 1024 px).
"""
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
WEB = RAIZ.parent / "agente-datos" / "imagenes" / "externas_web"
MANIFIESTO = WEB / "manifiesto_web.csv"
GBIF = "https://api.gbif.org/v1/occurrence/search"
COMONS = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "REDABC-agente/2.0 (investigacion; contacto local)"}
MAX_GBIF = 6
MAX_COMMON = 2
LIC_OK_RE = re.compile(r"creativecommons\.org/(licenses|publicdomain)/(zero|publicdomain|by|by-sa|by-nc|by-nc-sa)", re.I)
PROHIBIDAS = re.compile(r"nd\b|-nd", re.I)


def lic_ok(lic):
    if not lic:
        return False
    if PROHIBIDAS.search(lic):
        return False
    return bool(LIC_OK_RE.search(lic))


def gbif_ocurrencias(nombre):
    q = urllib.parse.quote(nombre)
    url = f"{GBIF}?scientificName={q}&country=CO&mediaType=StillImage&limit=20"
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


def commons_fotos(nombre):
    q = urllib.parse.quote(nombre + " butterfly")
    url = (f"{COMONS}?action=query&generator=search&gsrsearch={q}&gsrnamespace=6&gsrlimit=10"
           f"&prop=imageinfo&iiprop=url|extmetadata&iiurlwidth=1024&format=json")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25) as r:
            data = json.load(r)
    except Exception:
        return []
    out = []
    for p in (data.get("query", {}).get("pages") or {}).values():
        for ii in p.get("imageinfo", []):
            meta = ii.get("extmetadata", {})
            lic = (meta.get("LicenseShortName", {}) or {}).get("value", "")
            lic_url = (meta.get("LicenseUrl", {}) or {}).get("value", "")
            if ("CC" in lic.upper() or "public domain" in lic.lower()) and not PROHIBIDAS.search(lic):
                out.append({"url": ii.get("thumburl") or ii.get("url"), "lic": lic_url or lic, "id": p.get("title", "")[:60]})
    return out


def descargar(url, destino):
    destino.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r, open(destino, "wb") as f:
            while True:
                b = r.read(65536)
                if not b:
                    break
                f.write(b)
        return destino.stat().st_size > 10_000
    except Exception:
        if destino.exists():
            destino.unlink()
        return False


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    hechas = set()
    if MANIFIESTO.exists():
        with open(MANIFIESTO, encoding="utf-8") as f:
            hechas = {r["archivo"] for r in csv.DictReader(f)}
    etiquetas = sorted(set(json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))))
    print(f"clases: {len(etiquetas)} | ya descargadas: {len(hechas)}", flush=True)
    filas = []
    filas_nuevas = 0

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
        existentes = len(list((WEB / clase).glob("*.jpg"))) if (WEB / clase).exists() else 0
        if existentes >= MAX_GBIF + MAX_COMMON:
            continue
        n = existentes
        for fuente, cand, tope in (("gbif", gbif_ocurrencias(clase), MAX_GBIF),
                                   ("commons", commons_fotos(clase), MAX_COMMON)):
            if n >= tope:
                break
            for c in cand:
                if n >= tope:
                    break
                ext = ".jpg" if ".jpg" in c["url"].lower() or ".jpeg" in c["url"].lower() else ".jpg"
                destino = WEB / clase / f"web_{fuente}_{n+1}{ext}"
                if destino.name in hechas or destino.exists():
                    n += 1
                    continue
                if descargar(c["url"], destino):
                    filas.append({"fuente": fuente, "clase": clase, "archivo": destino.name,
                                  "url": c["url"], "licencia": c["lic"], "fuente_id": str(c["id"])})
                    n += 1
        if (i + 1) % 100 == 0:
            guardar()
            print(f"[{i+1}/{len(etiquetas)}] descargas OK acumuladas: {filas_nuevas} ({time.strftime('%H:%M')})", flush=True)
        time.sleep(0.3)
    guardar()
    total = sum(1 for _ in WEB.rglob("*.jpg"))
    print(f"cosecha web lista: {total} fotos en {len(list(WEB.glob('*')))} carpetas | filas nuevas: {filas_nuevas}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
