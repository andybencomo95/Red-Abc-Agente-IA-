"""Ronda 12: GBIF PROFUNDO — paginar hasta 300 ocurrencias por especie (la ronda 9/11
solo veia las primeras 25). I/O bound: no consume CPU, no congela el PC.
Reanudable: salta obs_id ya descargadas en cualquier manifiesto previo.
"""
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
WEB3 = RAIZ.parent / "agente-datos" / "imagenes" / "externas_gbif3"
MANIFIESTO = WEB3 / "manifiesto_gbif3.csv"
GBIF = "https://api.gbif.org/v1/occurrence/search"
UA = {"User-Agent": "REDABC-agente/2.0 (investigacion; contacto local)"}
POR_PAGINA = 30
MAX_PAGINAS = 10           # 300 ocurrencias por especie
LIC_OK = {"cc-by", "cc-by-nc", "cc0", "cc-by-sa", "cc-by-sa/4.0", "cc-by/4.0",
          "cc-by-nc/4.0", "cc0/1.0", "cc-by-nc-sa/4.0"}


def lic_ok(lic):
    if not lic:
        return False
    l = lic.lower().strip()
    if "nd" in l.split("/") or l.endswith("nd"):
        return False
    return any(l.startswith(p) or l == p for p in LIC_OK) or ("creativecommons" in l and "nd" not in l)


def obs_vistas():
    vistas = set()
    for base in ("externas_web", "externas_web2"):
        p = RAIZ.parent / "agente-datos" / "imagenes" / base / "manifiesto_web.csv"
        p2 = RAIZ.parent / "agente-datos" / "imagenes" / base / "manifiesto_web2.csv"
        for m in (p, p2):
            if m.exists():
                with open(m, encoding="utf-8") as f:
                    vistas |= {r.get("fuente_id") or r.get("obs_id") for r in csv.DictReader(f)}
    return vistas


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
        return destino.stat().st_size > 10_000
    except Exception:
        if destino.exists():
            destino.unlink()
        return False


def ocurrencias(nombre, offset):
    q = urllib.parse.quote(nombre)
    url = f"{GBIF}?scientificName={q}&mediaType=StillImage&limit={POR_PAGINA}&offset={offset}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
            return json.load(r).get("results", [])
    except Exception:
        return []


def main():
    WEB3.mkdir(parents=True, exist_ok=True)
    vistas = obs_vistas()
    etiquetas = sorted(set(json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))))
    print(f"clases: {len(etiquetas)} | obs ya en manifiestos: {len(vistas)}", flush=True)
    filas, nuevas = [], 0
    for i, clase in enumerate(etiquetas):
        existentes = len(list((WEB3 / clase).glob("*.jpg"))) if (WEB3 / clase).exists() else 0
        if existentes >= 6:
            continue
        n = existentes
        for pagina in range(MAX_PAGINAS):
            if n >= 6:
                break
            res = ocurrencias(clase, pagina * POR_PAGINA)
            if not res:
                break
            for ob in res:
                if n >= 6:
                    break
                key = str(ob.get("key"))
                if key in vistas:
                    continue
                for m in ob.get("media") or []:
                    if n >= 6:
                        break
                    if m.get("type") != "StillImage" or not lic_ok(m.get("license") or ""):
                        continue
                    u = m.get("identifier") or m.get("references") or ""
                    if not u:
                        continue
                    destino = WEB3 / clase / f"g3_{n+1}.jpg"
                    if destino.exists():
                        n += 1
                        continue
                    if descargar(u, destino):
                        filas.append({"fuente": "gbif-profundo", "clase": clase,
                                      "archivo": destino.name, "url": u,
                                      "licencia": m.get("license") or "",
                                      "fuente_id": key})
                        n += 1
        if (i + 1) % 200 == 0:
            with open(MANIFIESTO, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["fuente", "clase", "archivo", "url",
                                                  "licencia", "fuente_id"])
                if f.tell() == 0:
                    w.writeheader()
                w.writerows(filas)
                nuevas += len(filas)
                filas.clear()
            print(f"[{i+1}/{len(etiquetas)}] descargas OK: {nuevas} ({time.strftime('%H:%M')})", flush=True)
        time.sleep(0.3)
    with open(MANIFIESTO, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fuente", "clase", "archivo", "url", "licencia", "fuente_id"])
        if f.tell() == 0:
            w.writeheader()
        w.writerows(filas)
    print(f"ronda 12 lista: {sum(1 for _ in WEB3.rglob('*.jpg'))} fotos en {len(list(WEB3.glob('*')))} carpetas", flush=True)


if __name__ == "__main__":
    sys.exit(main())