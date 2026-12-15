"""Ingesta iNat v3: subir la COBERTURA DE REFERENCIAS por clase del indice.

Objetivo (ronda 8): hasta 8 referencias por clase (tiles + ext_ + ext_v2) con
angulos y calidades variadas, para mejorar el k-NN sin reentrenar (leccion de
las rondas 5-6: el indice es la palanca segura, el reentrenamiento con dominio
mixto dana). Reanudable: salta clases ya completas y archivos ya presentes.
Filtro de licencias: solo CC (cc-by, cc-by-nc, cc0, cc-by-sa), nunca ND.
Sin datos personales: solo id de observacion y licencia en el manifiesto.

Robustez (leccion del primer intento, que quedo 4 h pegado): fotos "large"
(1024 px, suficiente para embeddings de 224 px), descarga por bloques con tope
duro de tiempo y tamano, descargas en paralelo por clase, progreso cada 50
clases y contadores de fallos.
"""
import concurrent.futures
import csv
import json
import socket
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
EXTERNAS_V2 = RAIZ.parent / "agente-datos" / "imagenes" / "externas_v3"
MANIFIESTO = EXTERNAS_V2 / "manifiesto_v3.csv"
LICENCIAS_OK = {"cc-by", "cc-by-nc", "cc0", "cc-by-sa"}
OBJETIVO_POR_CLASE = 15          # total de referencias por clase (tiles + ext_)
MAX_NUEVAS_POR_CLASE = 12        # tope de descargas nuevas por clase en esta pasada
API = "https://api.inaturalist.org/v1/observations"
PLAZO_DESCARGA_S = 45           # tope duro por archivo (goteo no debe colgar)
MAX_BYTES = 25_000_000

_stats = {"api_fail": 0, "desc_ok": 0, "desc_fail": 0}


def _descargar(url: str, destino: Path) -> bool:
    inicio = time.time()
    tmp = destino.with_suffix(".part")
    destino.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "REDABC-agente/2.0 (investigacion; contacto local)"})
        with urllib.request.urlopen(req, timeout=15) as r, open(tmp, "wb") as f:
            while True:
                if time.time() - inicio > PLAZO_DESCARGA_S:
                    raise TimeoutError(f"descarga lenta > {PLAZO_DESCARGA_S}s")
                if tmp.stat().st_size > MAX_BYTES:
                    raise ValueError(f"archivo > {MAX_BYTES} bytes")
                bloque = r.read(65536)
                if not bloque:
                    break
                f.write(bloque)
        with Image.open(tmp) as im:
            im.verify()
        tmp.rename(destino)
        return destino.stat().st_size > 10_000
    except Exception:
        if tmp.exists():
            tmp.unlink()
        return False


def observaciones(nombre: str):
    q = urllib.parse.quote(nombre)
    url = (f"{API}?place_id=7196&taxon_name={q}&photos=true&quality_grade=any"
           f"&per_page=10&order_by=votes")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "REDABC-agente/2.0 (investigacion)"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.load(r).get("results", [])
    except Exception:
        _stats["api_fail"] += 1
        return []


def main():
    socket.setdefaulttimeout(20)   # cubre DNS, que urlopen no respeta
    EXTERNAS_V2.mkdir(parents=True, exist_ok=True)
    hechas = set()
    if MANIFIESTO.exists():
        with open(MANIFIESTO, encoding="utf-8") as f:
            hechas = {row["archivo"] for row in csv.DictReader(f)}
    clases = sorted(d for d in TILES.iterdir() if d.is_dir())
    print(f"clases en el indice: {len(clases)}", flush=True)
    filas = []
    pendientes = [c for c in clases
                  if len(list(c.glob("*.png"))) + len(list(c.glob("*.jpg"))) + len(list(c.glob("*.jpeg"))) < OBJETIVO_POR_CLASE]
    print(f"clases por completar: {len(pendientes)}", flush=True)

    def guardar_manifiesto():
        if not filas:
            return
        with open(MANIFIESTO, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["clase", "archivo", "licencia", "obs_id"])
            if f.tell() == 0:
                w.writeheader()
            w.writerows(filas)
        filas.clear()

    for i, carpeta in enumerate(pendientes):
        nombre = carpeta.name.replace("_", " ")
        existentes = len(list(carpeta.glob("*.png"))) + len(list(carpeta.glob("*.jpg"))) + len(list(carpeta.glob("*.jpeg")))
        obs = observaciones(nombre)
        planes = []   # (destino, url, lic, obs_id)
        for ob in obs:
            if len(planes) >= MAX_NUEVAS_POR_CLASE or existentes + len(planes) >= OBJETIVO_POR_CLASE:
                break
            lic = (ob.get("license_code") or "").lower()
            fotos = ob.get("photos") or []
            if lic not in LICENCIAS_OK or not fotos:
                continue
            for ph in fotos:
                if len(planes) >= MAX_NUEVAS_POR_CLASE or existentes + len(planes) >= OBJETIVO_POR_CLASE:
                    break
                url = ph.get("url", "").replace("square.", "large.")
                if not url:
                    continue
                idx = len(planes) + 1
                destino = EXTERNAS_V2 / carpeta.name / f"v3_{idx:02d}.jpg"
                if destino.name in hechas or (destino.exists() and destino.stat().st_size > 10_000):
                    continue
                planes.append((destino, url, lic, ob.get("id")))
        if planes:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                resultados = list(ex.map(lambda p: _descargar(p[1], p[0]), planes))
            for (destino, _u, lic, oid), ok in zip(planes, resultados):
                if ok:
                    _stats["desc_ok"] += 1
                    filas.append({"clase": carpeta.name, "archivo": destino.name,
                                  "licencia": lic, "obs_id": oid})
                else:
                    _stats["desc_fail"] += 1
        if (i + 1) % 50 == 0:
            guardar_manifiesto()
            print(f"[{i+1}/{len(pendientes)}] ok={_stats['desc_ok']} "
                  f"fallas={_stats['desc_fail']} api_fail={_stats['api_fail']} "
                  f"({time.strftime('%H:%M')})", flush=True)
        time.sleep(0.25)
    guardar_manifiesto()
    total = sum(1 for _ in EXTERNAS_V2.rglob("*.jpg"))
    print(f"v2 lista: {total} fotos nuevas en {len(list(EXTERNAS_V2.iterdir()))} carpetas | {_stats}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
