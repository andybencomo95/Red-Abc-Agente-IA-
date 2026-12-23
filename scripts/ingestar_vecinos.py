"""Ronda 14: iNat de paises VECINOS (fotos de campo en rango natural).

Las especies colombianas ocurren en Peru, Ecuador, Brasil, Panama, Venezuela y Costa
Rica: fotos de campo de la MISMA especie, dominio donde el indice es mas debil.
Excluye obs ya descargadas en cualquier manifiesto previo. Reanudable; solo licencias
CC sin ND.

Ronda 14: consulta por binomio canonico del checklist (los trinomios de la guia no los
resuelve iNat y devolvian 0), distingue errores de API de 'sin datos' (ErrorAPI con
reintentos/backoff y throttle por request) y evita duplicar la misma obs entre clases.
"""
import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
VEC = RAIZ.parent / "agente-datos" / "imagenes" / "externas_vecinos"
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
MANIFIESTO = VEC / "manifiesto_vecinos.csv"
API = "https://api.inaturalist.org/v1/observations"
UA = {"User-Agent": "REDABC-agente/2.0 (investigacion; contacto local)"}
LIC_OK = {"cc-by", "cc-by-nc", "cc0", "cc-by-sa"}
PAISES = {"Peru": 7513, "Ecuador": 7512, "Brasil": 6878,
          "Panama": 7003, "Venezuela": 1303, "CostaRica": 6924}
OBJETIVO_POR_CLASE = 6
PAUSA_API = 0.7          # segundos entre requests (limite iNat ~100/min)
INTENTOS_API = 4
MAX_ERRORES_API = 3      # solicitudes fallidas consecutivas antes de abortar
CAMPOS_MANIFIESTO = ["fuente", "clase", "archivo", "url", "licencia", "obs_id"]


class ErrorAPI(RuntimeError):
    """Fallo persistente de la API: no equivale a 'sin datos'."""


def nombre_busqueda(clase):
    """Binomio de especie del checklist para consultar iNat.

    iNat no reconoce muchos trinomios/subespecies de la guia (devuelve 0 resultados);
    el binomio canonico recupera observaciones de la misma especie.
    """
    from agente.nucleo import _nombre_checklist
    return " ".join(_nombre_checklist(clase).split()[:2])


def clases_guia_pobres(etiquetas, total_refs, png_counts, umbral=5):
    """Etiquetas con >=2 pngs de guia (elegibles en benchmark guia) y <= umbral refs."""
    return [e for e in etiquetas
            if png_counts.get(e, 0) >= 2 and total_refs.get(e, 0) <= umbral]


def clases_lista(lineas):
    """Lista explicita de especies (una por linea): limpia, deduplica y preserva orden."""
    salida = []
    for linea in lineas:
        nombre = " ".join(str(linea or "").split())
        if nombre and nombre not in salida:
            salida.append(nombre)
    return salida


def contar_pngs_guia():
    png = Counter()
    for carpeta in sorted(TILES.iterdir()):
        if carpeta.is_dir():
            label = carpeta.name.replace("_", " ")
            for a in carpeta.iterdir():
                if a.suffix.lower() == ".png":
                    png[label] += 1
    return png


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


def consultar(clase, pid, pausa=PAUSA_API, intentos=INTENTOS_API):
    """Consulta iNat para una clase en un pais.

    Devuelve la lista de resultados ([] = sin datos). Lanza ErrorAPI si todos los
    intentos fallan; reintenta 429/5xx/timeouts con backoff y throttle por request.
    """
    q = urllib.parse.quote(clase)
    url = (f"{API}?place_id={pid}&taxon_name={q}&photos=true&per_page=20"
           f"&order_by=votes")
    ultimo = None
    for intento in range(intentos):
        time.sleep(pausa)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                        timeout=25) as r:
                return json.load(r).get("results", [])
        except urllib.error.HTTPError as exc:
            ultimo = exc
            if exc.code not in (429, 500, 502, 503, 504):
                raise ErrorAPI(f"HTTP {exc.code} en {clase} ({pid})") from exc
            if intento + 1 < intentos:
                retry_after = (exc.headers or {}).get("Retry-After")
                espera = 2.0 * (2 ** intento)
                if retry_after:
                    try:
                        espera = max(espera, float(retry_after))
                    except ValueError:
                        pass
                time.sleep(min(120.0, espera))
        except Exception as exc:  # timeout, DNS, JSON invalido
            ultimo = exc
            if intento + 1 < intentos:
                time.sleep(min(120.0, 2.0 * (2 ** intento)))
    raise ErrorAPI(f"sin respuesta tras {intentos} intentos en {clase} ({pid}): "
                   f"{ultimo}") from ultimo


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


def escribir_manifiesto(filas):
    if not filas:
        return 0
    with open(MANIFIESTO, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_MANIFIESTO)
        if f.tell() == 0:
            w.writeheader()
        w.writerows(filas)
    return len(filas)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ronda 14: ingest iNat de paises vecinos")
    parser.add_argument("--prioridad", choices=("todas", "guia-pobres"), default="todas",
                        help="guia-pobres: solo etiquetas con >=2 pngs de guia y <= umbral refs")
    parser.add_argument("--lista", type=str, default="",
                        help="archivo con una especie (binomio) por linea: prioriza esas clases")
    parser.add_argument("--umbral-refs", type=int, default=5)
    parser.add_argument("--max-clases", type=int, default=0,
                        help="limita el lote a las primeras N clases objetivo (0 = todas)")
    parser.add_argument("--pausa", type=float, default=PAUSA_API,
                        help="segundos de espera entre requests a la API")
    args = parser.parse_args(argv)

    VEC.mkdir(parents=True, exist_ok=True)
    vistas = obs_vistas()
    etiquetas = sorted(set(json.loads((RAIZ / "modelos" / "tiles_labels.json")
                                      .read_text(encoding="utf-8"))))
    if args.prioridad == "guia-pobres":
        total_refs = Counter(json.loads((RAIZ / "modelos" / "tiles_labels.json")
                                        .read_text(encoding="utf-8")))
        png_counts = contar_pngs_guia()
        etiquetas = clases_guia_pobres(etiquetas, total_refs, png_counts,
                                       args.umbral_refs)
        print(f"prioridad guia-pobres: {len(etiquetas)} clases "
              f"(pngs guia >=2, refs totales <= {args.umbral_refs})", flush=True)
    if args.lista:
        with open(args.lista, encoding="utf-8") as fh:
            etiquetas = clases_lista(fh.read().splitlines())
        print(f"prioridad lista: {len(etiquetas)} clases de {args.lista}", flush=True)
    if args.max_clases > 0:
        etiquetas = etiquetas[:args.max_clases]
    print(f"clases objetivo: {len(etiquetas)} | obs ya vistas: {len(vistas)}", flush=True)

    filas, nuevas = [], 0
    errores_api = 0
    racha_errores = 0
    sin_datos = 0
    saltadas = 0
    try:
        for i, clase in enumerate(etiquetas):
            existentes = len([p for p in (VEC / clase).glob("*.jpg")
                              if p.stat().st_size > 10_000]) if (VEC / clase).exists() else 0
            if existentes >= OBJETIVO_POR_CLASE:
                saltadas += 1
                continue
            n = existentes
            busqueda = nombre_busqueda(clase)
            for nombre, pid in PAISES.items():
                if n >= OBJETIVO_POR_CLASE:
                    break
                try:
                    resultados = consultar(busqueda, pid, pausa=args.pausa)
                except ErrorAPI as exc:
                    errores_api += 1
                    racha_errores += 1
                    print(f"[ERROR API] {clase} / {nombre}: {exc}", flush=True)
                    if racha_errores >= MAX_ERRORES_API:
                        raise SystemExit(
                            f"abortado: {racha_errores} errores API consecutivos "
                            f"(descargas OK: {nuevas})") from exc
                    continue
                racha_errores = 0
                if not resultados:
                    sin_datos += 1
                    continue
                for ob in resultados:
                    if n >= OBJETIVO_POR_CLASE:
                        break
                    oid = str(ob.get("id"))
                    if oid in vistas:
                        continue
                    lic = (ob.get("license_code") or "").lower()
                    fotos = ob.get("photos") or []
                    if lic not in LIC_OK or not fotos:
                        continue
                    guardada_obs = False
                    for ph in fotos:
                        if n >= OBJETIVO_POR_CLASE:
                            break
                        url = ph.get("url", "").replace("square.", "large.")
                        destino = VEC / clase / f"v_{n+1}.jpg"
                        if destino.exists():
                            if destino.stat().st_size > 10_000:
                                n += 1
                                guardada_obs = True
                                continue
                            destino.unlink()
                        if descargar(url, destino):
                            filas.append({"fuente": f"inat-{nombre}", "clase": clase,
                                          "archivo": destino.name, "url": url,
                                          "licencia": lic, "obs_id": oid})
                            n += 1
                            guardada_obs = True
                    if guardada_obs:
                        vistas.add(oid)
            if (i + 1) % 25 == 0 or (i + 1) == len(etiquetas):
                nuevas += escribir_manifiesto(filas)
                filas.clear()
                print(f"[{i+1}/{len(etiquetas)}] descargas OK: {nuevas} | "
                      f"sin datos: {sin_datos} | errores API: {errores_api} | "
                      f"saltadas: {saltadas} ({time.strftime('%H:%M')})", flush=True)
    finally:
        nuevas += escribir_manifiesto(filas)
    total = sum(1 for _ in VEC.rglob("*.jpg"))
    print(f"ronda 14 lista: {total} fotos en {len(list(VEC.glob('*')))} carpetas | "
          f"nuevas {nuevas} | saltadas {saltadas} | errores API {errores_api}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
