"""Prueba de campo a escala del agente en produccion (v13).

El trabajo que el usuario haria a mano: subir fotos DIFERENTES de cada especie
(y de las parecidas) y ver si el agente se confunde. Automatizado y honesto:

- Consultas NUNCA vistas: observaciones iNat con order_by=random cuyo obs_id NO
  este en los manifiestos v2/v3 (nada de lo que ya esta en el indice).
- Fotos guardadas en consultas/<clase>/ (NUNCA en tiles/): el indice no cambia.
- Cada foto se POSTea a /api/foto y se registra: top-1, top-3, aciertos a nivel
  binomial, latencia, y confusion dirigida contra los grupos de parecidas
  (caracteres_lookalike.csv).
- Reanudable: salta archivos ya probados. Estadisticas corriendo cada 50 fotos.

Priorizacion: (1) especies de grupos de parecidas, (2) muestra aleatoria del
resto. OBJETIVO_POR_ESPECIE fotos por clase (2 en esta corrida).
"""
import base64
import csv
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CONSULTAS = RAIZ.parent / "agente-datos" / "imagenes" / "consultas"
RESULTADOS = RAIZ / "modelos" / "prueba_campo_resultados.jsonl"
LOOKALIKE = RAIZ.parent / "agente-datos" / "data" / "caracteres_lookalike.csv"
API_INAT = "https://api.inaturalist.org/v1/observations"
API_AGENTE = "http://127.0.0.1:8901/api/foto"
OBJETIVO_POR_ESPECIE = 2
LICENCIAS_OK = {"cc-by", "cc-by-nc", "cc0", "cc-by-sa"}
MUESTRA_RESTO = 100000   # extension: cubrir todas las clases restantes


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def binomio(nombre):
    return " ".join(norm(nombre).split()[:2])


def canon(nombre):
    """Nombre canonico del checklist (los nombres de guia viejos se mapean via equivalencias)."""
    try:
        sys.path.insert(0, str(RAIZ))
        from agente.nucleo import _nombre_checklist
        return " ".join(_nombre_checklist(nombre).split()[:2]).lower()
    except Exception:
        return binomio(nombre)


def cargar_obs_vistas():
    vistas = set()
    for m in ("manifiesto_v2.csv", "manifiesto_v3.csv"):
        p = RAIZ.parent / "agente-datos" / "imagenes" / ("externas_v2" if "v2" in m else "externas_v3") / m
        if p.exists():
            with open(p, encoding="utf-8") as f:
                vistas |= {r["obs_id"] for r in csv.DictReader(f)}
    return vistas


def cargar_parecidas(etiquetas_set):
    grupos = defaultdict(list)
    with open(LOOKALIKE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("especie") or not r.get("grupo"):
                continue
            disc = r.get("discrimina_de") or ""
            nombres = [r["especie"]] + [x.strip() for x in disc.replace(" y ", ",").split(",") if x.strip()]
            nombres = [n for n in nombres if n]
            for n in nombres:
                n2 = re.sub(r"\s+\([^)]*\)", "", n)
                b = binomio(re.sub(r"\s+[A-Z][a-z]+ \d{4}.*$", "", n2))
                if b in etiquetas_set:
                    grupos[r["grupo"]].append(b)
    return {g: sorted(set(v)) for g, v in grupos.items() if len(set(v)) >= 2}


def observaciones_frescas(nombre, vistas, extra=""):
    q = urllib.parse.quote(nombre)
    if not extra:
        extra = "&quality_grade=any&order_by=random"
    url = f"{API_INAT}?place_id=7196&taxon_name={q}&photos=true&per_page=20{extra}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "REDABC-agente/2.0 (investigacion)"})
        with urllib.request.urlopen(req, timeout=20) as r:
            obs = json.load(r).get("results", [])
    except Exception:
        return []
    return [o for o in obs if (o.get("license_code") or "").lower() in LICENCIAS_OK
            and o.get("photos") and str(o.get("id")) not in vistas]


def descargar(url, destino):
    destino.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "REDABC-agente/2.0"})
        with urllib.request.urlopen(req, timeout=25) as r, open(destino, "wb") as f:
            f.write(r.read())
        return destino.stat().st_size > 10_000
    except Exception:
        if destino.exists():
            destino.unlink()
        return False


def probar_foto(ruta):
    t0 = time.time()
    data = json.dumps({"imagen": base64.b64encode(open(ruta, "rb").read()).decode(),
                       "sesion": "prueba-campo"}).encode()
    req = urllib.request.Request(API_AGENTE, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            resp = json.load(r)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    texto = resp.get("texto", "")
    candidatos = []
    m = re.search(r"parecen a su foto:\s*(.+?)\.\s", texto)
    if m:
        candidatos = [c.strip() for c in m.group(1).split(", ") if c.strip()]
    return {"top1": candidatos[0] if candidatos else None,
            "top3": candidatos[:3], "latencia_s": round(time.time() - t0, 2)}


def main():
    random.seed(2026)
    CONSULTAS.mkdir(parents=True, exist_ok=True)
    etiquetas = json.loads((RAIZ / "modelos" / "tiles_labels.json").read_text(encoding="utf-8"))
    clases = sorted(set(etiquetas))
    set_bin = {binomio(c) for c in clases}
    clases_por_bin = defaultdict(list)
    for c in clases:
        clases_por_bin[binomio(c)].append(c)
    vistas = cargar_obs_vistas()
    parecidas = cargar_parecidas(set_bin)
    print(f"clases: {len(clases)} | obs ya vistas: {len(vistas)} | grupos de parecidas: {len(parecidas)}", flush=True)
    bines_parecidas = {b for v in parecidas.values() for b in v}
    prioridad = sorted({c for b in bines_parecidas for c in clases_por_bin[b]})
    resto = [c for c in clases if binomio(c) not in bines_parecidas]
    random.shuffle(resto)
    objetivo = prioridad + resto[:MUESTRA_RESTO]
    print(f"objetivo: {len(objetivo)} clases ({len(prioridad)} de parecidas + {min(MUESTRA_RESTO, len(resto))} aleatorias)", flush=True)

    # cola de descargas: (ruta, clase) para especies con fotos frescas
    hechas = set()
    if RESULTADOS.exists():
        with open(RESULTADOS, encoding="utf-8") as f:
            for linea in f:
                try:
                    hechas.add(json.loads(linea)["archivo"])
                except Exception:
                    pass
    print(f"ya probadas: {len(hechas)}", flush=True)

    def descargar_clase(clase):
        # cadena de nombres: clase completa -> binomio -> binomio con paginas profundas
        # (muchas clases de la guia llevan nombres antiguos o subespecíficos que iNat
        # resuelve mal con order_by=random)
        b = binomio(clase)
        intentos = [(clase, ""), (b, ""), (b, "&order_by=votes&page=2"), (b, "&order_by=votes&page=3")]
        obs = []
        for nombre, extra in intentos:
            obs = observaciones_frescas(nombre, vistas, extra)
            if obs:
                break
        rutas = []
        n = 0
        for ob in obs:
            for ph in ob.get("photos", []):
                if n >= OBJETIVO_POR_ESPECIE:
                    break
                url = ph.get("url", "").replace("square.", "large.")
                if not url:
                    continue
                destino = CONSULTAS / clase / f"q{n+1}_{ob['id']}.jpg"
                if str(destino) in hechas or (destino.exists() and destino.stat().st_size > 10_000):
                    n += 1
                    continue
                if descargar(url, destino):
                    n += 1
                    rutas.append(destino)
            if n >= OBJETIVO_POR_ESPECIE:
                break
        return rutas

    t0 = time.time()
    pruebas = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for rutas in ex.map(descargar_clase, objetivo):
            pruebas.extend(rutas)
    print(f"descargas frescas: {len(pruebas)} ({time.time()-t0:.0f}s)", flush=True)
    pendientes = [p for p in pruebas if str(p) not in hechas]
    print(f"por probar: {len(pendientes)}", flush=True)

    grupo_de = {b: g for g, v in parecidas.items() for b in v}
    resultados = 0
    t1 = time.time()
    with ThreadPoolExecutor(max_workers=3) as ex:
        for ruta, resp in zip(pendientes, ex.map(probar_foto, pendientes)):
            clase = ruta.parent.name
            fila = {"clase": clase, "archivo": str(ruta), **resp}
            if "top1" in resp and resp["top1"]:
                fila["ok1"] = canon(resp["top1"]) == canon(clase)
                fila["ok3"] = any(canon(c) == canon(clase) for c in resp["top3"])
                g = grupo_de.get(binomio(clase))
                if g:
                    fila["grupo_parecidas"] = g
                    fila["confusion_dirigida"] = any(
                        binomio(c) in g and binomio(c) != binomio(clase) for c in resp["top3"])
            with open(RESULTADOS, "a", encoding="utf-8") as f:
                f.write(json.dumps(fila, ensure_ascii=False) + "\n")
            resultados += 1
            if resultados % 50 == 0:
                resumir()
    resumir(final=True)


def resumir(final=False):
    filas = []
    with open(RESULTADOS, encoding="utf-8") as f:
        for linea in f:
            try:
                filas.append(json.loads(linea))
            except Exception:
                pass
    con = [r for r in filas if "ok1" in r]
    if not con:
        return
    a1 = sum(r["ok1"] for r in con)
    a3 = sum(r["ok3"] for r in con)
    n = len(con)
    lp = [r for r in con if "grupo_parecidas" in r]
    cd = sum(1 for r in lp if r.get("confusion_dirigida"))
    a1p = sum(r["ok1"] for r in lp)
    lat = np_media([r.get("latencia_s", 0) for r in con])
    texto = (f"[{'FINAL' if final else 'progreso'}] probadas={n} | top1={100*a1/n:.1f}% | top3={100*a3/n:.1f}% | "
             f"latencia={lat:.1f}s | parecidas={len(lp)} (top1 {100*a1p/max(1,len(lp)):.1f}%, "
             f"confusion dirigida {100*cd/max(1,len(lp)):.1f}%)")
    print(texto, flush=True)
    if final:
        (RAIZ / "modelos" / "prueba_campo_resumen.txt").write_text(texto + "\n", encoding="utf-8")


def np_media(xs):
    xs = [x for x in xs if x]
    return sum(xs) / len(xs) if xs else 0.0


if __name__ == "__main__":
    main()
