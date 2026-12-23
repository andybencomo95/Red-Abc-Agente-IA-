#!/usr/bin/env python3
"""T12: real labelled user-confirmation bank for the full flow (honest measurement).

The simulated confirmation in `eval_confirmacion_flujo.py` is an upper bound: the hint is
derived from the true species. This harness collects REAL human confirmations instead:

1. Sample LOO cases with a seeded, reproducible draw: each case is a query image whose
   true species is among the 5 candidates production would show, plus ONE hint a user
   could plausibly give (a department where the species is recorded, or its host plant).
2. Present each case to the user (image path + hint + numbered candidates, never the
   truth) and store the answer in an append-only JSONL.
3. Report the measured confirmation rate and compare it with the production rule on the
   same answered cases.

Files (default `modelos/confirmaciones/`):
    casos.jsonl       sampled cases (contains the truth for the report, never shown)
    respuestas.jsonl  one line per answer: {id, tipo, valor, ts}
    reporte.json      measured summary

Usage:
    python3 scripts/banco_confirmaciones.py --muestrear 40 [--semilla 42] [--forzar]
    python3 scripts/banco_confirmaciones.py --presentar
    python3 scripts/banco_confirmaciones.py --probar FOTO|carpeta [--pista "..."]
    python3 scripts/banco_confirmaciones.py --reporte

`--probar` runs the production photo route, so it needs the project venv where
onnxruntime lives: `.venv/bin/python scripts/banco_confirmaciones.py --probar foto.jpg`.
"""
import argparse
import csv
import hashlib
import json
import sys
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

SALIDA = RAIZ / "modelos" / "confirmaciones"
CASOS = SALIDA / "casos.jsonl"
RESPUESTAS = SALIDA / "respuestas.jsonl"
MIS_FOTOS = SALIDA / "mis_fotos.jsonl"
REPORTE = SALIDA / "reporte.json"
MAX_CANDIDATOS = 5


def norm(texto):
    s = unicodedata.normalize("NFD", str(texto or "").lower())
    return " ".join("".join(c for c in s if unicodedata.category(c) != "Mn").split())


def binomio(nombre):
    return norm(" ".join(str(nombre or "").split()[:2]))


def _votar_por_defecto(vecinos):
    from agente.nucleo import especies_por_voto
    return especies_por_voto(vecinos)


def id_caso(indice):
    return hashlib.sha1(str(indice).encode("utf-8")).hexdigest()[:8]


def muestrear(n, semilla, matriz, orden, etiquetas, regiones, plantas=None, k=50,
              votar=None, canon=None):
    """Seeded LOO draw of confirmation cases.

    matriz/orden/etiquetas: aligned embedding rows, image paths and raw labels.
    regiones: normalized binomial -> list of departments with evidence for it.
    plantas: optional normalized binomial -> host plant name.
    Returns case dicts with the truth (for the report) but a presentation that hides it.
    """
    votar = votar or _votar_por_defecto
    canon = canon or (lambda x: x)
    plantas = plantas or {}
    conj_region = defaultdict(set)
    for clave, regs in regiones.items():
        for r in regs:
            conj_region[r].add(clave)
    rng = np.random.default_rng(semilla)
    orden_aleatorio = rng.permutation(len(etiquetas))
    casos = []
    for iq in orden_aleatorio:
        verdad_label = canon(etiquetas[iq])
        verdad = binomio(verdad_label)
        if not verdad:
            continue
        regs = sorted(regiones.get(verdad) or [])
        planta = plantas.get(verdad)
        if not regs and not planta:
            continue
        sims = matriz[iq] @ matriz.T
        sims[iq] = -10.0
        kk = min(k, len(sims) - 1)
        topk = np.argpartition(-sims, kk)[:kk]
        topk = topk[np.argsort(-sims[topk])]
        vecinos = [(etiquetas[j], float(sims[j])) for j in topk]
        votadas = votar(vecinos)
        candidatos, vistos = [], set()
        for nombre in votadas:
            b = binomio(nombre)
            if b and b not in vistos:
                vistos.add(b)
                candidatos.append(b.capitalize())
            if len(candidatos) >= MAX_CANDIDATOS:
                break
        if not candidatos or verdad.capitalize() not in candidatos:
            continue
        region = regs[rng.integers(len(regs))] if regs else None
        rset = conj_region.get(region, set()) if region else set()
        binomios_up = [binomio(c) for c in candidatos]
        inter = [b for b in binomios_up if b in rset]
        simulado = (inter[0] if inter else binomios_up[0]).capitalize()
        if planta:
            pista = f"la planta cercana era {planta}"
            if region:
                pista = f"la vi en {region}; {pista}"
        else:
            pista = f"la vi en {region}"
        casos.append({
            "id": id_caso(iq),
            "indice": int(iq),
            "imagen": str(orden[iq]),
            "candidatos": candidatos,
            "pista": pista,
            "region": region,
            "planta": planta,
            "verdad": verdad.capitalize(),
            "en_candidatos": True,
            "simulado": simulado,
        })
        if len(casos) >= n:
            break
    return casos


def formatear_caso(caso, numero=None, total=None):
    cabecera = f"[{numero}/{total}]" if numero and total else "[caso]"
    lineas = [
        f"{cabecera} id {caso['id']}  ({caso.get('bench') or 'LOO'})",
        f"Imagen: {caso['imagen']}",
        f"Pista del usuario: {caso['pista']}",
        "Candidatos:",
    ]
    for i, c in enumerate(caso["candidatos"], 1):
        lineas.append(f"  {i}. {c}")
    lineas.append("¿Cuál es? [1-{} / ninguna / saltar / q]".format(len(caso["candidatos"])))
    return "\n".join(lineas)


def validar_respuesta(texto, n_candidatos):
    t = norm(texto)
    if not t:
        return None
    if t in ("q", "salir", "quit"):
        return ("salir", None)
    if t in ("saltar", "s", "skip"):
        return ("saltar", None)
    if t in ("ninguna", "ninguno", "n", "no se", "nose"):
        return ("ninguna", None)
    if t.isdigit():
        i = int(t)
        if 1 <= i <= n_candidatos:
            return ("indice", i - 1)
    return None


def cargar_respuestas(path=RESPUESTAS):
    salida = {}
    if not Path(path).exists():
        return salida
    for linea in Path(path).read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if not linea:
            continue
        try:
            r = json.loads(linea)
        except json.JSONDecodeError:
            continue
        if r.get("id"):
            salida.setdefault(r["id"], r)
    return salida


def registrar_respuesta(path, cid, respuesta, ts=None):
    """Append one answer; refuses a repeated case id (first answer wins)."""
    existentes = cargar_respuestas(path)
    if cid in existentes:
        return False
    tipo, valor = respuesta
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    registro = {"id": cid, "tipo": tipo, "valor": valor,
                "ts": ts or datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with Path(path).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(registro, ensure_ascii=False) + "\n")
    return True


def cargar_casos(path=CASOS):
    if not Path(path).exists():
        return []
    casos = []
    for linea in Path(path).read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if linea:
            try:
                casos.append(json.loads(linea))
            except json.JSONDecodeError:
                continue
    return casos


# --- own-photo trials: the user brings a real photo of a butterfly they know ------

VEREDICTOS = {"1": "top1", "2": "lista", "3": "fuera", "4": "nose",
              "s": "saltar", "salir": "salir", "q": "salir"}


def validar_veredicto(texto):
    """Closed domain: was the true species first, elsewhere in the list, absent, or unknown?"""
    t = norm(texto)
    return VEREDICTOS.get(t)


def cargar_fotos(path=MIS_FOTOS):
    """Latest record per image md5 (an image can be re-judged over time)."""
    salida = {}
    if not Path(path).exists():
        return salida
    for linea in Path(path).read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if not linea:
            continue
        try:
            r = json.loads(linea)
        except json.JSONDecodeError:
            continue
        if r.get("md5"):
            salida[r["md5"]] = r
    return salida


def registrar_foto(path, archivo, md5, candidatos, veredicto, pista="", ts=None):
    """Append one own-photo verdict; refuses an image already judged."""
    if md5 in cargar_fotos(path):
        return False
    if veredicto not in ("top1", "lista", "fuera", "nose", "saltar"):
        return False
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    registro = {"archivo": str(archivo), "md5": md5, "candidatos": candidatos,
                "veredicto": veredicto, "pista": pista,
                "ts": ts or datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with Path(path).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(registro, ensure_ascii=False) + "\n")
    return True


def resumir_fotos(fotos):
    """Own-photo summary; the sample is self-selected, so it never claims 90-95."""
    regs = list(fotos.values()) if isinstance(fotos, dict) else list(fotos)
    cuenta = defaultdict(int)
    for r in regs:
        cuenta[r.get("veredicto")] += 1
    juzgadas = cuenta["top1"] + cuenta["lista"] + cuenta["fuera"]
    pct = lambda a, b: round(100.0 * a / b, 1) if b else 0.0
    return {
        "n": len(regs),
        "top1": cuenta["top1"],
        "lista": cuenta["lista"],
        "fuera": cuenta["fuera"],
        "nose": cuenta["nose"],
        "saltar": cuenta["saltar"],
        "juzgadas": juzgadas,
        "tasa_top1_pct": pct(cuenta["top1"], juzgadas),
        "tasa_en_lista_pct": pct(cuenta["top1"] + cuenta["lista"], juzgadas),
        "can_claim_90_95_user_confirmed": False,
        "nota": ("Fotos elegidas por el propio usuario: muestra autoseleccionada y pequena; "
                 "no autoriza declarar 90-95% como acierto confirmado."),
    }


def probar_una_foto(ruta, pista=""):
    """Run the production photo route on a real image and record the user's verdict."""
    import hashlib
    from agente.nucleo import responder_foto

    md5 = hashlib.md5(Path(ruta).read_bytes()).hexdigest()
    if md5 in cargar_fotos():
        print(f"(ya juzgada: {ruta})")
        return True
    r = responder_foto(str(ruta), pista=pista)
    print()
    print(f"Foto: {ruta}")
    if pista:
        print(f"Pista: {pista}")
    print(r.get("texto", ""))
    for f in r.get("fuentes") or []:
        print(f"  fuente: {f}")
    print("¿Qué pasó con la especie correcta?")
    print("  1) era la primera opción   2) estaba en la lista pero no primera")
    print("  3) no estaba en la lista  4) no sé    s) saltar    q) salir")
    while True:
        try:
            texto = input("> ")
        except (EOFError, KeyboardInterrupt):
            print("\nGuardado parcial; reanuda con --probar.")
            return False
        v = validar_veredicto(texto)
        if v is None:
            print("Respuesta no válida. Use 1-4, s o q.")
            continue
        if v == "salir":
            return False
        registrar_foto(MIS_FOTOS, ruta, md5, r.get("texto", ""), v, pista)
        return True


def probar(ruta, pista=""):
    p = Path(ruta)
    if p.is_dir():
        fotos = sorted(a for a in p.iterdir()
                       if a.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
        print(f"{len(fotos)} fotos en {p}")
        for a in fotos:
            if not probar_una_foto(a, pista):
                break
        return 0
    if not p.exists():
        print(f"No existe {p}")
        return 1
    probar_una_foto(p, pista)
    return 0


def resumir(casos, respuestas):
    por_id = {c["id"]: c for c in casos}
    respondidos = [por_id[i] for i in respuestas if i in por_id
                   and respuestas[i]["tipo"] in ("indice", "ninguna")]
    saltados = [i for i, r in respuestas.items() if r["tipo"] == "saltar" and i in por_id]
    pendientes = [c for c in casos if c["id"] not in respuestas]
    aciertos = ninguna = fallos = 0
    con_verdad = aciertos_verdad = 0
    sim_verdad = sim_ciertos = 0
    for c in respondidos:
        r = respuestas[c["id"]]
        verdad = norm(c["verdad"])
        if c.get("en_candidatos"):
            con_verdad += 1
        if r["tipo"] == "ninguna":
            ninguna += 1
        elif norm(c["candidatos"][r["valor"]]) == verdad:
            aciertos += 1
            if c.get("en_candidatos"):
                aciertos_verdad += 1
        else:
            fallos += 1
        if c.get("simulado") and c.get("en_candidatos"):
            sim_verdad += 1
            sim_ciertos += int(norm(c["simulado"]) == verdad)
    n = len(respondidos)
    pct = lambda a, b: round(100.0 * a / b, 1) if b else 0.0
    return {
        "n_casos": len(casos),
        "respondidos": n,
        "saltados": len(saltados),
        "pendientes": len(pendientes),
        "aciertos_usuario": aciertos,
        "fallos_usuario": fallos,
        "ninguna": ninguna,
        "tasa_usuario_pct": pct(aciertos, n),
        "verdad_en_candidatos": con_verdad,
        "tasa_usuario_en_candidatos_pct": pct(aciertos_verdad, con_verdad),
        "simulados_con_verdad": sim_verdad,
        "aciertos_simulado_regla": sim_ciertos,
        "tasa_simulado_en_candidatos_pct": pct(sim_ciertos, sim_verdad),
        "can_claim_90_95_user_confirmed": False,
        "nota": ("Tasa de confirmacion HUMANA medida, independiente del corpus, pero de "
                 "muestra pequena y autoconfirmada: no autoriza declarar 90-95% como "
                 "acierto confirmado hasta tener suficiente n y variedad de usuarios."),
    }


# --- data-backed helpers ------------------------------------------------------------

def _cargar_mundo():
    """Real LOO world: embeddings, labels, image order, regional loader and plants."""
    import json as _json
    import eval_flujo_completo as E
    from agente.hospederas import cargar_hospederas
    from agente.regiones import Regional

    matriz = np.load(E.EMBEDS).astype(np.float32)
    etiquetas = _json.loads(E.ETIQUETAS.read_text(encoding="utf-8"))
    orden = E.archivos_indice()
    assert len(orden) == len(etiquetas) == len(matriz), "indice desalineado"
    reg = Regional()
    regiones = {k: sorted({r["region"] for r in filas
                           if r.get("region") and r["region"] != "Colombia"})
                for k, filas in reg.por_taxon.items()}
    plantas = {k: v["planta"] for k, v in cargar_hospederas().items() if v.get("planta")}
    return E, matriz, etiquetas, orden, regiones, plantas


def muestrear_real(n, semilla):
    E, matriz, etiquetas, orden, regiones, plantas = _cargar_mundo()
    casos = muestrear(n, semilla, matriz, orden, etiquetas, regiones, plantas,
                      k=50, canon=E._nombre_especie)
    return casos


def presentar_interactivo():
    casos = cargar_casos()
    if not casos:
        print("No hay casos. Ejecute primero --muestrear N.")
        return 1
    respuestas = cargar_respuestas()
    pendientes = [c for c in casos if c["id"] not in respuestas]
    print(f"{len(casos)} casos, {len(pendientes)} pendientes. Imagen: abra la ruta indicada.")
    for numero, c in enumerate(pendientes, 1):
        print()
        print(formatear_caso(c, numero=numero, total=len(pendientes)))
        while True:
            try:
                texto = input("> ")
            except (EOFError, KeyboardInterrupt):
                print("\nGuardado parcial; puede reanudar con --presentar.")
                return 0
            r = validar_respuesta(texto, len(c["candidatos"]))
            if r is None:
                print(f"Respuesta no valida. Use 1-{len(c['candidatos'])}, ninguna, saltar o q.")
                continue
            if r[0] == "salir":
                return 0
            registrar_respuesta(RESPUESTAS, c["id"], r)
            break
    return 0


def guardar_casos(casos, forzar=False):
    if CASOS.exists() and not forzar:
        print(f"Ya existe {CASOS}; use --forzar para reemplazarlo.")
        return 1
    SALIDA.mkdir(parents=True, exist_ok=True)
    CASOS.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in casos),
                     encoding="utf-8")
    print(f"{len(casos)} casos -> {CASOS}")
    return 0


def reporte():
    casos = cargar_casos()
    respuestas = cargar_respuestas()
    r = resumir(casos, respuestas)
    if MIS_FOTOS.exists():
        r["fotos_propias"] = resumir_fotos(cargar_fotos())
    SALIDA.mkdir(parents=True, exist_ok=True)
    REPORTE.write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, indent=1))
    print(f"-> {REPORTE}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--muestrear", type=int, metavar="N")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--forzar", action="store_true")
    ap.add_argument("--presentar", action="store_true")
    ap.add_argument("--reporte", action="store_true")
    ap.add_argument("--probar", metavar="FOTO|carpeta",
                    help="ruta de produccion sobre una foto propia (o carpeta) y registra el veredicto")
    ap.add_argument("--pista", default="", help="pista opcional para --probar")
    args = ap.parse_args()
    if not (args.muestrear or args.presentar or args.reporte or args.probar):
        ap.error("indica --muestrear N, --presentar, --probar o --reporte")
    if args.muestrear:
        rc = guardar_casos(muestrear_real(args.muestrear, args.semilla), forzar=args.forzar)
        if rc:
            return rc
    if args.presentar:
        return presentar_interactivo()
    if args.probar:
        return probar(args.probar, pista=args.pista)
    if args.reporte:
        return reporte()
    return 0


if __name__ == "__main__":
    sys.exit(main())
