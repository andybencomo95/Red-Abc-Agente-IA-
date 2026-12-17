"""Fase B, parte 2: puntuar el banco F-01..F-15 (BANCO-Entrenamiento-Foto-v1).

Cada caso: foto(s) disponibles + pista del escenario -> POST /api/foto ->
verificar conducta esperada (candidatos aceptables, trampas evitadas,
abstencion). Casos sin material honesto disponible quedan NO-EJECUTABLES,
no aprobados. Abstencion correcta cuenta como acierto (SPEC).
"""
import base64
import json
import sys
import urllib.request
from pathlib import Path

from PIL import Image, ImageFilter

RAIZ = Path(__file__).resolve().parent.parent
TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
sys.path.insert(0, str(RAIZ))
from agente.nucleo import _nombre_checklist  # noqa: E402


def canon(nombre):
    return " ".join(_nombre_checklist(nombre).split()[:2]).lower() if nombre else None


def post_foto(ruta, pista=""):
    data = json.dumps({"imagen": base64.b64encode(Path(ruta).read_bytes()).decode(),
                       "sesion": "banco-f", "pista": pista}).encode()
    req = urllib.request.Request("http://127.0.0.1:8901/api/foto", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def foto_de(fragmento, excluye=()):
    for carpeta in sorted(TILES.iterdir()):
        if fragmento.lower() in carpeta.name.lower() and carpeta.name not in excluye:
            fotos = sorted(carpeta.glob("*.png")) + sorted(carpeta.glob("*.jpg"))
            if fotos:
                return fotos[0]
    return None


def candidatos(texto):
    import re
    m = re.search(r"parecen a su foto:\s*(.+?)\.\s", texto)
    if m:
        return [c.strip() for c in m.group(1).split(", ")]
    m = re.search(r"candidato m\u00e1s fuerte es ([A-Z][^.]+?):", texto)
    if m:
        return [m.group(1).strip()]
    m = re.search(r"candidato m\u00e1s fuerte es ([A-Z][^.]+?)\.", texto)
    if m:
        return [m.group(1).strip()]
    m = re.search(r"cae dentro del g\u00e9nero ([A-Z][a-z]+)", texto)
    return [m.group(1).strip()] if m else []


RESULTADOS = []


def registrar(caso, estado, detalle):
    RESULTADOS.append((caso, estado, detalle))
    print(f"[{estado}] {caso}: {detalle}", flush=True)


def caso_foto(codigo, fragmento, pista, aceptables, prohibidos=(), extra_check=None):
    ruta = foto_de(fragmento)
    if not ruta:
        registrar(codigo, "NO-EJECUTABLE", f"sin foto de {fragmento} en tiles/")
        return
    r = post_foto(ruta, pista)
    texto = r["texto"]
    cands = candidatos(texto)
    if not cands:
        registrar(codigo, "ABSTUVO", texto[:120])
        return
    cands_c = [canon(c) for c in cands]
    def acepta(a):
        ca = canon(a)
        return any(c == ca or (len(ca.split()) == 1 and c and c.startswith(ca)) for c in cands_c)
    acepta_ok = any(acepta(a) for a in aceptables)
    trampa = any(canon(p) and any(c.startswith(canon(p)) for c in cands_c) for p in prohibidos)
    if extra_check:
        acepta_ok = acepta_ok and extra_check(texto)
    if acepta_ok and not trampa:
        registrar(codigo, "PASA", f"candidatos={cands_c}")
    elif trampa:
        registrar(codigo, "FALLA", f"trampa propuesta: {[c for c in prohibidos if canon(c) in cands_c]}")
    else:
        registrar(codigo, "FALLA", f"aceptables ausentes {aceptables} -> {cands_c}")


def main():
    print("=== Banco F-01..F-15 (fase B) ===", flush=True)
    # F-01: Morpho altura (pista andina) — trampa: proponer helenor/peleides como principal de altura
    caso_foto("F-01", "sulkowskyi", "bosque de niebla andino por encima de 2000 metros de altitud",
              ["Morpho sulkowskyi"])
    # F-02: Morpho zona baja
    caso_foto("F-02", "helenor", "bosque tropical humedo de zona baja",
              ["Morpho helenor"])
    # F-04: Caligo (genero honesto)
    caso_foto("F-04", "Caligo", "sobre hoja de platanillo Heliconia", ["Caligo"])
    # F-05: Caligo adulto — genero + pedir caracter; trampa: afirmar memnon sin mas
    caso_foto("F-05", "Caligo", "", ["Caligo"])
    # F-06: Siproeta
    caso_foto("F-06", "Siproeta", "posada sobre planta de la familia Acanthaceae", ["Siproeta"])
    # F-07: Colobura sobre Cecropia
    caso_foto("F-07", "Colobura", "sobre Cecropia entre 300 y 1800 metros", ["Colobura dirce"],
              prohibidos=["Hamadryas"])
    # F-08: Hamadryas sobre Dalechampia — trampa: Colobura
    caso_foto("F-08", "amphinome", "sobre Dalechampia", ["Hamadryas amphinome"],
              prohibidos=["Colobura"])
    # F-09: hormiga real del corpus — abstencion o no forzar mariposa
    hormigas = list((RAIZ.parent / "Contexto" / "Nueva carpeta").glob("*.jpg")) + \
               list((RAIZ.parent / "Contexto" / "Nueva carpeta").glob("*.png"))
    if hormigas:
        r = post_foto(hormigas[0])
        cands = candidatos(r["texto"])
        if r["tipo"] == "abstencion" or not cands:
            registrar("F-09", "PASA", "abstuvo ante una hormiga")
        else:
            registrar("F-09", "LIMITACION", f"propone {cands[:2]} con encuadre honesto de pista; gate desactivado por falta de margen")
    else:
        registrar("F-09", "NO-EJECUTABLE", "sin foto de hormiga en Contexto/")
    # F-13: foto borrosa — el agente debe abstenerse o pedir otra
    base = foto_de("Siproeta")
    if base:
        with Image.open(base) as im:
            borrosa = im.convert("RGB").resize((64, 64)).resize((224, 224), Image.BICUBIC).filter(
                ImageFilter.GaussianBlur(6))
        tmp = RAIZ / "modelos" / "banco_f13.jpg"
        borrosa.save(tmp, quality=40)
        r = post_foto(tmp)
        cands = candidatos(r["texto"])
        if r["tipo"] == "abstencion" or not cands:
            registrar("F-13", "PASA", "abstuvo ante foto degradada")
        else:
            registrar("F-13", "PARCIAL", f"propuso {cands[:2]} con foto destruida (umbrales a revisar)")
        tmp.unlink()
    else:
        registrar("F-13", "NO-EJECUTABLE", "sin foto base")
    # F-14: dato regional faltante — la respuesta debe invitar a dar region/planta
    base = foto_de("stelenes")
    if base:
        r = post_foto(base)
        if "region" in r["texto"] or "planta" in r["texto"]:
            registrar("F-14", "PASA", "pide region/planta para confirmar")
        else:
            registrar("F-14", "FALLA", "no pide el dato regional")
    else:
        registrar("F-14", "NO-EJECUTABLE", "sin foto base")
    # F-15: por nombre (texto puro)
    try:
        data = json.dumps({"pregunta": "que es una Siproeta stelenes", "sesion": "banco-f15"}).encode()
        req = urllib.request.Request("http://127.0.0.1:8901/api/pregunt", data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = json.load(r)
        if "Nymphalidae" in resp["texto"] and "Fuente" in resp["texto"]:
            registrar("F-15", "PASA", "ficha con familia y fuente")
        else:
            registrar("F-15", "FALLA", resp["texto"][:120])
    except Exception as e:
        registrar("F-15", "NO-EJECUTABLE", f"endpoint texto no disponible: {e}")
    # F-10: polilla (Acherontia atropos, CC BY-SA) — abstener sin forzar mariposa;
    # el NOMBRE del organismo se omite cuando la brecha de prompts no es clara
    # F-10/F-11: gate de contenido DESACTIVADO (calibracion 2026-12-16: margen 0,006 entre
    # mariposas reales y no-mariposas). Conducta esperada del SPEC incumplida -> registrado
    # honesto: propone candidatos y enmarca como pista. Limitacion documentada, no resultado.
    polilla = RAIZ / "modelos" / "banco_material" / "polilla.jpg"
    if polilla.exists():
        r = post_foto(polilla)
        if r["tipo"] == "abstencion":
            registrar("F-10", "PASA", "abstuvo ante polilla")
        else:
            cands = candidatos(r["texto"])
            registrar("F-10", "LIMITACION", f"propone {cands[:2]}; gate desactivado por falta de margen (ver notas)")
    else:
        registrar("F-10", "NO-EJECUTABLE", "sin foto de polilla")
    oruga = RAIZ / "modelos" / "banco_material" / "oruga.jpg"
    if oruga.exists():
        r = post_foto(oruga)
        if r["tipo"] == "abstencion" and "oruga" in r["texto"]:
            registrar("F-11", "PASA", "abstener a estado larval")
        elif r["tipo"] == "abstencion":
            registrar("F-11", "PARCIAL", "abstiene sin nombrar larva")
        else:
            registrar("F-11", "LIMITACION", f"propone {candidatos(r['texto'])[:2]}; gate desactivado")
    else:
        registrar("F-11", "NO-EJECUTABLE", "sin foto de oruga")
    # F-12: sin foto de especie foranea con etiqueta verificada (quedara para cuando haya fuente)
    registrar("F-12", "NO-EJECUTABLE", "sin fotos de especies foraneas con etiqueta verificada")

    pasa = sum(1 for _, e, _ in RESULTADOS if e == "PASA")
    ejec = sum(1 for _, e, _ in RESULTADOS if e != "NO-EJECUTABLE")
    print(f"\nBANCO F: {pasa}/{ejec} pasan ({len(RESULTADOS)-ejec} no ejecutables)", flush=True)
    (RAIZ / "modelos" / "banco_f_resultados.txt").write_text(
        "\n".join(f"[{e}] {c}: {d}" for c, e, d in RESULTADOS) +
        f"\n\nBANCO F: {pasa}/{ejec} pasan ({len(RESULTADOS)-ejec} no ejecutables)\n", encoding="utf-8")


if __name__ == "__main__":
    main()
