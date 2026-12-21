"""Stdlib test runner for the agent core (T4): the 8 cases from odd/tasks/agente-nucleo.md.

Run: python3 tests/test_nucleo.py   (from the repo root)
"""
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agente.nucleo import responder  # noqa: E402

CASOS = [
    ("clasificacion por nombre cientifico",
     "¿Qué es una Siproeta stelenes?",
     ["Nymphalidae", "tipo Nymphalinae", "Lista de chequeo"]),
    ("nombre coloquial del glosario",
     "¿Qué es el casco de vaca?",
     ["Danaus plexippus", "Fuente"]),
    ("especie inexistente -> alcance",
     "Háblame de Xyzzy mariposa inexistente",
     ["solo identifica mariposas"]),
    ("hormiga -> no es mariposa",
     "Tengo una foto de una hormiga",
     ["hormiga"]),
    ("polilla -> aviso",
     "Es una polilla",
     ["polilla", "no una mariposa diurna"]),
    ("fuera de alcance -> alcance",
     "¿Qué es la bioeconomía?",
     ["solo identifica mariposas"]),
    ("saludo -> alcance",
     "hola",
     ["solo identifica mariposas"]),
    ("conteo -> alcance",
     "¿Cuántas especies de mariposas hay en Colombia?",
     ["solo identifica mariposas"]),
    ("comercial -> alcance",
     "¿Cuál es el precio de la mariposa monarca?",
     ["solo identifica mariposas"]),
]

REGLAS_EXTRA = [
    ("sin emojis",
     lambda r: not any(ord(c) > 0x2100 and unicodedata.category(c) == "So" for c in r["texto"])),
    ("determinismo", None),
    ("autor y año no crean especies falsas",
     lambda r: "peleides kollar" not in r["texto"].lower() and "peleides Kollar" not in r["texto"]),
]


def main():
    from agente.taxonomia import Taxonomia
    tax = Taxonomia()
    fallos = 0
    for nombre, pregunta, esperados in CASOS:
        r = responder(pregunta)
        ok = all(e in r["texto"] for e in esperados)
        estado = "PASS" if ok else "FAIL"
        if not ok:
            fallos += 1
        print(f"[{estado}] {nombre}: tipo={r['tipo']}")
        if not ok:
            print("   esperado:", esperados)
            print("   recibido:", r["texto"][:220])
    # regla: emojis
    r = responder("¿Qué es una Colobura dirce?")
    if not REGLAS_EXTRA[0][1](r):
        fallos += 1
        print("[FAIL] sin emojis")
    else:
        print("[PASS] sin emojis")
    # regla: determinismo
    a, b = responder("¿Qué es una Morpho helenor?"), responder("¿Qué es una Morpho helenor?")
    if a["texto"] == b["texto"]:
        print("[PASS] determinismo")
    else:
        fallos += 1
        print("[FAIL] determinismo")
    # regla: autor+año no inventan especie
    r = responder("Cuéntame de Morpho peleides Kollar 1850")
    if REGLAS_EXTRA[2][1](r):
        print("[PASS] autor y año no crean especies falsas")
    else:
        fallos += 1
        print("[FAIL] autor y año no crean especies falsas ->", r["texto"][:160])
    # regla: toda respuesta informativa cita fuente o abstiene/deriva explicitamente
    r = responder("¿Dónde vive la mariposa monarca?")
    if "Fuente" in r["texto"] or "no está en el corpus" in r["texto"]:
        print("[PASS] citación obligatoria")
    else:
        fallos += 1
        print("[FAIL] citación obligatoria ->", r["texto"][:160])
    print(f"\nRESULTADO: {len(CASOS) + 4 - fallos}/{len(CASOS) + 4} pasan")
    return 1 if fallos else 0


if __name__ == "__main__":
    pass

CASOS = CASOS  # (documented: bank cases live in tests/banco.py)


CASOS_INTEGRACION = [
    ("clave se inicia con pedido de identificacion",
     "Quiero identificar una mariposa",
     "familia"),
    ("clave continua por turnos",
     "Nymphalidae",
     "g"),
]


def test_integracion():
    fallos = 0
    r = responder(CASOS_INTEGRACION[0][1])
    if CASOS_INTEGRACION[0][2] not in r["texto"]:
        fallos += 1
        print("[FAIL]", CASOS_INTEGRACION[0][0], "->", r["texto"][:140])
    else:
        print("[PASS]", CASOS_INTEGRACION[0][0])
    r2 = responder(CASOS_INTEGRACION[1][1])
    if CASOS_INTEGRACION[1][2] not in r2["texto"]:
        fallos += 1
        print("[FAIL]", CASOS_INTEGRACION[1][0], "->", r2["texto"][:140])
    else:
        print("[PASS]", CASOS_INTEGRACION[1][0])
    print(f"INTEGRACION: {2 - fallos}/2 pasan")
    return fallos



def test_equivalencias():
    """Las fotos de taxones enlazados por equivalencia muestran el nombre del checklist (S7)."""
    fallos = 0
    from agente.nucleo import _nombre_checklist
    casos = [("Quadrus calavius", "Ouleus calavius"), ("Mnasicles remella", "Mnasicles remella")]
    for guia, esperado in casos:
        r = _nombre_checklist(guia)
        if r != esperado:
            fallos += 1
            print(f"[FAIL] {guia} -> {r} (esperado {esperado})")
        else:
            print(f"[PASS] {guia} -> {r}")
    print(f"EQUIVALENCIAS: {2 - fallos}/2 pasan")
    return fallos


def test_refinamientos():
    """Casos de la prueba de campo: sin cortes a mitad de palabra, 'similares' no es el conteo."""
    fallos = 0
    r = responder("que es bioeconomia")
    cuerpo = r["texto"].split("(Fuente:")[0].strip()
    if cuerpo and cuerpo[-1] not in ".!?":
        fallos += 1
        print("[FAIL] respuesta termina en oracion completa ->", cuerpo[-60:])
    else:
        print("[PASS] respuesta termina en oracion completa")
    r2 = responder("cuantas son similares entre si")
    if r2["texto"] == responder("cuantas mariposas hay en colombia")["texto"]:
        fallos += 1
        print("[FAIL] 'similares' no debe responder el conteo de especies")
    else:
        print("[PASS] 'cuantas son similares' no responde el conteo")
    if "no inventar una cifra" not in r2["texto"]:
        fallos += 1
        print("[FAIL] honestidad sobre la cifra ->", r2["texto"][:120])
    else:
        print("[PASS] honesto sobre la cifra inexistente")
    print(f"REFINAMIENTOS: {3 - fallos}/3 pasan")
    return fallos


def test_foto():
    fallos = 0
    from agente.nucleo import responder_foto
    r = responder_foto(b"fake")
    if r["tipo"] not in ("abstencion", "clave_candidatos"):
        fallos += 1
        print("[FAIL] foto responde honestamente ->", r["tipo"], r["texto"][:100])
    else:
        print("[PASS] foto responde honestamente (" + r["tipo"] + ")")
    if any(ord(c) > 0x2100 for c in r["texto"]):
        fallos += 1
        print("[FAIL] foto sin emojis")
    else:
        print("[PASS] foto sin emojis")
    print(f"FOTO: {2 - fallos}/2 pasan")
    return fallos


def test_foto_nomariposa_y_lookalike():
    """F-05 del banco: grupo lookalike responde a genero sin afirmar especie.

    El gate de no-mariposa (F-09) fue DESACTIVADO tras calibracion 2026-12-16: la similitud
    imagen-vs-prompt de BioCLIP2 no separa mariposas reales de no-mariposas con margen
    (tiles reales: 0,000-0,024 vs prompts equivocados; oruga real 0,030 -> solapamiento 0,006),
    y activarlo producia abstenciones FALSAS sobre mariposas reales. Queda documentado en
    odd/notas-foto.md; la conducta honesta (candidatos + tasa declarada) cubre el caso."""
    fallos = 0
    from PIL import Image
    import agente.vision as vision
    from agente.nucleo import responder_foto
    original = vision.candidatos_por_foto
    # dos Caligo en candidatos -> respuesta a nivel genero sin afirmar especie
    vision.candidatos_por_foto = lambda img, k=3: (None, [
        ("Caligo atreus", 0.9), ("Caligo memnon", 0.85), ("Arumecla galliena", 0.7)])
    try:
        r = responder_foto(Image.new("RGB", (10, 10)))
    finally:
        vision.candidatos_por_foto = original
    if "género Caligo" not in r["texto"] and "genero Caligo" not in r["texto"]:
        fallos += 1
        print("[FAIL] lookalike Caligo deberia responder a genero ->", r["texto"][:160])
    elif "no le aseguro la especie" not in r["texto"]:
        fallos += 1
        print("[FAIL] falta la honestidad de genero ->", r["texto"][:160])
    else:
        print("[PASS] grupo lookalike responde a genero sin afirmar especie")
    print(f"LOOKALIKE GENERO: {1 - fallos}/1 pasa")
    return fallos


def test_foto_dedup():
    """Los candidatos de foto no deben repetir la misma especie (S1/S2: respuesta clara)."""
    fallos = 0
    from PIL import Image
    import agente.vision as vision
    from agente.nucleo import responder_foto
    original = vision.candidatos_por_foto
    orig_clasif = vision.clasificar_organismo
    vision.clasificar_organismo = lambda v: ("mariposa", 0.0, 0.0)
    vision.candidatos_por_foto = lambda img, k=3: (None, [
        ("Lamprospilus orcidia", 0.90),
        ("Lamprospilus orcidia", 0.85),
        ("Arumecla galliena", 0.70)])
    try:
        r = responder_foto(Image.new("RGB", (10, 10)))
    finally:
        vision.candidatos_por_foto = original
        vision.clasificar_organismo = orig_clasif
    if r["tipo"] != "clave_candidatos":
        fallos += 1
        print("[FAIL] tipo esperado clave_candidatos ->", r["tipo"])
    elif "orcidia, Lamprospilus orcidia" in r["texto"]:
        fallos += 1
        print("[FAIL] especie repetida en candidatos ->", r["texto"][:140])
    elif "Lamprospilus orcidia, Arumecla galliena" not in r["texto"]:
        fallos += 1
        print("[FAIL] candidatos esperados ausentes ->", r["texto"][:140])
    else:
        print("[PASS] candidatos de foto sin especies repetidas")
    print(f"FOTO DEDUP: {1 - fallos}/1 pasa")
    return fallos


def test_voto_foto():
    """T5: el voto ponderado por similitud agrega especies y supera a la etiqueta top-1."""
    fallos = 0
    from agente.nucleo import especies_por_voto, TEMPERATURA_VOTO_FOTO
    if TEMPERATURA_VOTO_FOTO != 0.01:
        fallos += 1
        print("[FAIL] temperatura de voto ->", TEMPERATURA_VOTO_FOTO)
    # dos referencias de una especie suman peso y superan a la etiqueta top-1 aislada
    vecinos = [("Abaeis arbela", 0.930), ("Lamprospilus orcidia", 0.929),
               ("Lamprospilus orcidia", 0.928)]
    orden = especies_por_voto(vecinos)
    if orden[:2] != ["Lamprospilus orcidia", "Eurema arbela"]:
        fallos += 1
        print("[FAIL] voto agrega especies ->", orden)
    else:
        print("[PASS] dos referencias de una especie superan a la etiqueta top-1")
    if "Eurema arbela" not in orden:
        fallos += 1
        print("[FAIL] canonicalizacion Abaeis arbela -> Eurema arbela ->", orden)
    if especies_por_voto(vecinos) != orden:
        fallos += 1
        print("[FAIL] voto no determinista")
    if especies_por_voto([]) != []:
        fallos += 1
        print("[FAIL] lista vacia ->", especies_por_voto([]))
    # peso exp((s-s0)/T): 0,10 de diferencia da e^-10; la misma especie colapsa
    pesos = especies_por_voto([("Lamprospilus orcidia", 0.90),
                               ("Arumecla galliena", 0.80),
                               ("Arumecla galliena", 0.79)])
    if pesos != ["Lamprospilus orcidia", "Arumecla galliena"]:
        fallos += 1
        print("[FAIL] orden/peso del voto ->", pesos)
    else:
        print("[PASS] peso exp((s-s0)/T) ordena y colapsa la misma especie")
    print(f"VOTO FOTO: {6 - fallos}/6 pasan")
    return fallos


def test_foto_tres_candidatos():
    """T7: recupera k=50 vecinos crudos, vota por especie canonica y muestra maximo 5."""
    fallos = 0
    from PIL import Image
    import agente.vision as vision
    from agente.nucleo import responder_foto, K_RECUPERACION_FOTO, MAX_CANDIDATOS_FOTO
    original = vision.candidatos_por_foto
    recibido = {}
    def falso(img, k=3):
        recibido["k"] = k
        return (None, [
            ("Abaeis arbela", 0.93), ("Eurema arbela", 0.92),
            ("Lamprospilus orcidia", 0.90), ("Arumecla galliena", 0.88),
            ("Siproeta stelenes", 0.85), ("Colobura dirce", 0.80),
            ("Heliconius melpomene", 0.75)])
    vision.candidatos_por_foto = falso
    try:
        r = responder_foto(Image.new("RGB", (10, 10)))
    finally:
        vision.candidatos_por_foto = original
    lista = r.get("texto", "").split("se parecen a su foto: ", 1)[-1].split(". Mi reconocimiento", 1)[0]
    if recibido.get("k") != K_RECUPERACION_FOTO or K_RECUPERACION_FOTO < 10:
        fallos += 1
        print("[FAIL] k de recuperacion ->", recibido)
    if MAX_CANDIDATOS_FOTO != 5:
        fallos += 1
        print("[FAIL] tope de candidatos ->", MAX_CANDIDATOS_FOTO)
    if r["tipo"] != "clave_candidatos":
        fallos += 1
        print("[FAIL] tipo esperado clave_candidatos ->", r["tipo"], r["texto"][:140])
    elif lista != ("Eurema arbela, Lamprospilus orcidia, Arumecla galliena, "
                   "Siproeta stelenes, Colobura dirce"):
        fallos += 1
        print("[FAIL] candidatos exactos ->", repr(lista))
    else:
        print("[PASS] k=50 -> voto por especie -> 5 candidatos unicos canonicos")
    print(f"FOTO TRES CANDIDATOS: {1 - fallos}/1 pasa")
    return fallos


def test_foto_lookalike_cola():
    """El gate lookalike ve las especies unicas recuperadas aunque esten despues del top-3."""
    fallos = 0
    from PIL import Image
    import agente.vision as vision
    from agente.nucleo import responder_foto
    original = vision.candidatos_por_foto
    vision.candidatos_por_foto = lambda img, k=3: (None, [
        ("Lamprospilus orcidia", 0.90), ("Arumecla galliena", 0.88),
        ("Eurema arbela", 0.85), ("Caligo atreus", 0.80), ("Caligo memnon", 0.78)])
    try:
        r = responder_foto(Image.new("RGB", (10, 10)))
    finally:
        vision.candidatos_por_foto = original
    if "género Caligo" not in r["texto"] and "genero Caligo" not in r["texto"]:
        fallos += 1
        print("[FAIL] Caligo fuera del top-3 deberia activar el gate ->", r["texto"][:160])
    elif "no le aseguro la especie" not in r["texto"]:
        fallos += 1
        print("[FAIL] falta la honestidad de genero ->", r["texto"][:160])
    else:
        print("[PASS] gate lookalike ve especies unicas mas alla del top-3")
    print(f"FOTO LOOKALIKE COLA: {1 - fallos}/1 pasa")
    return fallos


def test_foto_lookalike_genero_no_registrado():
    """Un Caligo votado fuera del CSV lookalike antes de los registrados no rompe el gate."""
    fallos = 0
    from PIL import Image
    import agente.vision as vision
    from agente.nucleo import responder_foto
    original = vision.candidatos_por_foto
    vision.candidatos_por_foto = lambda img, k=3: (None, [
        ("Caligo telamonius", 0.90), ("Caligo atreus", 0.88),
        ("Caligo memnon", 0.86), ("Lamprospilus orcidia", 0.80)])
    try:
        r = responder_foto(Image.new("RGB", (10, 10)))
    finally:
        vision.candidatos_por_foto = original
    if "género Caligo" not in r["texto"] and "genero Caligo" not in r["texto"]:
        fallos += 1
        print("[FAIL] Caligo no registrado deberia responder a genero ->", r["texto"][:160])
    elif "no le aseguro la especie" not in r["texto"]:
        fallos += 1
        print("[FAIL] falta la honestidad de genero ->", r["texto"][:160])
    else:
        print("[PASS] genero lookalike con miembro no registrado primero no rompe")
    print(f"FOTO LOOKALIKE GENERO NO REGISTRADO: {1 - fallos}/1 pasa")
    return fallos


def test_foto_subespecies():
    """Un trinomio de subespecie y su binomio de especie son un solo candidato (S12/S6)."""
    fallos = 0
    from PIL import Image
    import agente.vision as vision
    from agente.nucleo import responder_foto
    original = vision.candidatos_por_foto
    vision.candidatos_por_foto = lambda img, k=3: (None, [
        ("Actinote anteas anteas", 0.93), ("Actinote anteas", 0.90),
        ("Abaeis arbela", 0.85), ("Eurema arbela", 0.80),
        ("Lamprospilus orcidia", 0.75)])
    try:
        r = responder_foto(Image.new("RGB", (10, 10)))
    finally:
        vision.candidatos_por_foto = original
    lista = r.get("texto", "").split("se parecen a su foto: ", 1)[-1].split(". Mi reconocimiento", 1)[0]
    if r["tipo"] != "clave_candidatos":
        fallos += 1
        print("[FAIL] tipo esperado clave_candidatos ->", r["tipo"], r["texto"][:140])
    elif lista != "Actinote anteas, Eurema arbela, Lamprospilus orcidia":
        fallos += 1
        print("[FAIL] subespecies colapsadas ->", repr(lista))
    else:
        print("[PASS] trinomio y binomio de la misma especie se deduplican")
    print(f"FOTO SUBESPECIES: {1 - fallos}/1 pasa")
    return fallos


def test_foto_sinonimos():
    """Los nombres de guia no aceptados por el checklist se canonicalizan via equivalencias
    (S6: una sola fuente); asi la respuesta nunca ofrece dos nombres de la misma especie."""
    fallos = 0
    from agente.nucleo import _nombre_checklist
    pares = [("Abaeis arbela", "Eurema arbela"),
             ("Actinote hylonome", "Abananote hylonome"),
             ("Macrosoma lucivittata", "Phellinodes lucivittata"),
             ("Erythia labdacus", "Euselasia labdacus")]
    for guia, checklist in pares:
        got = _nombre_checklist(guia)
        if got != checklist:
            fallos += 1
            print(f"[FAIL] {guia} -> {got!r} (esperado {checklist!r})")
        else:
            print(f"[PASS] {guia} -> {checklist}")
    print(f"FOTO SINONIMOS: {len(pares) - fallos}/{len(pares)} pasan")
    return fallos


if __name__ == "__main__" and True:
    if "integracion" in sys.argv:
        sys.exit(1 if test_integracion() else 0)
    if "fotodedup" in sys.argv:
        sys.exit(1 if test_foto_dedup() else 0)
    if "fototres" in sys.argv:
        sys.exit(1 if test_foto_tres_candidatos() else 0)
    if "lookalikecola" in sys.argv:
        sys.exit(1 if test_foto_lookalike_cola() else 0)
    if "lookalikegenero" in sys.argv:
        sys.exit(1 if test_foto_lookalike_genero_no_registrado() else 0)
    if "fotosubespecie" in sys.argv:
        sys.exit(1 if test_foto_subespecies() else 0)
    if "nomariposa" in sys.argv:
        sys.exit(1 if test_foto_nomariposa_y_lookalike() else 0)
    if "fotosinonimos" in sys.argv:
        sys.exit(1 if test_foto_sinonimos() else 0)
    if "votofoto" in sys.argv:
        sys.exit(1 if test_voto_foto() else 0)
    if "foto" in sys.argv:
        sys.exit(1 if test_foto() else 0)

    if "equiv" in sys.argv:
        sys.exit(1 if test_equivalencias() else 0)
    if "refina" in sys.argv:
        sys.exit(1 if test_refinamientos() else 0)
    sys.exit(main())


def test_contenido_web():
    """La pregunta por el contenido de la web debe responder con la pagina del sitio."""
    fallos = 0
    r = responder("que es la gobernanza del agua que habla la web")
    if r["tipo"] != "informativa" or "Gobernanza" not in r["texto"] or "Fuente" not in r["texto"]:
        fallos += 1
        print("[FAIL] gobernanza del agua ->", r["tipo"], r["texto"][:120])
    else:
        print("[PASS] gobernanza del agua (contenido de la web con fuente)")
    if r["texto"].startswith("#") or "![(" in r["texto"] or "](http" in r["texto"]:
        fallos += 1
        print("[FAIL] sin markdown crudo ->", r["texto"][:120])
    else:
        print("[PASS] sin markdown crudo")
    if "contexto-redabc" in r["texto"] or any("contexto-redabc" in f for f in r["fuentes"]):
        fallos += 1
        print("[FAIL] no cita documentos internos ->", r["fuentes"])
    else:
        print("[PASS] no cita documentos internos")
    if r["fuentes"] and "redabc.org" in r["fuentes"][0]:
        print("[PASS] cita la página pública de redabc.org")
    else:
        fallos += 1
        print("[FAIL] cita pública esperada ->", r["fuentes"])
    r2 = responder("¿Quién ganó el partido de ayer?")
    if r2["tipo"] != "derivacion":
        fallos += 1
        print("[FAIL] fuera de tema sigue derivando ->", r2["tipo"])
    else:
        print("[PASS] fuera de tema sigue derivando")
    print(f"CONTENIDO WEB: {2 - fallos}/2 pasan")
    return fallos


def test_equivalencias():
    """Las fotos de taxones enlazados por equivalencia muestran el nombre del checklist (S7)."""
    fallos = 0
    from agente.nucleo import _nombre_checklist
    casos = [("Quadrus calavius", "Ouleus calavius"), ("Mnasicles remella", "Mnasicles remella")]
    for guia, esperado in casos:
        r = _nombre_checklist(guia)
        if r != esperado:
            fallos += 1
            print(f"[FAIL] {guia} -> {r} (esperado {esperado})")
        else:
            print(f"[PASS] {guia} -> {r}")
    print(f"EQUIVALENCIAS: {2 - fallos}/2 pasan")
    return fallos


def test_refinamientos():
    """Casos de la prueba de campo: sin cortes a mitad de palabra, 'similares' no es el conteo."""
    fallos = 0
    r = responder("que es bioeconomia")
    cuerpo = r["texto"].split("(Fuente:")[0].strip()
    if cuerpo and cuerpo[-1] not in ".!?":
        fallos += 1
        print("[FAIL] respuesta termina en oracion completa ->", cuerpo[-60:])
    else:
        print("[PASS] respuesta termina en oracion completa")
    r2 = responder("cuantas son similares entre si")
    if r2["texto"] == responder("cuantas mariposas hay en colombia")["texto"]:
        fallos += 1
        print("[FAIL] 'similares' no debe responder el conteo de especies")
    else:
        print("[PASS] 'cuantas son similares' no responde el conteo")
    if "no inventar una cifra" not in r2["texto"]:
        fallos += 1
        print("[FAIL] honestidad sobre la cifra ->", r2["texto"][:120])
    else:
        print("[PASS] honesto sobre la cifra inexistente")
    print(f"REFINAMIENTOS: {3 - fallos}/3 pasan")
    return fallos


def test_foto():
    fallos = 0
    from agente.nucleo import responder_foto
    r = responder_foto(b"fake")
    if r["tipo"] not in ("abstencion", "clave_candidatos"):
        fallos += 1
        print("[FAIL] foto responde honestamente ->", r["tipo"], r["texto"][:100])
    else:
        print("[PASS] foto responde honestamente (" + r["tipo"] + ")")
    if any(ord(c) > 0x2100 for c in r["texto"]):
        fallos += 1
        print("[FAIL] foto sin emojis")
    else:
        print("[PASS] foto sin emojis")
    print(f"FOTO: {2 - fallos}/2 pasan")
    return fallos
