"""Facade: the one entry point the widget and the training harness call."""
import math
import re
from pathlib import Path

from .respuesta import Compositor
from .clave import ClaveGuiada

_compositor = None
_claves = {}
INICIAR_CLAVE = re.compile(r"(identific\w*\w*.*mariposa|mariposa.*identific\w*|no s[eé] qu[eé] mariposa|"
                           r"ayuda a identificar una mariposa|reconocer una mariposa|identificarla)",
                           re.UNICODE)


def _get():
    global _compositor
    if _compositor is None:
        _compositor = Compositor()
    return _compositor


def iniciar_clave(sesion: str = "default") -> dict:
    _claves[sesion] = ClaveGuiada()
    return _claves[sesion].iniciar()


def _tasa_texto():
    try:
        from .vision import tasa_declarada
        tasa = tasa_declarada()
    except ImportError:
        tasa = None
    if tasa is None:
        return "Mi reconocimiento por foto acierta pocas veces a la primera"
    de_diez = max(1, round(tasa * 10))
    return f"Mi reconocimiento por foto acierta {de_diez} de cada 10 veces a la primera"



K_RECUPERACION_FOTO = 50  # raw neighbours retrieved for the weighted species vote (T5)
MAX_CANDIDATOS_FOTO = 5   # unique species offered to the user (T7: cap 3 -> 5)
TEMPERATURA_VOTO_FOTO = 0.01  # soft-vote temperature: weight exp((s - s_top) / T)


CANDIDATOS_FOTO = ("Estas son las especies de mi material que más se parecen a su foto: {candidatos}. "
                   + _tasa_texto() + ", así que tómelo como una pista y no como una "
                   "confirmación. Para confirmar, dígame la planta que había cerca o la región "
                   "donde la vio, o digame \"quiero identificar una mariposa\" y le hago unas "
                   "preguntas. Las fotos de referencia son de la foto-guía de mariposas de "
                   "Colombia (2024).")

GENERO_LOOKALIKE = ("Su foto cae dentro del género {genero}, un grupo de especies muy parecidas "
                    "entre sí: {miembros}. Para separarlas, el corpus da este carácter: {personaje}. "
                    "Sin confirmar ese carácter, no le aseguro la especie. Dígame si reconoce ese "
                    "detalle o la planta que había cerca, y la llegada es por la clave guiada. "
                    "Las referencias son la foto-guía de mariposas de Colombia (2024) y las fichas de RedABC.")

NO_MARIPOSA = ("Esto no parece una mariposa diurna: por su forma, la foto corresponde a {frase}. "
               "Mi reconocimiento cubre las mariposas registradas para Colombia; si tiene una foto "
               "de una mariposa, con gusto la reviso.")

FRASES_NO_MARIPOSA = {
    "hormiga": "una hormiga (Hymenoptera: cintura fina y antenas acodadas)",
    "polilla": "una polilla (antenas plumosas y cuerpo robusto; cubro mariposas diurnas)",
    "oruga": "una oruga (estado larval)",
    "otro_insecto": "otro insecto",
    "no_organismo": "un objeto o paisaje",
}

_lookalike_cache = None


def _lookalike():
    """Grupos lookalike del banco: canon(binomial) -> (grupo, personaje, fuente)."""
    global _lookalike_cache
    if _lookalike_cache is None:
        _lookalike_cache = {}
        try:
            import csv
            ruta = Path(__file__).resolve().parents[2] / "agente-datos" / "data" / "caracteres_lookalike.csv"
            with open(ruta, encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    especie = (row.get("especie") or "").strip()
                    grupo = (row.get("grupo") or "").strip()
                    if not especie or not grupo or especie.startswith("<"):
                        continue
                    binomio = " ".join(especie.split()[:2]).lower()
                    _lookalike_cache[binomio] = (grupo,
                                                 (row.get("personaje_clave_con_fuente") or "")[:60],
                                                 row.get("fuente") or "")
        except OSError:
            _lookalike_cache = {}
    return _lookalike_cache


COMBINADO_FOTO = ("Combinando su foto con lo que me contó, el candidato más fuerte es "
                  "{taxon}: {razon}. Para confirmarlo del todo, dígame en qué región estaba y si "
                  "reconoce la planta. Las referencias son la foto-guía de mariposas de Colombia "
                  "(2024), los catálogos regionales del corpus, las ocurrencias de GBIF.org en "
                  "Colombia y las fichas de RedABC.")

SIN_FOTO = ("Con esa foto no puedo darle candidatos confiables. Si me describe el color, el "
            "tamaño, la región y la planta que había cerca, puedo darle los candidatos del "
            "catálogo, o digame \"quiero identificar una mariposa\" y le hago unas preguntas.")


_equiv_cache = None
_aceptado_por_num = None


def _nombre_checklist(label):
    """Guide tile label -> checklist accepted name when linked by a confirmed equivalence (S7)."""
    global _equiv_cache, _aceptado_por_num
    if _equiv_cache is None:
        _equiv_cache = {}
        try:
            import csv
            ruta = Path(__file__).resolve().parents[2] / "agente-datos" / "data" / "fotoguia_indice.csv"
            with open(ruta, encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("nivel") == "via_equivalencia" and row.get("checklist_numero"):
                        clave = " ".join(row["taxon"].split()[:2]).lower()
                        _equiv_cache[clave] = row["checklist_numero"]
        except OSError:
            _equiv_cache = {}
    binomio = " ".join(label.split()[:2]).lower()
    numero = _equiv_cache.get(binomio)
    if numero and _get().tax:
        # nombre aceptado del checklist para ese numero (indice memoizado)
        if _aceptado_por_num is None:
            _aceptado_por_num = {}
            try:
                import csv as _csv
                ruta_cl = Path(__file__).resolve().parents[2] / "agente-datos" / "data" / "checklist_2021.csv"
                with open(ruta_cl, encoding="utf-8") as fh:
                    for row in _csv.DictReader(fh):
                        if row["seccion"] == "especies" and row.get("numero"):
                            _aceptado_por_num[row["numero"]] = " ".join(
                                row["taxon_autor_anio"].split()[:2])
            except OSError:
                _aceptado_por_num = {}
        return _aceptado_por_num.get(numero, label)
    return label


def especies_por_voto(vecinos, temperatura=TEMPERATURA_VOTO_FOTO):
    """T5: canonical unique species ranked by soft-voting over raw neighbours.

    Weight exp((s - s_top) / temperatura); species canonicalized with
    _nombre_checklist + species binomial; sibling references sum; ties keep
    insertion order (first raw-neighbour appearance).
    """
    if not vecinos:
        return []
    s0 = float(vecinos[0][1])
    votos = {}
    for etiqueta, sim in vecinos:
        especie = " ".join(_nombre_checklist(etiqueta).split()[:2])
        peso = math.exp((float(sim) - s0) / temperatura)
        votos[especie] = votos.get(especie, 0.0) + peso
    return [e for e, _ in sorted(votos.items(), key=lambda kv: -kv[1])]


def responder_foto(ruta_o_bytes, sesion: str = "default", pista: str = "") -> dict:
    """Photo route (S3c): local CLIP neighbours over labeled tiles -> candidates.

    If the user also describes something (host plant, region), the photo candidates are crossed
    with the descriptor rules: the intersection is a stronger candidate and is stated as such.
    Honest by design: the measured hit rate is always declared and no top-1 is ever a fact.
    """
    try:
        from .vision import candidatos_por_foto
        from .descriptores import candidatos_por_descripcion
    except ImportError:
        return {"texto": SIN_FOTO + " (El reconocimiento por foto no está disponible en este "
                                  "entorno.)", "fuentes": [], "tipo": "abstencion"}
    imagen = ruta_o_bytes
    if isinstance(ruta_o_bytes, (bytes, bytearray)):
        import io
        from PIL import Image
        try:
            imagen = Image.open(io.BytesIO(ruta_o_bytes))
        except Exception:
            return {"texto": SIN_FOTO, "fuentes": [], "tipo": "abstencion"}
    _, vecinos = candidatos_por_foto(imagen, k=K_RECUPERACION_FOTO)
    if not vecinos:
        return {"texto": SIN_FOTO, "fuentes": [], "tipo": "abstencion"}
    # gate de contenido (banco F-09) — DESACTIVADO tras calibracion 2026-12-16:
    # la similitud imagen-vs-prompt NO separa mariposas reales de no-mariposas con margen
    # suficiente (tiles reales: Caligo->"polilla" 0,024, Colobura->"oruga" 0,010; oruga real
    # 0,030; solapamiento 0,006). Activarlo producia abstenciones FALSAS sobre mariposas
    # reales (F-04/05/07 del banco), que le cuestan mas al usuario que proponer candidatos
    # ante un organismo no-mariposa. El encuadre honesto (candidatos + tasa declarada +
    # "pista, no confirmacion") cubre el caso sin rechazar fotos validas. Medicion:
    # modelos/metricas_gate_calibracion.log. Queda como limitacion documentada del banco F.
    # T5: k=50 raw neighbours -> canonical species ranked by similarity-weighted vote
    nombres_foto = especies_por_voto(vecinos)
    if pista and pista.strip():
        binomios = lambda n: " ".join(n.lower().split()[:2])
        foto_b = {binomios(n) for n in nombres_foto}
        desc = candidatos_por_descripcion(pista)
        desc_b = {binomios(t) for (t, _r, _f) in desc}
        try:
            from .regiones import Regional, region_de_texto
            region = region_de_texto(pista)
            reg_b = ({binomios(t) for t in Regional().taxones_de_region(region)}
                     if region else set())
        except ImportError:
            region, reg_b = None, set()
        tres = foto_b & desc_b & reg_b
        dos = (foto_b & desc_b) | (foto_b & reg_b) | (desc_b & reg_b)
        if tres or dos:
            ganadores = tres or dos
            # desempate por el orden de la foto (similitud), no alfabetico
            ganadores = [b for b in (binomios(n) for n in nombres_foto) if b in ganadores]
            senales = []
            if foto_b:
                senales.append("su foto")
            if desc:
                senales.append("lo que me contó")
            if region:
                senales.append(f"el registro en {region}")
            taxon = ganadores[0]
            return {"texto": COMBINADO_FOTO.format(taxon=taxon.capitalize(),
                                                  razon="coinciden " + ", ".join(senales)),
                    "fuentes": ["Foto-guía de Mariposas de Colombia (Garwood & Jaramillo, 2024)",
                                "catálogos regionales del corpus, ocurrencias de GBIF.org en "
                                "Colombia y fichas de RedABC"],
                    "tipo": "informativa"}
    # especies_por_voto already returns canonical unique species (no repeat subspecies
    # or two guide names mapping to the same checklist binomial), ordered by vote
    # el gate lookalike ve todas las especies unicas votadas (k=50); el tope de
    # MAX_CANDIDATOS_FOTO se aplica solo al mostrar candidatos para no esconder
    # evidencia de genero # T3a
    # fallback a genero en grupos lookalike registrados (banco F-05): si entre los candidatos
    # hay 2+ especies del mismo grupo parecido y el corpus no separa, se responde al genero
    # con el caracter diagnostico citado (S6) en vez de ofrecer especies sin sustento
    grupos = _lookalike()
    conteo_grupo = {}
    for n in nombres_foto:
        binomio = " ".join(n.split()[:2]).lower()
        if binomio in grupos:
            g = grupos[binomio][0]
            conteo_grupo.setdefault(g, []).append(n)
    for grupo, miembros in conteo_grupo.items():
        genero_g = grupo.lower()
        mismos = [m for m in nombres_foto if m.split()[0].lower() == genero_g]
        registrados = {" ".join(m.split()[:2]).lower() for m in miembros}
        if len(registrados) < 2 and len(mismos) < 2:
            continue
        lista = mismos if len(mismos) >= 2 else miembros
        # el caracter/fuente sale de una especie registrada del grupo: puede haber
        # miembros del genero votados que no estan en el CSV lookalike
        top = next((m for m in lista if " ".join(m.split()[:2]).lower() in grupos),
                   miembros[0])
        _g, personaje, fuente = grupos[" ".join(top.split()[:2]).lower()]
        # el fallback a genero solo cuando el corpus NO registra un caracter separador
        # usable (personaje vacio o codigo de banco como "HN-PE"); si el caracter existe
        # (p. ej. altitud en Morpho), los candidatos con confirmacion son la respuesta
        import re as _re
        sin_caracter = (not personaje.strip()
                        or bool(_re.fullmatch(r"[A-Z]{2,3}(-[A-Z]{2,3})*", personaje.strip())))
        if sin_caracter:
            return {"texto": GENERO_LOOKALIKE.format(
                        genero=grupo,
                        miembros=", ".join(sorted({" ".join(m.split()[:2]).capitalize() for m in lista})[:MAX_CANDIDATOS_FOTO]),
                        personaje="revision por un especialista: el corpus no registra aun el caracter que separa estas especies",
                        fuente=fuente),
                    "fuentes": ["Foto-guía de Mariposas de Colombia (Garwood & Jaramillo, 2024)",
                                "fichas de RedABC"],
                    "tipo": "clave_candidatos"}
    # tope de MAX_CANDIDATOS_FOTO especies unicas mostradas (el voto sobre k=50 ya dejo
    # la lista canonica y unica; medido T5: voto ponderado T=0.01; T7: hasta 5)
    candidatos = ", ".join(nombres_foto[:MAX_CANDIDATOS_FOTO])
    return {"texto": CANDIDATOS_FOTO.format(candidatos=candidatos),
            "fuentes": ["Foto-guía de Mariposas de Colombia (Garwood & Jaramillo, 2024)"],
            "tipo": "clave_candidatos"}


def responder(pregunta: str, sesion: str = "default") -> dict:
    """Returns {"texto": str, "fuentes": list[str], "tipo": str}.

    If an identification key is open for this session, the answer continues the key.
    """
    if sesion in _claves:
        r = _claves[sesion].responder(pregunta)
        if r["tipo"] in ("clave_candidatos", "clave_sin_candidatos"):
            _claves.pop(sesion, None)
        return r
    if INICIAR_CLAVE.search((pregunta or "").lower()):
        return iniciar_clave(sesion)
    return _get().responder(pregunta)