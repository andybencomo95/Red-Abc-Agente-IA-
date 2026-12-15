"""Descriptor rules: description -> candidate species, built only from corpus files (S6).

Sources: the RedABC fichas (host plants, parsed by hospederas.py) and caracteres_lookalike.csv
(diagnostic characters extracted from the corpus field guides and papers).
"""
import csv
import re
from pathlib import Path

from .taxonomia import norm, nombre_cientifico_de
from .hospederas import cargar_hospederas

DATA = Path(__file__).resolve().parents[2] / "agente-datos" / "data"
CARACTERES = DATA / "caracteres_lookalike.csv"


GENERICOS = {"especies", "especie", "genero", "género", "familia", "plantas", "planta",
             "hospedera", "hospederas", "spp"}


def _reglas_hospederas():
    reglas = []
    for especie, datos in cargar_hospederas().items():
        plantas = [p.strip() for p in re.split(r",| y ", datos["planta"]) if p.strip()]
        for planta in plantas:
            tokens = [t for t in re.findall(r"[A-Za-záéíóú]+", planta)
                      if len(t) >= 5 and t.lower() not in GENERICOS]
            for tok in tokens:
                reglas.append({
                    "patron": re.compile(rf"\b{re.escape(norm(tok))}\b", re.UNICODE),
                    "taxon": especie,
                    "Confianza": "alta",
                    "fuente": datos["cita"],
                    "razon": f"la ficha de RedABC indica como planta hospedera {datos['planta']}",
                })
        if datos["familia_planta"]:
            fam = datos["familia_planta"]
            reglas.append({
                "patron": re.compile(rf"\b{re.escape(norm(fam))}\b", re.UNICODE),
                "taxon": especie,
                "Confianza": "alta",
                "fuente": datos["cita"],
                "razon": f"la ficha de RedABC indica hospederas de la familia {fam}",
            })
    return reglas


def _reglas_caracteres():
    reglas = []
    if not CARACTERES.exists():
        return reglas
    with open(CARACTERES, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            personaje = row.get("personaje_clave_con_fuente") or ""
            m = re.search(r"por encima de los ([\d.]+) m", personaje)
            if m:
                nombre = nombre_cientifico_de(row.get("especie") or "")
                if nombre:
                    reglas.append({
                        "patron": re.compile(r"\b(2[.,]?[05]00|3[.,]?000|altitud|altura|metros)\b", re.UNICODE),
                        "taxon": norm(nombre),
                        "Confianza": "alta",
                        "fuente": row["fuente"],
                        "razon": "la literatura del corpus la registra por encima de los 2.000 m",
                    })
    return reglas


def reglas():
    reglas = _reglas_caracteres() + _reglas_hospederas()
    return reglas


def candidatos_por_descripcion(pregunta):
    """Descriptor rules that fire for this question -> [(taxon_key, razon, fuente)]."""
    q = norm(pregunta)
    vistos, salida = set(), []
    for regla in reglas():
        if regla["patron"].search(q) and regla["taxon"] not in vistos:
            vistos.add(regla["taxon"])
            salida.append((regla["taxon"], regla["razon"], regla["fuente"]))
    return salida