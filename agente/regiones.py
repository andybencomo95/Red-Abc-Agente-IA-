"""Regional evidence: species -> department-level characters from the regional catalogs (S6).

Only taxa present in the 2021 checklist are kept, so the agent never answers with a name that is
not registered; regional rows for unregistered names are dropped here, not at answer time.
"""
import csv
import re
import unicodedata
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "agente-datos" / "data"
REGIONES = DATA / "caracteres_regionales.csv"
CHECKLIST = DATA / "checklist_2021.csv"

ALIAS = {
    "bucaramanga": "Santander", "santander": "Santander",
    "sincelejo": "Sucre", "sucre": "Sucre",
    "valledupar": "Cesar", "cesar": "Cesar",
    "barranquilla": "Atlántico", "atlantico": "Atlántico",
    "medellin": "Antioquia", "antioquia": "Antioquia",
    "cali": "Valle del Cauca", "yumbo": "Valle del Cauca", "buga": "Valle del Cauca",
    "valle del cauca": "Valle del Cauca",
    "tunja": "Boyacá", "duitama": "Boyacá", "sogamoso": "Boyacá", "boyaca": "Boyacá",
    "cordillera central": "Cordillera Central", "eje cafetero": "Cordillera Central",
    # T9: departamentos con evidencia extraida de las guias nacionales
    "amazonas": "Amazonas", "caldas": "Caldas", "caqueta": "Caquetá",
    "cauca": "Cauca", "choco": "Chocó", "cundinamarca": "Cundinamarca",
    "guainia": "Guainía", "guaviare": "Guaviare", "huila": "Huila",
    "magdalena": "Magdalena", "meta": "Meta", "putumayo": "Putumayo",
    "quindio": "Quindío", "risaralda": "Risaralda", "vaupes": "Vaupés",
    "vichada": "Vichada",
}


def norm(texto):
    s = unicodedata.normalize("NFD", texto.lower())
    return " ".join("".join(c for c in s if unicodedata.category(c) != "Mn").split())


def region_de_texto(texto):
    """Department/region named in free text, if any.

    T8: aliases match as whole words only, so "calidad" no longer resolves to Cali,
    "procesar" to Cesar, or "bugambilia" to Buga.
    """
    t = norm(texto)
    for alias, region in sorted(ALIAS.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", t):
            return region
    return None


class Regional:
    def __init__(self):
        self.claves = set()
        with open(CHECKLIST, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["seccion"] in ("especies", "subespecies"):
                    toks = r["taxon_autor_anio"].split()
                    if len(toks) >= 2:
                        self.claves.add(norm(" ".join(toks[:2])))
        self.por_taxon = {}
        self.por_region = {}
        if REGIONES.exists():
            with open(REGIONES, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    clave = norm(" ".join(r["taxon"].split()[:2]))
                    if clave not in self.claves:
                        continue
                    self.por_taxon.setdefault(clave, []).append(r)
                    self.por_region.setdefault(r["region"], set()).add(clave)

    def taxones_de_region(self, region):
        """Taxa recorded in that region, plus nationally recorded ones (they are not excluded)."""
        regionales = self.por_region.get(region, set())
        nacionales = self.por_region.get("Colombia", set())
        return regionales | nacionales

    def personajes(self, taxon):
        """Characters (habitat, host plant, altitude) with their sources, for this taxon."""
        clave = norm(" ".join(taxon.split()[:2]))
        salida = []
        for r in self.por_taxon.get(clave, []):
            if r["habitat"] or r["hospedera"] or r["altitud_m"]:
                salida.append(r)
        return salida