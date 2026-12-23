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
REGIONES_GBIF = DATA / "regionales_gbif.csv"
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
    # T11: departamentos restantes (ocurrencias GBIF, y variantes de texto)
    "arauca": "Arauca", "bolivar": "Bolívar", "casanare": "Casanare",
    "cordoba": "Córdoba", "la guajira": "La Guajira", "guajira": "La Guajira",
    "narino": "Nariño", "norte de santander": "Norte de Santander",
    "tolima": "Tolima", "bogota": "Bogotá",
    "san andres y providencia": "San Andrés y Providencia",
    "archipielago de san andres": "San Andrés y Providencia",
    "san andres, providencia y santa catalina": "San Andrés y Providencia",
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
                    self._registrar(r)
        # T11: GBIF occurrence evidence (department presence + count) loaded as a second
        # regional source; checklist filter is identical, rows never answer out of checklist.
        if REGIONES_GBIF.exists():
            with open(REGIONES_GBIF, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    self._registrar({
                        "taxon": r.get("taxon", ""),
                        "region": r.get("region", ""),
                        "familia": "",
                        "hospedera": "",
                        "habitat": "",
                        "altitud_m": "",
                        "temporada": "",
                        "descripcion": "",
                        "fuente": r.get("fuente", ""),
                        "archivo": r.get("archivo", ""),
                        "pagina_pdf": "",
                        "registros": r.get("registros", ""),
                    })

    def _registrar(self, r):
        clave = norm(" ".join((r.get("taxon") or "").split()[:2]))
        if clave not in self.claves:
            return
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