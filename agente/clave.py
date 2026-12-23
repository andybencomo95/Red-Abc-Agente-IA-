"""Guided identification key (S3b): descriptor questions -> candidate list + confidence.

Honesty rules (S5/S6): a descriptor the corpus does not carry (color, size, altitude for most
groups) is declared as missing instead of guessed. The key only filters on evidence the corpus
actually holds: presence in Colombia, host plant (RedABC fichas), family, genus, endemism.
"""
import re

from .taxonomia import Taxonomia, norm
from .hospederas import cargar_hospederas

PREGUNTAS = {
    "familia": "¿Le suena la familia o el grupo, por ejemplo Ninfálidos o Hespéridos?",
    "genero": "¿Le suena el género, por ejemplo Morpho o Caligo?",
    "region": "¿En qué departamento o región de Colombia la vio?",
    "planta": "¿Sabe qué planta había cerca o de qué se alimentaba la oruga?",
    "endemica": "¿Le dijeron que era una especie endémica, es decir que solo se encuentra en Colombia?",
}
# Nota: el rango del checklist usa tramos ("HN-PE", "MX-AR") y no confirma presencia por
# departamento; la region se pregunta con la evidencia de los catalogos regionales del corpus
# y, desde T11, de las ocurrencias de GBIF.org en Colombia (cualquier departamento en ALIAS).


class ClaveGuiada:
    def __init__(self, tax: Taxonomia | None = None):
        from .regiones import Regional, region_de_texto
        self.tax = tax or Taxonomia()
        self.regional = Regional()
        self._region_de_texto = region_de_texto
        self.estado = {"planta": None, "familia": None, "genero": None, "endemica": None,
                       "region": None, "preguntadas": []}
        self._hospederas = cargar_hospederas()

    # -- question flow --------------------------------------------------------
    def siguiente_pregunta(self):
        for clave in ("familia", "genero", "region", "planta", "endemica"):
            if self.estado[clave] is None:
                self.estado["preguntadas"].append(clave)
                return PREGUNTAS[clave]
        return None

    def _aplicar_respuesta(self, respuesta):
        r = norm(respuesta)
        pendiente = self.siguiente_pregunta()
        if pendiente == PREGUNTAS["familia"]:
            for fam in sorted({d["family"] for d in self.tax.por_nombre.values()}, key=len, reverse=True):
                if norm(fam) in r or norm(fam).replace("idae", "") in r:
                    self.estado["familia"] = fam
                    return
            self.estado["familia"] = "desconocida"
        elif pendiente == PREGUNTAS["genero"]:
            genero, _ = self.tax.especies_de_genero(r)
            self.estado["genero"] = genero if genero else "desconocido"
        elif pendiente == PREGUNTAS["planta"]:
            for especie, datos in self._hospederas.items():
                if especie not in self.tax.por_nombre:
                    continue  # the ficha names a species the 2021 checklist does not register
                planta = norm(datos["planta"])
                fam = norm(datos["familia_planta"])
                if any(p and p in r for p in planta.split()) or (fam and fam in r):
                    self.estado["planta"] = especie
                    return
            self.estado["planta"] = "desconocida"
        elif pendiente == PREGUNTAS["region"]:
            self.estado["region"] = self._region_de_texto(r) or "desconocida"
        elif pendiente == PREGUNTAS["endemica"]:
            if re.search(r"\b(si|claro|efectivamente)\b", r):
                self.estado["endemica"] = True
            elif re.search(r"\b(no|nunca|jam[aá]s)\b", r):
                self.estado["endemica"] = False
            else:
                self.estado["endemica"] = "desconocida"

    def candidatos(self):
        cands = []
        region_ok = None
        if self.estado["region"] and self.estado["region"] != "desconocida":
            region_ok = self.regional.taxones_de_region(self.estado["region"])
        for key, dato in self.tax.por_nombre.items():
            if self.estado["planta"] and self.estado["planta"] != "desconocida":
                if key != self.estado["planta"]:
                    continue
            if self.estado["familia"] and self.estado["familia"] != "desconocida":
                if dato["family"] != self.estado["familia"]:
                    continue
            if self.estado["genero"] and self.estado["genero"] != "desconocido":
                if key.split()[0] != self.estado["genero"]:
                    continue
            if region_ok is not None and key not in region_ok:
                continue
            if self.estado["endemica"] is True and not dato["endemica"]:
                continue
            if self.estado["endemica"] is False and dato["endemica"]:
                continue
            cands.append(dato)
        return cands

    def responder(self, entrada):
        """One turn of the key: apply the answer, then either ask the next question or close."""
        self._aplicar_respuesta(entrada)
        cands = self.candidatos()
        pregunta = self.siguiente_pregunta()
        if pregunta and len(cands) > 5:
            return {"texto": f"Gracias. {pregunta}", "tipo": "clave_pregunta", "candidatos": []}
        if not cands:
            return {"texto": "Con esos datos no queda ninguna especie del catálogo. Le pido que "
                             "revisemos una respuesta, o que me acompañe con una foto para "
                             "ayudarle mejor.", "tipo": "clave_sin_candidatos", "candidatos": []}
        plazo = 5
        lista = ", ".join(d["taxon"] for d in cands[:plazo])
        extra = f" y {len(cands) - plazo} candidatos más" if len(cands) > plazo else ""
        confianza = ("alta" if len(cands) <= 2 else
                     "media" if len(cands) <= 10 else "baja, hay demasiados parecidos")
        regional = ""
        if self.estado["region"] and self.estado["region"] != "desconocida":
            regional = (" Evidencia regional: catálogos regionales del corpus y ocurrencias "
                        "de GBIF.org en Colombia.")
        return {"texto": (f"Con lo que me contó, los candidatos del catálogo son: {lista}{extra}. "
                          f"Mi confianza es {confianza}. Para confirmar, la mejor evidencia es una "
                          f"foto clara de las alas abiertas, de día y con algo que dé escala. "
                          f"(Fuente: Lista de chequeo de Mariposas de Colombia (2021).){regional}"),
                "tipo": "clave_candidatos", "candidatos": [d["taxon"] for d in cands]}

    def iniciar(self):
        return {"texto": ("Identificación por clave. Le haré unas preguntas cortas y al final le "
                          "daré los candidatos del catálogo con mi nivel de confianza. "
                          + PREGUNTAS["familia"]),
                "tipo": "clave_pregunta", "candidatos": []}