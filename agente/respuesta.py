"""Compositor: identification-only agent (familia, tipo, especie) per the company's scope change.

Routes: name -> classification (S3a); guided key (S3b); descriptors; everything outside
identification gets the single scope message. No personality, no greetings, no general Q&A.
Rules kept from the spec: citations next to claims (S6), no emojis (S1), Spanish (S12),
official channels in the scope message (S14).
"""
import re

from .taxonomia import Taxonomia, norm
from .descriptores import candidatos_por_descripcion

CANALES = ("Puede escribirnos por WhatsApp al 3138367385, al correo "
           "centro.desarrollo.tecnologico.zizua@redabc.org o llamar al 607 6839843.")

ALCANCE = ("Este agente solo identifica mariposas: le dice la familia, el tipo (subfamilia y "
           "tribu) y la especie registradas en Colombia. Puede escribir el nombre de una "
           "mariposa, subir una foto, o pedir la clave de identificación diciendo "
           "\"quiero identificar una mariposa\". " + CANALES)

SIN_SOPORTE = ("Esa información no está en el corpus ni en la web de RedABC que yo manejo. "
               "Prefiero decirlo antes que inventar una respuesta. " + CANALES)

ACLARACION = ("Para identificarla necesito más datos: una foto clara de las alas abiertas, o "
              "color, tamaño, planta hospedera y región. " + CANALES)

NO_ES_MARIPOSA = ("Eso no es una mariposa diurna: es {}. Mi catálogo clasifica mariposas "
                  "diurnas (Lepidoptera: Rhopalocera) registradas en Colombia. " + CANALES)

POLILLA = ("Eso es una polilla, no una mariposa diurna: las polillas son en su mayoría "
           "nocturnas y las antenas son distintas. Mi catálogo clasifica mariposas diurnas. "
           + CANALES)

FACETA_HOSPEDERA = re.compile(r"hospedera|come|alimenta|oruga|planta", re.UNICODE)

TRANSACCIONAL = re.compile(
    r"\b(inscrib|comprar|compra|vender|venta|precio|cuesta|cuestan|cotiz|pagar|pago|envio|enviar|"
    r"reservar|reserva|pedido|factura)\w*", re.UNICODE)

GENERO_PREG = re.compile(r"especies del g[eé]nero|g[eé]nero \b", re.UNICODE)


def normalizar(text):
    return norm(text)


class Compositor:
    def __init__(self):
        self.tax = Taxonomia()

    # -- builders -------------------------------------------------------------
    def _clasificacion(self, dato):
        partes = [f"{dato['taxon']} es una mariposa registrada en Colombia."]
        linaje = " · ".join(x for x in (dato["family"], dato["subfamily"], dato["tribe"]) if x and x != "Sin")
        if linaje:
            partes.append(f"Su clasificación es: familia {dato['family']}, tipo {dato['subfamily']} "
                          f"({dato['tribe']}).")
        if dato["rango"]:
            partes.append(f"Rango registrado: {dato['rango']}.")
        if dato["endemica"]:
            partes.append("Está marcada como endémica de Colombia.")
        return " ".join(partes) + f" (Fuente: {dato['cita']}.)"

    def _genero(self, pregunta):
        genero, especies = self.tax.especies_de_genero(pregunta)
        if not especies:
            return None
        lista = ", ".join(especies[:12])
        mas = f" y {len(especies) - 12} especies más" if len(especies) > 12 else ""
        return (f"El género {genero} tiene {len(especies)} especies registradas en Colombia: "
                f"{lista}{mas}. (Fuente: Lista de chequeo de Mariposas de Colombia (2021).)")

    # -- public API -----------------------------------------------------------
    def responder(self, pregunta):
        pregunta = (pregunta or "").strip()
        tipo = "informativa"
        if not pregunta:
            return {"texto": ALCANCE, "fuentes": [], "tipo": "aclaracion"}
        if TRANSACCIONAL.search(normalizar(pregunta)):
            return {"texto": ALCANCE, "fuentes": [], "tipo": "derivacion"}
        q = normalizar(pregunta)
        m_animal = re.search(r"\b(hormiga|abeja|escarabajo|mosca|mosco|araña)\w*", q)
        if m_animal:
            return {"texto": NO_ES_MARIPOSA.format(m_animal.group(1)), "fuentes": [],
                    "tipo": "abstencion"}
        if re.search(r"\bpolilla\b|\bpolillas\b", q):
            return {"texto": POLILLA, "fuentes": [], "tipo": "abstencion"}
        if re.search(r"\b(borrosa|movida|mal tomada|desde lejos|no se ve|no se distingue|oscura)\b", q):
            return {"texto": ACLARACION, "fuentes": [], "tipo": "aclaracion"}
        dato = self.tax.clasificar(pregunta)
        if dato:
            return {"texto": self._clasificacion(dato), "fuentes": [dato["cita"]], "tipo": tipo}
        cercano = self.tax.cercano(pregunta)
        if cercano:
            return {"texto": (f"No encuentro ese nombre exacto en el catálogo. ¿Quiso decir "
                              f"{self.tax.por_nombre[cercano]['taxon']}? Confírmelo y le doy la "
                              f"clasificación completa. (Fuente: "
                              f"{self.tax.por_nombre[cercano]['cita']}.)"),
                    "fuentes": [self.tax.por_nombre[cercano]["cita"]], "tipo": "aclaracion"}
        # genero por nombre explicito o coloquial (identificar al nivel de genero es valido)
        genero_preg = self.tax.genero_de_pregunta(pregunta)
        if genero_preg:
            especies = sorted(self.tax.por_genero.get(genero_preg, []))
            if especies:
                lista = ", ".join(especies[:12])
                mas = f" y {len(especies) - 12} especies más" if len(especies) > 12 else ""
                if len(especies) == 1:
                    return {"texto": (f"{especies[0]} es la única especie del género {genero_preg} "
                                      f"registrada en Colombia. (Fuente: Lista de chequeo de "
                                      f"Mariposas de Colombia (2021).)"),
                            "fuentes": ["Lista de chequeo de Mariposas de Colombia (2021)"],
                            "tipo": tipo}
                return {"texto": (f"Pertenece al género {genero_preg}, con {len(especies)} especies "
                                  f"registradas en Colombia: {lista}{mas}. Para llegar a la especie "
                                  f"exacta hace falta un carácter que el corpus tenga (planta "
                                  f"hospedera, región) o una foto clara. (Fuente: Lista de chequeo "
                                  f"de Mariposas de Colombia (2021).)"),
                        "fuentes": ["Lista de chequeo de Mariposas de Colombia (2021)"], "tipo": tipo}
        # identificacion por descripcion: color/planta/altitud -> candidatos (S3b)
        por_desc = [(t, r, f) for (t, r, f) in candidatos_por_descripcion(pregunta)
                    if t in self.tax.por_nombre]
        if por_desc:
            taxones = [self.tax.por_nombre[t]["taxon"] for t, _, _ in por_desc[:3]]
            razones = sorted({r for _, r, _ in por_desc[:3]})
            fuente = por_desc[0][2]
            return {"texto": ("Con lo que me contó, el candidato más fuerte es "
                              + (" o ".join(taxones)) + ", porque " + "; ".join(razones)
                              + ". Mi confianza es media: conviene confirmar con una foto clara "
                                "de las alas abiertas. (Fuente: " + fuente + ".)"),
                    "fuentes": [fuente], "tipo": "informativa"}
        if re.search(r"qu[eé] especie es|identificar|reconocer|cu[aá]l es", q):
            return {"texto": ACLARACION, "fuentes": [], "tipo": "aclaracion"}
        return {"texto": ALCANCE, "fuentes": [], "tipo": "derivacion"}