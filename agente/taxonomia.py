"""Taxonomy lookup over the 2021 Colombian butterflies checklist (S3a, S11) + colloquial names (S7).

Standard library only. Never invents: a name that is not in the checklist stays unresolved.
"""
import csv
import re
import unicodedata
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "agente-datos" / "data"
CHECKLIST = DATA / "checklist_2021.csv"
GLOSARIO = DATA / "glosario.csv"
CITA_CHECKLIST = "Mariposas de Colombia: Lista de chequeo (Garwood, Huertas, Ríos-Málaver y Jaramillo, 2021)"


def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def norm(text):
    return " ".join(strip_accents(text.lower()).split())


def nombre_cientifico_de(taxon_con_autor):
    """Leading binomial/trinomial of the printed taxon (author and year excluded)."""
    toks = taxon_con_autor.split()
    keep = []
    for t in toks:
        if re.fullmatch(r"[A-Z][a-z]+", t) or re.fullmatch(r"[a-z][a-z-]+", t):
            keep.append(t)
            if len(keep) in (2, 3):
                break
        else:
            break
    return " ".join(keep)


COMUNES_ES = set("""mariposa mariposas niebla grande grandes metros metro foto fotos planta plantas
bosque colombia nombre nombres especie especies familia genero grupo pregunta cosa cosas
alguno alguna algunos algunas estos estas eso esta esto verde azul amarillo crias huevos
hojas bosques tiempo visto viendo parecen claro""".split())


def editar_distancia(a, b, limite=1):
    """Bounded Levenshtein; returns a value > limite when clearly different."""
    if abs(len(a) - len(b)) > limite:
        return limite + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > limite:
            return limite + 1
        prev = cur
    return prev[-1]


class Taxonomia:
    def __init__(self, checklist_path=CHECKLIST, glosario_path=GLOSARIO):
        self.por_nombre = {}
        self.por_genero = {}
        with open(checklist_path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["seccion"] != "especies":
                    continue
                nombre = nombre_cientifico_de(row["taxon_autor_anio"])
                if not nombre:
                    continue
                key = norm(nombre)
                self.por_nombre[key] = {
                    "taxon": nombre,
                    "numero": row["numero"],
                    "family": row["family"],
                    "subfamily": row["subfamily"],
                    "tribe": row["tribe"],
                    "rango": row["rango"],
                    "endemica": row["endemica"],
                    "pagina_pdf": row["pagina_pdf"],
                    "cita": f"{CITA_CHECKLIST}, registro {row['numero']}",
                }
                genero = nombre.split()[0]
                self.por_genero.setdefault(norm(genero), []).append(nombre)
        self.coloquial = {}
        with open(glosario_path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                cientifico = row.get("termino_cientifico", "").strip()
                coloquial = row.get("termino_coloquial_co", "").strip()
                if cientifico and coloquial and " " in cientifico:
                    self.coloquial.setdefault(norm(coloquial), cientifico)
                if cientifico and coloquial and " " not in cientifico:
                    self.coloquial.setdefault(norm(coloquial), cientifico)

    def _resolver_nombre(self, texto):
        """Scientific or colloquial name -> normalized scientific name, or None."""
        candidato = norm(texto)
        for key in sorted(self.por_nombre, key=len, reverse=True):
            if key in candidato:
                return key
        for colq in sorted(self.coloquial, key=len, reverse=True):
            if colq in candidato:
                cientifico = self.coloquial[colq]
                if norm(cientifico) in self.por_nombre:
                    return norm(cientifico)
        return None

    def _indice_tokens(self):
        if hasattr(self, "_tokens"):
            return self._tokens
        por_token, por_genero = {}, {}
        for key in self.por_nombre:
            genero, epiteto = key.split()[0], key.split()[-1]
            por_genero.setdefault(genero, set()).add(key)
            for t in {genero, epiteto}:
                if len(t) >= 6:
                    por_token.setdefault(t, set()).add(key)
        self._tokens = (por_token, por_genero)
        return self._tokens

    def cercano(self, pregunta):
        """Near-miss taxon (typos): only for short questions that look like a name attempt, and
        never for common Spanish words."""
        if len(pregunta.split()) > 10:
            return None
        por_token, por_genero = self._indice_tokens()
        palabras = [p for p in re.findall(r"[a-z]{7,}", norm(pregunta)) if p not in COMUNES_ES]
        for palabra in palabras:
            if palabra in por_token:
                continue
            for tok, keys in por_genero.items():
                if abs(len(tok) - len(palabra)) <= 1 and editar_distancia(palabra, tok) <= 1:
                    otras = [p for p in palabras if p != palabra]
                    for o in otras:
                        for key in keys:
                            epiteto = key.split()[-1]
                            if abs(len(epiteto) - len(o)) <= 1 and editar_distancia(o, epiteto) <= 1:
                                return key
                    return sorted(keys)[0]
        for palabra in palabras:
            if palabra in por_token:
                continue
            for tok, keys in por_token.items():
                if abs(len(tok) - len(palabra)) <= 1 and editar_distancia(palabra, tok) <= 1:
                    return sorted(keys)[0]
        return None

    def genero_de_pregunta(self, pregunta):
        """Genus the question names directly (word match) or via a genus-level colloquial name."""
        q = norm(pregunta)
        for genero in sorted(self.por_genero, key=len, reverse=True):
            if f" {genero}" in f" {q} " or q.startswith(genero):
                return genero
        for colq, cientifico in self.coloquial.items():
            if colq in q and norm(cientifico.split()[0]) in self.por_genero:
                return norm(cientifico.split()[0])
        return None

    def clasificar(self, pregunta):
        key = self._resolver_nombre(pregunta)
        if key and key in self.por_nombre:
            return self.por_nombre[key]
        return None

    def especies_de_genero(self, pregunta):
        for genero in sorted(self.por_genero, key=len, reverse=True):
            if f" {genero}" in f" {norm(pregunta)} " or norm(pregunta).startswith(genero):
                return genero, sorted(self.por_genero[genero])
        return None, []