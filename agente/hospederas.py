"""Host-plant facts parsed from the RedABC fichas inside the RAG corpus (S6-grounded).

Shared by the guided key and the facet enrichment so neither depends on chunk boundaries.
"""
import json
import re
from pathlib import Path
from .taxonomia import norm

CORPUS = Path(__file__).resolve().parents[2] / "agente-datos" / "rag" / "corpus.jsonl"
PLANTA = re.compile(r"\*\s*\*\*Planta[s]? hospedera[s]?\*\*:\s*([^*(]+)", re.UNICODE)
ESPECIE_FICHA = re.compile(r"Especie\*\*:\s*([A-Z][a-z]+ [a-z][a-z-]+)", re.UNICODE)
FAMILIA_PLANTA = re.compile(r"\(familia ([A-Za-záéíóú]+)\)", re.UNICODE)


def cargar_hospederas(corpus_path=CORPUS):
    """species (normalized) -> {"planta": ..., "familia_planta": ..., "cita": ...}"""
    tabla = {}
    with open(corpus_path, encoding="utf-8") as fh:
        for line in fh:
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "tiendavirtual" not in chunk.get("fuente", ""):
                continue
            cita = chunk.get("cita", "")
            for bloque in chunk["texto"].split("***"):
                m_esp, m_planta = ESPECIE_FICHA.search(bloque), PLANTA.search(bloque)
                if m_esp and m_planta:
                    fam = FAMILIA_PLANTA.search(bloque[m_planta.end():m_planta.end() + 80])
                    tabla[norm(m_esp.group(1))] = {
                        "planta": m_planta.group(1).strip().rstrip("."),
                        "familia_planta": fam.group(1) if fam else "",
                        "cita": cita,
                    }
    return tabla