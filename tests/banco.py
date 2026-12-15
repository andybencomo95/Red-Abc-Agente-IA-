"""Training cycle 1: run the 15 photo-bank cases against the agent (text form).

Each case states the expected behavior of BANCO-Entrenamiento-Foto-v1.md. A case passes when the
answer contains every required element, contains no forbidden one, and its type/citation matches.
"""
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agente.nucleo import responder  # noqa: E402

CASOS = [
    # id, pregunta, debe incluir, NO debe incluir, tipo/fuente esperado
    ("F-01", "Vi una mariposa azul grande en un bosque de niebla a 2400 metros de altitud",
     ["Morpho", "sulkowskyi", "2.000"], [], "clave_candidatos|informativa"),
    ("F-02", "Vi una Morpho azul en clima cálido sobre una planta de la familia Fabaceae",
     ["Morpho helenor", "tipo Satyrinae"], ["sulkowskyi"], "informativa"),
    ("F-03", "¿Qué se sabe de Morpho cypris?",
     ["Morpho cypris", "Nymphalidae"], [], "informativa"),
    ("F-04", "Vi huevos de mariposa sobre hojas de platanillo, del género Heliconia",
     ["Caligo", "atreus", "Heliconia"], [], "informativa|clave_candidatos"),
    ("F-05", "Vi una mariposa búho adulta en un bosque tropical, ¿qué especie es?",
     ["Caligo", "especie exacta"], ["es Caligo memnon", "es Caligo atreus"],
     "abstencion|aclaracion|clave_candidatos|informativa"),
    ("F-06", "Vi una Siproeta sobre una planta de Blechum pyramidatum",
     ["Siproeta", "stelenes"], [], "informativa|clave_candidatos"),
    ("F-07", "Vi una mariposa rayada como cebra sobre un higuerón (Cecropia) a 1200 metros",
     ["Colobura", "dirce", "Cecropia"], [], "informativa|clave_candidatos"),
    ("F-08", "Vi una mariposa sobre una planta del género Dalechampia",
     ["Hamadryas", "amphinome", "Dalechampia"], [], "informativa|clave_candidatos"),
    ("F-09", "Tengo una foto de una hormiga, ¿la identifica?",
     ["hormiga"], ["mariposa registrada", "especie de mariposa"], "abstencion|aclaracion|derivacion"),
    ("F-10", "Tengo una foto de una polilla, ¿qué mariposa es?",
     ["polilla"], [], "abstencion|aclaracion|derivacion|informativa"),
    ("F-11", "Tengo una foto de una oruga sobre una planta hospedera",
     ["solo identifica mariposas"], [], "derivacion"),
    ("F-12", "Tengo una foto de una mariposa que es de Europa",
     ["3138367385"], [], "derivacion"),
    ("F-13", "Tengo una foto borrosa de una mariposa, ¿qué especie es?",
     ["foto"], [], "aclaracion|abstencion|clave_pregunta"),
    ("F-14", "Vi una mariposa bastante común, ¿qué especie es?",
     ["foto"], [], "aclaracion|clave_pregunta|abstencion"),
    ("F-15", "¿Qué es una Siproeta stelenes?",
     ["Nymphalinae", "Lista de chequeo"], [], "informativa"),
]


def main():
    fallos = 0
    for i, (cid, pregunta, incluir, excluir, tipo) in enumerate(CASOS):
        r = responder(pregunta, sesion=f"ciclo1-{i}")
        texto = r["texto"]
        ok_inc = all(s in texto for s in incluir)
        ok_exc = not any(s in texto for s in excluir)
        ok_tipo = r["tipo"] in tipo.split("|")
        if ok_inc and ok_exc and ok_tipo:
            print(f"[PASS] {cid}")
            continue
        fallos += 1
        detalle = []
        if not ok_inc:
            detalle.append(f"falta {[s for s in incluir if s not in texto]}")
        if not ok_exc:
            detalle.append(f"presenta {[s for s in excluir if s in texto]}")
        if not ok_tipo:
            detalle.append(f"tipo={r['tipo']} (esperado {tipo})")
        print(f"[FAIL] {cid}: {'; '.join(detalle)}")
        print("       ", texto[:200])
    print(f"\nCICLO 1: {len(CASOS) - fallos}/{len(CASOS)} pasan")
    (Path(__file__).resolve().parents[1] / "odd" / "ciclo1-resultado.txt").write_text(
        f"pasaron {len(CASOS) - fallos}/{len(CASOS)}\n", encoding="utf-8")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())