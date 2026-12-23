"""Tests for the guided key (S3b). Run: python3 tests/test_clave.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agente.clave import ClaveGuiada  # noqa: E402


def main():
    fallos = 0

    def check(nombre, cond, detalle=""):
        nonlocal fallos
        print(f"[{'PASS' if cond else 'FAIL'}] {nombre}")
        if not cond:
            fallos += 1
            print("   ", detalle[:200])

    # happy path: Colombia -> host plant -> candidates
    c = ClaveGuiada()
    c.iniciar()
    r = c.responder("Nymphalidae")
    r = c.responder("no sé el género")
    r = c.responder("no sé la región")
    r = c.responder("estaba sobre Heliconia")
    cands = c.candidatos()
    check("familia filtra el catalogo", len(cands) < 3642, f"{len(cands)} candidatos")
    nombres = [x["taxon"] for x in cands]
    check("planta hospedera acota a la ficha del checklist",
          nombres == ["Caligo atreus"], str(nombres[:5]))
    check("cierra con candidatos y confianza",
          r["tipo"] == "clave_candidatos" and "confianza" in r["texto"], r["texto"][:160])
    check("cita la fuente", "Lista de chequeo" in r["texto"], r["texto"][:160])
    check("sin emojis", not any(ord(ch) > 0x2100 for ch in r["texto"]), "")

    # no candidates -> honest closing
    c2 = ClaveGuiada()
    c2.iniciar()
    c2.responder("Nymphalidae")
    c2.responder("no sé")
    c2.responder("Ninfálidos")
    r2 = c2.responder("no sé el género")
    check("flujo completo termina en candidatos o sin candidatos",
          r2["tipo"] in ("clave_candidatos", "clave_sin_candidatos"), r2["tipo"])

    # family filter works
    c3 = ClaveGuiada()
    c3.iniciar()
    c3.responder("Hesperiidae")
    c3.responder("no sé")
    cands3 = c3.candidatos()
    check("familia acota a Hesperiidae",
          cands3 and all(x["family"] == "Hesperiidae" for x in cands3),
          f"{len(cands3)} candidatos, familias: {sorted({x['family'] for x in cands3})[:4]}")

    # genus filter works
    c4 = ClaveGuiada()
    c4.iniciar()
    c4.responder("Nymphalidae")
    c4.responder("Morpho")
    c4.responder("no sé")
    c4.responder("no sé")
    cands4 = [x["taxon"] for x in c4.candidatos()]
    check("genero acota a Morpho", cands4 and all(t.startswith("Morpho") for t in cands4),
          str(cands4[:5]))

    # determinism
    a = ClaveGuiada(); a.iniciar(); a.responder("Nymphalidae"); a.responder("no sé"); a.responder("Heliconia")
    b = ClaveGuiada(); b.iniciar(); b.responder("Nymphalidae"); b.responder("no sé"); b.responder("Heliconia")
    check("determinismo", [x["taxon"] for x in a.candidatos()] == [x["taxon"] for x in b.candidatos()], "")

    # filtro regional con catalogos departamentales del corpus
    # (T11: GBIF adds real department records, so assert relative narrowing rather than a
    # fixed pre-GBIF count threshold)
    ctot = ClaveGuiada(); ctot.iniciar()
    ctot.responder("Nymphalidae"); ctot.responder("no sé el género")
    total_ninf = len(ctot.candidatos())
    c5 = ClaveGuiada(); c5.iniciar()
    c5.responder("Nymphalidae")
    c5.responder("no sé el género")
    c5.responder("la vi en Boyacá")
    cands5 = [x["taxon"] for x in c5.candidatos()]
    check("region acota con catalogos departamentales",
          0 < len(cands5) < total_ninf * 0.5, f"{len(cands5)}/{total_ninf} candidatos en Boyacá")
    c6 = ClaveGuiada(); c6.iniciar()
    c6.responder("Nymphalidae"); c6.responder("no sé"); c6.responder("Sucre")
    cands6 = [x["taxon"] for x in c6.candidatos()]
    check("region Sucre acota", 0 < len(cands6) < total_ninf * 0.5,
          f"{len(cands6)}/{total_ninf} candidatos en Sucre")

    print(f"\nRESULTADO: {9 - fallos}/9 pasan")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())