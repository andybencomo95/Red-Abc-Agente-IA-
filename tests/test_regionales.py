"""Tests for T9: regional evidence from national guides and department aliases.

Run: python3 tests/test_regionales.py
"""
import csv
import importlib.util
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agente.regiones import DATA, Regional, region_de_texto  # noqa: E402

GUIDES = {"fotoguia_2024.txt", "guia_hesp.txt", "guia_lyca.txt"}
PARSER = ROOT.parent / "agente-datos" / "scripts" / "parse_regionales.py"


def norm(texto):
    s = unicodedata.normalize("NFD", texto.lower())
    return " ".join("".join(c for c in s if unicodedata.category(c) != "Mn").split())


def load_parser():
    spec = importlib.util.spec_from_file_location("parse_regionales_t9", PARSER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    fallos = 0
    total = 0

    def check(nombre, cond, detalle=""):
        nonlocal fallos, total
        total += 1
        print(f"[{'PASS' if cond else 'FAIL'}] {nombre}")
        if not cond:
            fallos += 1
            print("   ", str(detalle)[:300])

    # T9: departments extracted from the national guides must resolve from user text
    for region, hint in (
        ("Risaralda", "la foto fue en Risaralda"),
        ("Chocó", "la vi en el Choco"),
        ("Putumayo", "cerca de Putumayo"),
        ("Meta", "en el Meta"),
        ("Guaviare", "estaba en Guaviare"),
        ("Cundinamarca", "en Cundinamarca"),
        ("Quindío", "en el Quindio"),
        ("Vaupés", "en Vaupes"),
        ("Amazonas", "en Amazonas"),
        ("Magdalena", "en Magdalena"),
        ("Caldas", "en Caldas"),
        ("Caquetá", "en Caqueta"),
        ("Cauca", "en el Cauca"),
        ("Vichada", "en Vichada"),
        ("Guainía", "en Guainia"),
        ("Huila", "en el Huila"),
    ):
        got = region_de_texto(hint)
        check(f"region alias: {region}", got == region, f"{hint!r} -> {got!r}")

    check("'metal' no es Meta", region_de_texto("el metal no es una region") is None,
          region_de_texto("el metal no es una region"))

    # T9 parser unit checks (synthetic fixtures, no production data needed)
    P = load_parser()
    leer_info = getattr(P, "leer_info", None)
    check("parser expone leer_info", callable(leer_info))
    if callable(leer_info):
        check("info Unicode, altitud 1 dígito", leer_info("CO-PNñ, 5m") == {
            "code": "PNñ", "altitud_m": "5", "mes": ""}, leer_info("CO-PNñ, 5m"))
        check("info altitud 3 dígitos y guion final",
              leer_info("CO-HLB, 524m -") == {"code": "HLB", "altitud_m": "524", "mes": ""},
              leer_info("CO-HLB, 524m -"))
        check("info rango de altitud",
              leer_info("CO-Mzm, 1400m Ene24") == {
                  "code": "Mzm", "altitud_m": "1400", "mes": "Ene"},
              leer_info("CO-Mzm, 1400m Ene24"))
        check("info sin altitud con mes",
              leer_info("CO-Mzm, Ene24") == {"code": "Mzm", "altitud_m": "", "mes": "Ene"},
              leer_info("CO-Mzm, Ene24"))
        check("rango de países no es info de localidad", leer_info("CO-BO,BR") is None,
              leer_info("CO-BO,BR"))
        check("rango de países múltiple no es info", leer_info("CO-PE,BR(Am)") is None,
              leer_info("CO-PE,BR(Am)"))
        check("código vacío no es evidencia", leer_info("CO-, -") is None, leer_info("CO-, -"))
        check("código ND no es evidencia", leer_info("CO-ND, 5m") is None, leer_info("CO-ND, 5m"))

    tabla_2col = getattr(P, "parsear_tabla_2col", None)
    check("parser expone parsear_tabla_2col", callable(tabla_2col))
    if callable(tabla_2col):
        def line(left, right=""):
            return left.ljust(80) + right

        synthetic = "\n".join([
            "Colombia" + " " * 33 + "CO",
            line("Aba   Uno,Lugar, Antioquia", "Rba Dos,Lugar, Chocó"),
            line("Ctc   Corte,Lugar,", "SnC San Cipriano,Buenaventura, Valle del Cauca"),
            "      Antioquia",
            line("SNc   San Nicolas,Sopretán, Antioquia", "Rmo Monticello,Medellín, Antioquia"),
            line("Rmo   Río Mocoa,Mocoa, Putumayo", "Zzz Zona,Lugar, Caldas"),
            "Costa Rica" + " " * 38 + "CR",
            line("Yyy   Fuera,Lugar, Cauca"),
        ])
        dmap, conflictos = tabla_2col(synthetic)
        check("2col: izquierda y derecha", dmap.get("Aba") == "Antioquia" and
              dmap.get("Rba") == "Chocó", dmap)
        check("2col: continuación de línea", dmap.get("Ctc") == "Antioquia", dmap)
        check("2col: mayúsculas/minúsculas distinguen SNc/SnC",
              dmap.get("SNc") == "Antioquia" and dmap.get("SnC") == "Valle del Cauca", dmap)
        check("2col: código ambiguo Rmo excluido",
              "Rmo" not in dmap and conflictos.get("Rmo") == ["Antioquia", "Putumayo"],
              (dmap.get("Rmo"), conflictos))
        check("2col: tabla se detiene en siguiente país", "Yyy" not in dmap, dmap.get("Yyy"))

    tabla_1col = getattr(P, "parsear_tabla_1col", None)
    check("parser expone parsear_tabla_1col", callable(tabla_1col))
    if callable(tabla_1col):
        synthetic = "\n".join([
            "Colombia                      CO",
            "   Abc    Lugar Uno                     Ciudad, Antioquia      100 200",
            "   SNc    San Nicolas                   Sopetrán, Antioquia",
            "Colombia                        CO",
            "   SnC    San Cipriano                  Buenaventura, Valle del Cauca",
            "   Rmo    Río Mocoa                     Mocoa, Putumayo",
            "   Rmo    Monticello                    Medellín, Antioquia",
            "   ND     -                             -, o",
            "Ecuador                        EC",
            "   Xxx    Fuera                         Quito, Pichincha",
        ])
        dmap, conflictos = tabla_1col(synthetic)
        check("1col: encabezado Colombia repetido",
              dmap.get("Abc") == "Antioquia" and dmap.get("SNc") == "Antioquia", dmap)
        check("1col: mayúsculas/minúsculas distinguen SNc/SnC",
              dmap.get("SnC") == "Valle del Cauca", dmap)
        check("1col: código ambiguo Rmo excluido",
              "Rmo" not in dmap and conflictos.get("Rmo") == ["Antioquia", "Putumayo"],
              (dmap.get("Rmo"), conflictos))
        check("1col: tabla se detiene en siguiente país", "Xxx" not in dmap, dmap.get("Xxx"))

    # T9: newly extracted evidence must load and remain filtered by the checklist
    reg = Regional()
    for region in sorted(reg.por_region):
        if region != "Colombia":
            got = region_de_texto(region)
            check(f"round-trip region alias: {region}", got == region, got)

    check("Risaralda en el corpus regional", "Risaralda" in reg.por_region,
          sorted(reg.por_region))
    check("Chocó en el corpus regional", "Chocó" in reg.por_region,
          sorted(reg.por_region))
    check("Risaralda contiene Actinote anteas",
          "actinote anteas" in reg.taxones_de_region("Risaralda"))
    check("Amazonas contiene Drephalys alcmon",
          "drephalys alcmon" in reg.taxones_de_region("Amazonas"))
    check("Antioquia contiene Heliconius hecale",
          "heliconius hecale" in reg.taxones_de_region("Antioquia"))

    # S6: guide-sourced rows must carry source file/page and never a placeholder region
    with (DATA / "caracteres_regionales.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    guide_rows = [r for r in rows if any(g in r["archivo"] for g in GUIDES)]
    legacy_files = set(getattr(P, "DOCS", {}).keys())
    legacy_rows = [r for r in rows if r["archivo"] in legacy_files]
    check("filas legacy preservadas (1.472)", len(legacy_rows) == 1472, len(legacy_rows))
    check("hay filas nuevas de guias nacionales", len(guide_rows) > 1000, len(guide_rows))
    check("filas de guias con fuente, archivo y pagina",
          all(r["fuente"] and r["archivo"] and r["pagina_pdf"] for r in guide_rows))
    check("sin regiones placeholder en filas de guias",
          all(r["region"] and r["region"] not in ("ND", "Colombia") for r in guide_rows))
    check("ninguna region de guia queda sin alias",
          all(region_de_texto(r["region"]) == r["region"] for r in guide_rows),
          sorted({r["region"] for r in guide_rows if region_de_texto(r["region"]) != r["region"]}))

    checklist = set()
    with (DATA / "checklist_2021.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["seccion"] in ("especies", "subespecies"):
                toks = r["taxon_autor_anio"].split()
                if len(toks) >= 2:
                    checklist.add(norm(" ".join(toks[:2])))
    check("taxones de guias existen en el checklist",
          all(norm(" ".join(r["taxon"].split()[:2])) in checklist for r in guide_rows),
          [r["taxon"] for r in guide_rows
           if norm(" ".join(r["taxon"].split()[:2])) not in checklist][:5])
    pares = [(norm(" ".join(r["taxon"].split()[:2])), r["region"]) for r in guide_rows]
    check("pares taxon-region de guias sin duplicados", len(pares) == len(set(pares)),
          len(pares) - len(set(pares)))
    check("paginas de guias son numeros",
          all(re.fullmatch(r"\d+(?:;\d+)*", r["pagina_pdf"]) for r in guide_rows))
    meses = {"enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
             "agosto", "septiembre", "octubre", "noviembre", "diciembre"}
    temporadas = {m for r in guide_rows for m in r["temporada"].split(";") if m}
    check("temporadas de guias son meses validos", temporadas <= meses, sorted(temporadas - meses))
    check("altitudes de guias no vacias o numericas/rango",
          all(all(re.fullmatch(r"\d+(?:-\d+)?", a)
                  for a in r["altitud_m"].split(";") if a) for r in guide_rows))

    print(f"\nRESULTADO: {total - fallos}/{total} pasan")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
