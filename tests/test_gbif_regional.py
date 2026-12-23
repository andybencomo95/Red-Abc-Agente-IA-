"""Tests for T11: regional evidence from GBIF Colombian occurrences.

Run: python3 tests/test_gbif_regional.py
"""
import csv
import importlib.util
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agente.regiones import DATA, Regional, region_de_texto  # noqa: E402

SCRIPT = ROOT.parent / "agente-datos" / "scripts" / "importar_gbif_regional.py"
GBIF_CSV = DATA / "regionales_gbif.csv"
DEPARTAMENTOS_ALIAS = {
    "Arauca": "la vi en Arauca",
    "Bolívar": "en Bolivar",
    "Casanare": "cerca de Casanare",
    "Córdoba": "en Cordoba",
    "La Guajira": "en La Guajira",
    "Nariño": "en Narino",
    "Norte de Santander": "en Norte de Santander",
    "Tolima": "en el Tolima",
    "Bogotá": "en Bogota",
}


def norm(texto):
    s = unicodedata.normalize("NFD", texto.lower())
    return " ".join("".join(c for c in s if unicodedata.category(c) != "Mn").split())


def load_script():
    if not SCRIPT.exists():
        return None
    spec = importlib.util.spec_from_file_location("importar_gbif_regional_t11", SCRIPT)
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
            print("   ", str(detalle)[:400])

    # T11: every department present in GBIF facets must resolve from user text
    for region, hint in DEPARTAMENTOS_ALIAS.items():
        got = region_de_texto(hint)
        check(f"alias departamento T11: {region}", got == region, f"{hint!r} -> {got!r}")
    check("'bolivariano' no es Bolívar", region_de_texto("un bolivariano") is None,
          region_de_texto("un bolivariano"))

    # T11 parser / builder unit checks (synthetic fixtures, no network needed)
    P = load_script()
    check("existe script importar_gbif_regional.py", P is not None, SCRIPT)
    dep = getattr(P, "departamento_gbif", None)
    valido = getattr(P, "match_valido", None)
    construir = getattr(P, "construir_filas", None)
    check("script expone departamento_gbif", callable(dep))
    check("script expone match_valido", callable(valido))
    check("script expone construir_filas", callable(construir))

    if callable(dep):
        for raw, esperado in (
            ("Boyaca", "Boyacá"),
            ("Boyacá", "Boyacá"),
            ("Chocó Department", "Chocó"),
            ("Bogota, District Capital", "Bogotá"),
            ("Bogotá D.C.", "Bogotá"),
            ("Bogotá, D.C.", "Bogotá"),
            ("Bogota Capital District", "Bogotá"),
            ("Bogota, Capital District", "Bogotá"),
            ("Distrito Capital", "Bogotá"),
            ("Santiago de Cali", "Valle del Cauca"),
            ("Valle de Cauca", "Valle del Cauca"),
            ("Cali", "Valle del Cauca"),
            ("Villavicencio", "Meta"),
            ("Valle del Cauca", "Valle del Cauca"),
            ("Norte de Santander", "Norte de Santander"),
            ("San Andrés y Providencia", "San Andrés y Providencia"),
        ):
            got = dep(raw)
            check(f"departamento_gbif({raw!r})", got == esperado, got)
        for raw in ("Ecuador", "Unknown Province", "ND", "", None):
            got = dep(raw)
            check(f"departamento_gbif rechaza {raw!r}", got is None, got)

    if callable(valido):
        base = {"canonicalName": "Gorgopas trochilus", "rank": "SPECIES",
                "matchType": "EXACT", "speciesKey": 1946717, "status": "ACCEPTED"}
        check("match_valido acepta exact species",
              valido("Gorgopas trochilus", base) is True, base)
        check("match_valido rechaza rango superior",
              valido("Actinote ozomene", {"canonicalName": "Actinote", "rank": "GENUS",
                                          "matchType": "HIGHERRANK", "speciesKey": 1900982}) is False)
        check("match_valido rechaza fuzzy",
              valido("Altinote ozoneme", {"canonicalName": "Altinote ozomene",
                                          "rank": "SPECIES", "matchType": "FUZZY",
                                          "speciesKey": 10487080}) is False)
        check("match_valido rechaza otro nombre",
              valido("Gorgopas trochilus", {"canonicalName": "Gorgopas otra",
                                            "rank": "SPECIES", "matchType": "EXACT",
                                            "speciesKey": 1}) is False)

    if callable(construir):
        registros = [
            {
                "taxon": "Especie uno",
                "match": {"canonicalName": "Especie uno", "rank": "SPECIES",
                          "matchType": "EXACT", "speciesKey": 123, "status": "ACCEPTED"},
                "consultado": "2026-12-23",
                "ocurrencia": {"count": 11, "state_province": [
                    {"name": "Boyaca", "count": 3},
                    {"name": "Bogotá", "count": 2},
                    {"name": "Bogota, District Capital", "count": 1},
                    {"name": "Ecuador", "count": 9},
                    {"name": "Provincia inventada", "count": 4},
                ]},
            },
            {
                "taxon": "Especie dos",
                "match": {"canonicalName": "Especie", "rank": "GENUS",
                          "matchType": "HIGHERRANK", "speciesKey": 999},
                "consultado": "2026-12-23",
                "ocurrencia": {"count": 5, "state_province": [
                    {"name": "Antioquia", "count": 5}]},
            },
        ]
        filas = construir(registros)
        check("construir_filas devuelve lista", isinstance(filas, list), type(filas))
        if isinstance(filas, list):
            pares = {(r["taxon"], r["region"]): r for r in filas}
            check("construir_filas conserva Boyacá", ("Especie uno", "Boyacá") in pares, pares)
            check("construir_filas suma variantes de Bogotá",
                  pares.get(("Especie uno", "Bogotá"), {}).get("registros") == 3, pares)
            check("construir_filas ignora Departamento extranjero o desconocido",
                  all(r["region"] not in ("Ecuador", "Provincia inventada") for r in filas),
                  pares)
            check("construir_filas rechaza match no estricto",
                  all(r["taxon"] != "Especie dos" for r in filas), pares)
            check("construir_filas incluye fuente GBIF y archivo",
                  all("GBIF" in r.get("fuente", "") and r.get("archivo") for r in filas),
                  filas)

    # T11: built data file and production loader
    check("existe data/regionales_gbif.csv", GBIF_CSV.exists(), GBIF_CSV)
    if GBIF_CSV.exists():
        with GBIF_CSV.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        check("regionales_gbif.csv tiene filas suficientes", len(rows) > 500, len(rows))
        check("regionales_gbif.csv columnas esperadas",
              {"taxon", "region", "registros", "fuente", "archivo"} <= set(rows[0].keys() if rows else []),
              rows[0].keys() if rows else None)
        checklist = set()
        with (DATA / "checklist_2021.csv").open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["seccion"] in ("especies", "subespecies"):
                    toks = r["taxon_autor_anio"].split()
                    if len(toks) >= 2:
                        checklist.add(norm(" ".join(toks[:2])))
        check("taxones GBIF existen en el checklist",
              all(norm(" ".join(r["taxon"].split()[:2])) in checklist for r in rows),
              [r["taxon"] for r in rows
               if norm(" ".join(r["taxon"].split()[:2])) not in checklist][:5])
        check("regiones GBIF tienen alias de texto",
              all(region_de_texto(r["region"]) == r["region"] for r in rows),
              sorted({r["region"] for r in rows if region_de_texto(r["region"]) != r["region"]})[:5])
        check("registros GBIF son enteros positivos",
              all(r["registros"].isdigit() and int(r["registros"]) > 0 for r in rows),
              [r for r in rows if not (r["registros"].isdigit() and int(r["registros"]) > 0)][:3])
        check("fuente GBIF cita el origen",
              all("GBIF" in r["fuente"] for r in rows),
              [r["fuente"] for r in rows if "GBIF" not in r["fuente"]][:2])
        pares = [(norm(" ".join(r["taxon"].split()[:2])), r["region"]) for r in rows]
        check("pares taxón-región GBIF sin duplicados", len(pares) == len(set(pares)),
              len(pares) - len(set(pares)))
        check("sin región placeholder en GBIF",
              all(r["region"] and r["region"] not in ("ND", "Colombia") for r in rows),
              [r for r in rows if r["region"] in ("ND", "Colombia")][:3])

        reg = Regional()
        check("loader regional incluye filas GBIF",
              any("gbif" in (r.get("archivo") or "").lower()
                  for filas in reg.por_taxon.values() for r in filas),
              "ninguna fila GBIF cargada en Regional.por_taxon")
        check("Hedyle heliconiaria en Antioquia vía GBIF/regional",
              "hedyle heliconiaria" in reg.taxones_de_region("Antioquia"),
              sorted(reg.taxones_de_region("Antioquia"))[:10])

    print(f"\nRESULTADO: {total - fallos}/{total} pasan")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
