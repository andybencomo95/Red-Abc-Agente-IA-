"""Tests for T8: regional hint detection (word boundaries) and confirmation evidence.

Run: python3 tests/test_confirmacion.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agente.regiones import Regional, region_de_texto  # noqa: E402


def main():
    fallos = 0

    def check(nombre, cond, detalle=""):
        nonlocal fallos
        print(f"[{'PASS' if cond else 'FAIL'}] {nombre}")
        if not cond:
            fallos += 1
            print("   ", str(detalle)[:200])

    # T8: alias must match as a whole word, never as a substring of another word
    check("'calidad' no es Cali", region_de_texto("la calidad de la foto es baja") is None,
          region_de_texto("la calidad de la foto es baja"))
    check("'procesar' no es Cesar", region_de_texto("voy a procesar la imagen") is None,
          region_de_texto("voy a procesar la imagen"))
    check("'bugambilia' no es Buga", region_de_texto("estaba en una bugambilia") is None,
          region_de_texto("estaba en una bugambilia"))
    check("'boyacense' no es Boyacá", region_de_texto("es una especie boyacense") is None,
          region_de_texto("es una especie boyacense"))
    # real hints still resolve, with or without accents
    check("acento: Boyacá", region_de_texto("la vi en Boyacá") == "Boyacá")
    check("sin acento: atlantico", region_de_texto("en el atlantico") == "Atlántico")
    check("ciudad: cerca de Cali", region_de_texto("cerca de Cali") == "Valle del Cauca")
    check("municipio: Medellín", region_de_texto("en Medellín") == "Antioquia")
    check("multi-palabra: Cordillera Central",
          region_de_texto("en la Cordillera Central") == "Cordillera Central")
    check("multi-palabra: Valle del Cauca",
          region_de_texto("en el Valle del Cauca") == "Valle del Cauca")
    check("Sucre", region_de_texto("en Sucre") == "Sucre")

    # S6: regional evidence still filters against the checklist and includes Colombia
    reg = Regional()
    boy = reg.taxones_de_region("Boyacá")
    check("taxones_de_region Boyacá no vacío", len(boy) > 0, len(boy))
    check("taxones_de_region incluye nacionales",
          reg.por_region.get("Colombia", set()) <= boy)

    print(f"\nRESULTADO: {13 - fallos}/13 pasan")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
