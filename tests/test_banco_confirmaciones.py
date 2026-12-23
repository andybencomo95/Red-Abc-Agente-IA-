"""Tests for T12: real labelled user-confirmation bank (harness + report).

Run: python3 tests/test_banco_confirmaciones.py
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCRIPT = ROOT / "scripts" / "banco_confirmaciones.py"


def load_script():
    if not SCRIPT.exists():
        return None
    spec = importlib.util.spec_from_file_location("banco_confirmaciones_t12", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def caso(eid, verdad, candidatos, region="Boyacá", simulado=None, bench="guia", indice=0):
    return {
        "id": eid,
        "bench": bench,
        "indice": indice,
        "imagen": "agente-datos/imagenes/tiles/x.png",
        "candidatos": list(candidatos),
        "pista": f"la vi en {region}",
        "region": region,
        "planta": None,
        "verdad": verdad,
        "en_candidatos": verdad in candidatos,
        "simulado": simulado,
    }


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

    B = load_script()
    check("existe scripts/banco_confirmaciones.py", B is not None, SCRIPT)
    if B is None:
        print(f"\nRESULTADO: {total - fallos}/{total} pasan")
        return 1

    # --- presentation never leaks a truth that is not among the candidates ---
    c = caso("a1", "Morpho helenor", ["Morpho menelaus", "Morpho amathonte"])
    txt = B.formatear_caso(c, numero=1, total=10)
    check("presentacion no revela la verdad ausente de candidatos",
          "helenor" not in txt.lower(), txt)
    check("presentacion muestra imagen y pista",
          "tiles/x.png" in txt and "Boyacá" in txt, txt)
    check("presentacion numera todos los candidatos",
          all(f"  {i}. " in txt for i in range(1, len(c["candidatos"]) + 1)), txt)

    # --- answer validation: closed domain, no free text ---
    check("respuesta numerica valida", B.validar_respuesta("2", 5) == ("indice", 1), B.validar_respuesta("2", 5))
    check("respuesta fuera de rango invalida", B.validar_respuesta("6", 5) is None, B.validar_respuesta("6", 5))
    check("respuesta cero invalida", B.validar_respuesta("0", 5) is None, B.validar_respuesta("0", 5))
    check("respuesta no numerica invalida", B.validar_respuesta("tal vez", 5) is None, B.validar_respuesta("tal vez", 5))
    check("ninguna se reconoce", B.validar_respuesta("ninguna", 5) == ("ninguna", None))
    check("saltar se reconoce", B.validar_respuesta("saltar", 5) == ("saltar", None))
    check("salir se reconoce", B.validar_respuesta("q", 5) == ("salir", None))

    # --- durable answers: append-only JSONL, one answer per case, resume skips answered ---
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "respuestas.jsonl"
        check("registrar_respuesta escribe", B.registrar_respuesta(path, "a1", ("indice", 2), ts="2026-12-23T00:00:00"))
        check("registrar_respuesta rechaza id repetido",
              B.registrar_respuesta(path, "a1", ("ninguna", None), ts="2026-12-23T00:00:01") is False)
        check("registrar_respuesta acepta id nuevo",
              B.registrar_respuesta(path, "a2", ("ninguna", None), ts="2026-12-23T00:00:02"))
        lineas = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        check("una linea por respuesta", len(lineas) == 2, lineas)
        check("respuesta guardada con tipo y valor",
              lineas[0]["id"] == "a1" and lineas[0]["tipo"] == "indice" and lineas[0]["valor"] == 2, lineas[0])
        check("cargar_respuestas devuelve dict por id",
              B.cargar_respuestas(path) == {"a1": lineas[0], "a2": lineas[1]})

    # --- report arithmetic, including the simulated rule on the same cases ---
    casos = [caso("a1", "Es uno", ["Es uno", "Es dos"], simulado="Es uno"),
             caso("a2", "Es dos", ["Es uno", "Es dos"], simulado="Es dos"),
             caso("a3", "Es uno", ["Es dos", "Es tres"], simulado="Es dos"),
             caso("a4", "Es tres", ["Es uno", "Es tres"], region="Meta", simulado=None)]
    respuestas = {
        "a1": {"id": "a1", "tipo": "indice", "valor": 0},
        "a2": {"id": "a2", "tipo": "indice", "valor": 0},
        "a3": {"id": "a3", "tipo": "ninguna", "valor": None},
        "a4": {"id": "a4", "tipo": "indice", "valor": 1},
    }
    r = B.resumir(casos, respuestas)
    check("resumen cuenta respondidos", r["respondidos"] == 4 and r["pendientes"] == 0, r)
    check("resumen aciertos estricto (ninguna = fallo)", r["aciertos_usuario"] == 2, r)
    check("resumen ninguna separado", r["ninguna"] == 1, r)
    check("resumen tasa sobre respondidos", r["tasa_usuario_pct"] == 50.0, r)
    check("resumen tasa sobre verdad presente en candidatos",
          r["verdad_en_candidatos"] == 3 and r["tasa_usuario_en_candidatos_pct"] == 66.7, r)
    check("resumen simulacion en mismos casos", r["aciertos_simulado_regla"] == 2, r)
    check("resumen nunca declara 90-95 confirmado", r["can_claim_90_95_user_confirmed"] is False, r)

    # --- sampling: deterministic by seed, no repeat, hints only from the true species ---
    rng = np.random.default_rng(7)
    especies = [f"Especie {i}" for i in range(12)]
    etiquetas = []
    filas = []
    for i in range(360):
        s = i % 12
        v = rng.normal(size=8).astype(np.float32)
        v += 6.0 * (np.arange(8) == s % 8)  # separable clusters
        filas.append(v)
        etiquetas.append(especies[s])
    matriz = np.asarray(filas, dtype=np.float32)
    matriz /= np.linalg.norm(matriz, axis=1, keepdims=True)
    orden = [Path(f"img_{i}.png") for i in range(len(etiquetas))]
    regiones = {f"especie {i}": (["Boyacá"] if i % 2 else ["Boyacá", "Meta"]) for i in range(12)}
    c1 = B.muestrear(6, 42, matriz, orden, etiquetas, regiones, k=25)
    c2 = B.muestrear(6, 42, matriz, orden, etiquetas, regiones, k=25)
    c3 = B.muestrear(6, 43, matriz, orden, etiquetas, regiones, k=25)
    check("muestreo respeta n", len(c1) == 6, len(c1))
    check("muestreo determinista con la semilla", [x["id"] for x in c1] == [x["id"] for x in c2])
    check("muestreo cambia con otra semilla", [x["id"] for x in c1] != [x["id"] for x in c3])
    check("muestreo sin ids repetidos", len({x["id"] for x in c1}) == len(c1))
    check("muestreo solo casos con verdad entre candidatos",
          all(x["en_candidatos"] for x in c1), [x["en_candidatos"] for x in c1])
    check("muestreo usa la region de la especie verdadera",
          all(x["region"] in regiones.get(x["verdad"].lower(), []) for x in c1),
          [(x["verdad"], x["region"]) for x in c1])
    check("muestreo guarda la verdad para el reporte (no para la presentacion)",
          all(x["verdad"] and x["pista"] for x in c1))
    check("muestreo guarda la regla simulada del caso",
          all("simulado" in x for x in c1))

    # --- own-photo trial: verdict domain, durable record, summary ---
    check("veredicto top1 se reconoce", B.validar_veredicto("1") == "top1", B.validar_veredicto("1"))
    check("veredicto lista se reconoce", B.validar_veredicto("2") == "lista", B.validar_veredicto("2"))
    check("veredicto fuera se reconoce", B.validar_veredicto("3") == "fuera", B.validar_veredicto("3"))
    check("veredicto no se reconoce", B.validar_veredicto("4") == "nose", B.validar_veredicto("4"))
    check("veredicto saltar se reconoce", B.validar_veredicto("s") == "saltar")
    check("veredicto salir se reconoce", B.validar_veredicto("q") == "salir")
    check("veredicto invalido", B.validar_veredicto("xyz") is None)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mis_fotos.jsonl"
        check("registrar_foto escribe",
              B.registrar_foto(path, "a.jpg", "md5a", "Dione moneta", "top1", "",
                               ts="2026-12-23T00:00:00"))
        check("registrar_foto acepta otra foto",
              B.registrar_foto(path, "b.jpg", "md5b", "Dione moneta, Dryas iulia", "lista",
                               "la vi en Boyacá", ts="2026-12-23T00:00:01"))
        check("registrar_foto rechaza md5 repetido",
              B.registrar_foto(path, "a.jpg", "md5a", "Dione moneta", "fuera", "",
                               ts="2026-12-23T00:00:02") is False)
        fotos = B.cargar_fotos(path)
        check("cargar_fotos por md5", set(fotos) == {"md5a", "md5b"}, fotos.keys())
        rf = B.resumir_fotos(fotos)
        check("resumen de fotos cuenta", rf["n"] == 2 and rf["top1"] == 1 and rf["lista"] == 1, rf)
        check("resumen de fotos tasa top-1", rf["tasa_top1_pct"] == 50.0, rf)
        check("resumen de fotos tasa en lista", rf["tasa_en_lista_pct"] == 100.0, rf)
        check("resumen de fotos nunca declara 90-95 confirmado",
              rf["can_claim_90_95_user_confirmed"] is False, rf)

    print(f"\nRESULTADO: {total - fallos}/{total} pasan")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
