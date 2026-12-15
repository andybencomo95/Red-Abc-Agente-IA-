"""Ronda 9, paso 2: probar las fotos web cosechadas como CONSULTAS contra el
agente en produccion (nunca entran al indice todavia). Registra en el mismo
banco JSONL con campo fuente; puntuacion canonica del checklist. Reanudable.
"""
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from prueba_campo import probar_foto, canon, resumir, RESULTADOS  # noqa: E402

WEB = RAIZ.parent / "agente-datos" / "imagenes" / "externas_web"
MANIFIESTO = WEB / "manifiesto_web.csv"


def main():
    fuente_de = {}
    with open(MANIFIESTO, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fuente_de[r["archivo"]] = r["fuente"]
    fotos = sorted(p for p in WEB.rglob("*.jpg"))
    hechas = set()
    if RESULTADOS.exists():
        with open(RESULTADOS, encoding="utf-8") as f:
            for linea in f:
                try:
                    hechas.add(json.loads(linea)["archivo"])
                except Exception:
                    pass
    pendientes = [p for p in fotos if str(p) not in hechas]
    print(f"fotos web: {len(fotos)} | ya probadas: {len(fotos)-len(pendientes)} | por probar: {len(pendientes)}", flush=True)
    t0 = time.time()
    hechas_ahora = 0
    with ThreadPoolExecutor(max_workers=3) as ex:
        for ruta, resp in zip(pendientes, ex.map(probar_foto, pendientes)):
            clase = ruta.parent.name
            fila = {"clase": clase, "archivo": str(ruta), "fuente": fuente_de.get(ruta.name, "web"),
                    **resp}
            if "top1" in resp and resp["top1"]:
                fila["ok1"] = canon(resp["top1"]) == canon(clase)
                fila["ok3"] = any(canon(c) == canon(clase) for c in resp["top3"])
            with open(RESULTADOS, "a", encoding="utf-8") as f:
                f.write(json.dumps(fila, ensure_ascii=False) + "\n")
            hechas_ahora += 1
            if hechas_ahora % 50 == 0:
                print(f"[{hechas_ahora}/{len(pendientes)}] {hechas_ahora/(time.time()-t0):.2f} fotos/s ({time.strftime('%H:%M')})", flush=True)
    resumir(final=True)


if __name__ == "__main__":
    main()
