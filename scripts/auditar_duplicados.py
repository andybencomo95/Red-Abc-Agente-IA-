"""Auditoria reproducible de imagenes identicas (md5) entre clases del indice.

Read-only sobre `agente-datos/imagenes/tiles/` y `modelos/tiles_labels.json`.
Reporta grupos de archivos con bytes identicos y los clasifica con la
canonicalizacion de produccion para fotos (T3b): `_nombre_checklist` y luego
binomio de especie (primeros dos tokens), de modo que un trinomio de subespecie
y su especie son la misma clase.

- misma_especie: todas las etiquetas del grupo colapsan al mismo binomio;
- conflicto_especies: el grupo abarca mas de un binomio de especie distinto
  (etiquetas contradictorias para la misma imagen; no se limpia sin evidencia).

Uso: .venv/bin/python scripts/auditar_duplicados.py
Salida: modelos/auditoria_duplicados.json
"""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from agente.nucleo import _nombre_checklist  # noqa: E402

TILES = RAIZ.parent / "agente-datos" / "imagenes" / "tiles"
LABELS = RAIZ / "modelos" / "tiles_labels.json"
CHECKLIST = RAIZ.parent / "agente-datos" / "data" / "checklist_2021.csv"
SALIDA = RAIZ / "modelos" / "auditoria_duplicados.json"

_ESPECIES = {}
for _r in csv.DictReader(open(CHECKLIST, encoding="utf-8")):
    if _r["seccion"] == "especies":
        _n = " ".join(_r["taxon_autor_anio"].split()[:2])
        _ESPECIES[" ".join(_n.lower().split())] = _n


def canon_especie(label):
    """Binomio de especie con la canonicalizacion de produccion (T3b)."""
    return " ".join(_nombre_checklist(label).split()[:2])


def especie_checklist(label):
    """Especie del checklist para una etiqueta, o None (S6: solo checklist/equivalencias)."""
    b = canon_especie(label).lower()
    if b in _ESPECIES:
        return _ESPECIES[b]
    b0 = " ".join(label.lower().split()[:2])
    if b0 in _ESPECIES:
        return _ESPECIES[b0]
    return None


def archivos_indice():
    orden = []
    for carpeta in sorted(TILES.iterdir()):
        if carpeta.is_dir():
            for a in sorted(carpeta.iterdir()):
                if a.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    orden.append(a)
    return orden


def prefijo(nombre):
    for p in ("ext6_", "ext5_", "ext4_", "ext3_", "ext2_"):
        if nombre.startswith(p):
            return p[:-1]
    return "png" if nombre.lower().endswith(".png") else "otro"


def main():
    etiquetas = json.loads(LABELS.read_text(encoding="utf-8"))
    orden = archivos_indice()
    assert len(orden) == len(etiquetas), (len(orden), len(etiquetas))
    assert [a.parent.name.replace("_", " ") for a in orden] == etiquetas, "scan desalineado"

    por_hash = defaultdict(list)
    for a, lab in zip(orden, etiquetas):
        h = hashlib.md5(a.read_bytes()).hexdigest()
        por_hash[h].append((a.relative_to(TILES).as_posix(), lab))

    grupos = []
    resumen = Counter()
    por_prefijo = Counter()
    conflictos_muestra = []
    for h, rows in por_hash.items():
        if len(rows) < 2:
            continue
        raw = {lab for _, lab in rows}
        cans = {canon_especie(lab) for lab in raw}
        cat = "misma_especie" if len(cans) == 1 else "conflicto_especies"
        resumen[cat] += 1
        for p, _ in rows:
            por_prefijo[prefijo(Path(p).name)] += 1
        entrada = {
            "md5": h, "categoria": cat, "filas": len(rows),
            "archivos": [{"ruta": p, "label": lab,
                          "canon_especie": canon_especie(lab),
                          "especie_checklist": especie_checklist(lab)}
                         for p, lab in rows],
        }
        grupos.append(entrada)
        if cat == "conflicto_especies" and len(conflictos_muestra) < 25:
            conflictos_muestra.append(entrada)

    filas_dup = sum(g["filas"] for g in grupos)
    out = {
        "refs": len(etiquetas),
        "hashes_unicos": len(por_hash),
        "grupos_duplicados": len(grupos),
        "filas_en_grupos": filas_dup,
        "grupos_por_categoria": dict(resumen),
        "filas_por_categoria": {
            c: sum(g["filas"] for g in grupos if g["categoria"] == c)
            for c in resumen
        },
        "filas_por_prefijo": dict(por_prefijo),
        "grupos": grupos,
    }
    SALIDA.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"refs={out['refs']} hashes_unicos={out['hashes_unicos']} "
          f"grupos={out['grupos_duplicados']} filas={filas_dup}")
    print("grupos por categoria:", out["grupos_por_categoria"])
    print("filas por categoria:", out["filas_por_categoria"])
    print("filas por prefijo:", out["filas_por_prefijo"])
    for g in conflictos_muestra[:8]:
        print(f"  CONFLICTO {g['md5'][:8]} ({g['filas']} filas)")
        for a in g["archivos"]:
            print(f"    {a['ruta']} | {a['label']} | canon={a['canon_especie']}"
                  f" | checklist={a['especie_checklist']}")


if __name__ == "__main__":
    main()
