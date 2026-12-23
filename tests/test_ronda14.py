"""Tests for ronda 14 vecinos ingest helpers. Run: python3 tests/test_ronda14.py"""
import importlib.util
import io
import sys
import urllib.error
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

_spec = importlib.util.spec_from_file_location(
    "ingestar_vecinos", RAIZ / "scripts" / "ingestar_vecinos.py")
iv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(iv)


def _respuesta(payload):
    class _R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return payload
    return _R()


def test_nombre_busqueda():
    fallos = 0
    casos = [
        ("Adelpha irmina tumida", "Adelpha irmina"),
        ("Abaeis arbela", "Eurema arbela"),
        ("Siseme neurodes", "Siseme neurodes"),
    ]
    for entrada, esperado in casos:
        obtenido = iv.nombre_busqueda(entrada)
        if obtenido != esperado:
            fallos += 1
            print(f"[FAIL] nombre_busqueda({entrada!r}) -> {obtenido!r} != {esperado!r}")
        else:
            print(f"[PASS] nombre_busqueda({entrada!r}) -> {obtenido!r}")
    return fallos


def test_clases_guia_pobres():
    fallos = 0
    etiquetas = ["A b", "C d", "E f", "G h"]
    total = {"A b": 5, "C d": 2, "E f": 6, "G h": 1}
    png = {"A b": 2, "C d": 1, "E f": 2, "G h": 3}
    obtenido = iv.clases_guia_pobres(etiquetas, total, png, umbral=5)
    esperado = ["A b", "G h"]
    if obtenido != esperado:
        fallos += 1
        print(f"[FAIL] clases_guia_pobres -> {obtenido!r} != {esperado!r}")
    else:
        print("[PASS] clases_guia_pobres filtra por pngs de guia y refs totales")
    return fallos


def test_consultar_errores():
    fallos = 0
    original_urlopen = iv.urllib.request.urlopen
    original_sleep = iv.time.sleep
    iv.time.sleep = lambda _s: None
    try:
        llamadas = {"n": 0}

        def urlopen_429_luego_ok(_req, timeout=None):
            llamadas["n"] += 1
            if llamadas["n"] == 1:
                raise urllib.error.HTTPError(
                    "https://api.inaturalist.org", 429, "Too Many Requests",
                    {"Retry-After": "0"}, io.BytesIO(b""))
            return _respuesta(b'{"results": [{"id": 7}]}')

        iv.urllib.request.urlopen = urlopen_429_luego_ok
        res = iv.consultar("Siseme neurodes", 7513, pausa=0, intentos=3)
        if res != [{"id": 7}] or llamadas["n"] != 2:
            fallos += 1
            print(f"[FAIL] 429 reintenta -> res={res!r} llamadas={llamadas['n']}")
        else:
            print("[PASS] 429 reintenta y devuelve resultados")

        def urlopen_500(_req, timeout=None):
            llamadas["n"] += 1
            raise urllib.error.HTTPError(
                "https://api.inaturalist.org", 500, "Server Error", {}, io.BytesIO(b""))

        llamadas["n"] = 0
        iv.urllib.request.urlopen = urlopen_500
        try:
            res = iv.consultar("Siseme neurodes", 7513, pausa=0, intentos=3)
            fallos += 1
            print(f"[FAIL] error persistente devolvio {res!r} en vez de ErrorAPI")
        except iv.ErrorAPI:
            if llamadas["n"] != 3:
                fallos += 1
                print(f"[FAIL] ErrorAPI tras {llamadas['n']} intentos != 3")
            else:
                print("[PASS] error persistente lanza ErrorAPI distinto de lista vacia")

        def urlopen_vacio(_req, timeout=None):
            llamadas["n"] += 1
            return _respuesta(b'{"results": []}')

        llamadas["n"] = 0
        iv.urllib.request.urlopen = urlopen_vacio
        res = iv.consultar("Siseme neurodes", 7513, pausa=0, intentos=3)
        if res != [] or llamadas["n"] != 1:
            fallos += 1
            print(f"[FAIL] sin datos -> res={res!r} llamadas={llamadas['n']}")
        else:
            print("[PASS] sin datos devuelve vacio con un solo intento")
    finally:
        iv.urllib.request.urlopen = original_urlopen
        iv.time.sleep = original_sleep
    return fallos


def test_clases_lista():
    fallos = 0
    fn = getattr(iv, "clases_lista", None)
    if fn is None:
        print("[FAIL] ingestar_vecinos no expone clases_lista")
        return 1
    obtenido = fn(["Caligo oedipus", "", "  Caligo oedipus ", "Phocides pigmalion"])
    esperado = ["Caligo oedipus", "Phocides pigmalion"]
    if obtenido != esperado:
        fallos += 1
        print(f"[FAIL] clases_lista -> {obtenido!r} != {esperado!r}")
    else:
        print("[PASS] clases_lista limpia, deduplica y preserva orden")
    return fallos


def main():
    fallos = 0
    fallos += test_nombre_busqueda()
    fallos += test_clases_guia_pobres()
    fallos += test_clases_lista()
    fallos += test_consultar_errores()
    print(f"R14: {'OK' if fallos == 0 else f'{fallos} fallos'}")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
