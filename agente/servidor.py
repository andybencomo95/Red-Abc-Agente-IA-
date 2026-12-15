"""Stdlib HTTP server: serves the widget (web/) and the agent API.

Usage: python3 agente/servidor.py [--port 8901]
POST /api/pregunt  {"pregunta": "...", "sesion": "..."} -> {"texto","fuentes","tipo"}
GET  /             -> web/index.html
"""
import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .nucleo import responder, responder_foto
from .respuesta import Compositor

_calentar = Compositor()  # carga corpus, checklist e índices al arrancar, no en el primer pedido

WEB = Path(__file__).resolve().parents[1] / "web"
RAIZ_EXTRA = None  # set by --root: serve an external site mirror together with the API
TIPOS = {"text/html": "html", "text/css": "css", "application/javascript": "js", "image/png": "png"}


class Manejador(BaseHTTPRequestHandler):
    server_version = "AgenteRedABC/1.0"

    def _enviar(self, codigo, cuerpo, tipo="application/json"):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo + "; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(cuerpo.encode("utf-8") if isinstance(cuerpo, str) else cuerpo)

    def do_OPTIONS(self):
        self._enviar(204, "")

    def do_GET(self):
        ruta = urlparse(self.path).path
        base = RAIZ_EXTRA or WEB
        if ruta in ("/", "/index.html") and RAIZ_EXTRA is None:
            archivo = WEB / "index.html"
        else:
            archivo = (base / ruta.lstrip("/")).resolve()
            if not str(archivo).startswith(str(Path(base).resolve())) or ".." in ruta:
                self._enviar(403, '{"error":"prohibido"}')
                return
            if archivo.is_dir():
                archivo = archivo / "index.html"
            if not archivo.is_file() and RAIZ_EXTRA is not None:
                alt = (WEB / ruta.lstrip("/")).resolve()
                if str(alt).startswith(str(WEB.resolve())):
                    archivo = alt
        if not archivo.is_file():
            self._enviar(404, '{"error":"no encontrado"}')
            return
        ext = archivo.suffix.lstrip(".")
        tipo = {"html": "text/html", "css": "text/css", "js": "application/javascript",
                "png": "image/png"}.get(ext, "text/plain")
        self._enviar(200, archivo.read_bytes(), tipo)

    def do_POST(self):
        ruta = urlparse(self.path).path
        if ruta == "/api/foto":
            largo = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(largo).decode("utf-8") or "{}")
                imagen = base64.b64decode(data.get("imagen", ""))
            except (json.JSONDecodeError, ValueError, UnicodeDecodeError):
                self._enviar(400, '{"error":"json o base64 invalido"}')
                return
            if not imagen:
                self._enviar(400, '{"error":"imagen vacia"}')
                return
            self._enviar(200, json.dumps(responder_foto(imagen, str(data.get("sesion", "default")), str(data.get("pista", ""))), ensure_ascii=False))
            return
        if ruta != "/api/pregunt":
            self._enviar(404, '{"error":"ruta inexistente"}')
            return
        largo = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(largo).decode("utf-8") or "{}")
            pregunta = str(data.get("pregunta", ""))[:1000]
            sesion = str(data.get("sesion", "default"))[:64]
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._enviar(400, '{"error":"json invalido"}')
            return
        try:
            self._enviar(200, json.dumps(responder(pregunta, sesion), ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001 - the widget must never see a stack trace
            self._enviar(500, json.dumps({"texto": "Ocurrió un problema interno. "
                                                   "Por favor escribanos por los canales "
                                                   "oficiales de RedABC.", "fuentes": [],
                                          "tipo": "error"}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8901)
    parser.add_argument("--root", default=None,
                        help="directorio a servir junto a la API (p. ej. el clon del sitio)")
    args = parser.parse_args()
    global RAIZ_EXTRA
    if args.root:
        RAIZ_EXTRA = Path(args.root).resolve()
    servidor = ThreadingHTTPServer(("127.0.0.1", args.port), Manejador)
    servidor.daemon_threads = True
    print("agente listo (corpus y taxonomia cargados)")
    print(f"Agente RedABC en http://127.0.0.1:{args.port}/  (Ctrl+C para detener)")
    servidor.serve_forever()


if __name__ == "__main__":
    main()