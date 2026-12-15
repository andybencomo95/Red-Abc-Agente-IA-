# Agente IA — RedABC (núcleo)

Núcleo del agente de mariposas para RedABC: recuperación sobre el corpus ya preparado,
clasificación taxonómica contra la lista de chequeo de Colombia (2021) y composición de respuestas
en español claro con cita obligatoria. Python estándar, sin dependencias ni APIs externas.

## Estructura

```
agente/
  recuperacion.py   BM25 en español sobre ../agente-datos/rag/corpus.jsonl
  taxonomia.py      lookup en ../agente-datos/data/checklist_2021.csv + glosario coloquial
                    y corrección de errores de tipeo de tipeo por distancia de edición
  respuesta.py      compositor: cita por afirmación, abstención, derivación, aclaración
  nucleo.py         fachada: responder(pregunta) -> {"texto","fuentes","tipo"}
tests/test_nucleo.py  12 casos (los 8 del feature doc + 4 reglas: emojis, determinismo,
                      autor/año, citación obligatoria)
```

## Reglas que aplica (de `../SPEC-Agente-Mariposas-RedABC.md`)

- S1/S2: español claro, frases cortas, sin emojis, sin humor.
- S5/S6: cada afirmación lleva su fuente; si el dato no está en el corpus ni en la web de
  RedABC, se dice y se ofrecen los canales oficiales; nunca inventa ni busca fuentes externas.
- S8/S10/S14: comercial o fuera de tema → derivación amable a WhatsApp 3138367385,
  centro.desarrollo.tecnológico.zizua@redabc.org o 607 6839843.
- S11: la cifra oficial es 3.642 especies (checklist 2021); endemismo: 289 (Anexo 1).
- S3(a): clasificación por nombre científico o coloquial; nombre mal tipeado → sugiere el
  candidato y pide confirmación en lugar de adivinar.

## Uso

```bash
# entorno: el proyecto usa el venv de Python 3.12 (onnxruntime para la ruta por foto)
.venv/bin/python -m pip install -r requisitos.txt   # ya instalado en esta máquina

# pruebas (26 en total)
.venv/bin/python tests/test_nucleo.py              # 12/12 nucleo
.venv/bin/python tests/test_nucleo.py integracion  # 2/2 clave integrada
.venv/bin/python tests/test_nucleo.py foto         # 2/2 ruta por foto
.venv/bin/python tests/test_clave.py               # 7/7 clave guiada
.venv/bin/python tests/banco.py                    # 15/15 banco de entrenamiento

# medición de la ruta por foto (leave-one-out sobre 219 fotos etiquetadas)
.venv/bin/python -m agente.vision

# desde Python
.venv/bin/python -c "from agente.nucleo import responder; print(responder('¿Qué es una Siproeta stelenes?')['texto'])"

# widget web solo (se levanta en http://127.0.0.1:8901/)
.venv/bin/python -m agente.servidor --port 8901

# widget web + espejo del sitio real (prueba de campo: el clon y la API en el mismo origen)
.venv/bin/python -m agente.servidor --port 8901 \
  --root ../WebCloandaRedABC-COLOMBIA/web-cloned/www.redabc.org
# luego abrir http://127.0.0.1:8901/ (sitio) y http://127.0.0.1:8901/agente.html (agente)
```

El servidor (librería estándar) sirve `web/index.html` y la API `POST /api/pregunt`
con `{"pregunta": "...", "sesion": "..."}`; la sesión mantiene abierta la clave de
identificación. Se ejecuta siempre como módulo (`-m`), no como script.

## Datos

Sólo lectura, en `../agente-datos/` (corpus RAG con citas, checklist estructurado, glosario,
caracteres lookalike, índice de fotos). No se modifican desde este repo.
## Ruta por foto (S3c)

Codificador CLIP de visión local (`modelos/clip_vision_quant.onnx`, cuantizado) + vecinos más
cercanos sobre las 219 fotos etiquetadas de la foto-guía 2024. Medido leave-one-out: 30,1% top-1
y 55,3% top-5. El agente **no afirma** la especie: devuelve hasta 3 candidatos, declara la tasa de
acierto y pide confirmación por planta hospedera, región o la clave guiada. Reconstruir el índice
tras cambiar las fotos: `.venv/bin/python -m agente.vision --construir`. Detalles y decisión de
diseño en `odd/notas-foto.md`.
