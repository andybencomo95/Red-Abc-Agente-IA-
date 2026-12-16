# Red-Abc-Agente-IA

Agente identificador de mariposas de Colombia para RedABC (redabc.org). Requisito único
del cliente: **"clasifica e identifica especies de mariposas colombianas: mediante fotos y
descripciones"** — salida: familia, tipo (subfamilia/tribu) y especie, con fuente citada.

## Estado medido (12/2026)

| Vía | Resultado |
| --- | --- |
| **Foto** (BioCLIP2 congelado + índice k-NN de 32.930 referencias / 4.145 taxones) | top-1 56,1% declarado ("6 de cada 10"), top-3 74-80% |
| Familia / género / especie (por nivel) | 98,6-99,3% / 84-94% / por candidatos+confirmación |
| **Clave guiada** (color, región, planta → familia → género → especie) | 9/9 pruebas |
| **Nombre** (científico o coloquial colombiano) | checklist 2021 (3.642 especies) citado |
| Banco de campo (fotos nunca vistas) | 8.219 consultas; familia 98,9%; confusión en parecidas registradas: 0% |

Honestidad por diseño: el agente **nunca afirma especie por foto** — ofrece hasta 3
candidatos, declara su tasa medida y pide confirmación (planta/región). Abstenerse es
comportamiento correcto, no falla.

## Cómo correr

Requiere Python 3.12 + `.venv` con onnxruntime, numpy, torch, transformers, open_clip.
Layout esperado: este repo y `Red-Abc-Datos` clonados lado a lado dentro de una carpeta
madre (el agente lee `../agente-datos/`).

```bash
# server de producción (web + API) en :8901
.venv/bin/python -m agente.servidor --root ../WebCloandaRedABC-COLOMBIA

# endpoints
#   POST /api/foto     {"imagen": "<base64>", "pista": "texto opcional", "sesion": "id"}
#   POST /api/pregunt  {"pregunta": "texto", "sesion": "id"}

# pruebas (23 checks)
.venv/bin/python tests/test_nucleo.py && .venv/bin/python tests/test_clave.py
```

## Arquitectura

```
agente/
  nucleo.py       fachada: responder() y responder_foto()
  vision.py       BioCLIP2 congelado (ONNX) + k-NN sobre tiles etiquetados
  recuperacion.py BM25 en español sobre el corpus RAG
  taxonomia.py    checklist 2021 por campos (nunca como texto)
  respuesta.py    compositor con cita por afirmación
  clave.py        clave guiada por preguntas
  descriptores.py reglas color/planta/altitud
  regiones.py     evidencia regional por departamento
  servidor.py     ThreadingHTTPServer con CORS
modelos/          bioclip2.onnx (congelado), fine_tuned.onnx (CLIP r2, respaldo),
                  tiles_embeds.npy + tiles_labels.json (índice), caches de embeddings
scripts/          ingestas (iNat/GBIF/web), pipelines de ronda, evaluaciones, banco
tests/            23 checks de comportamiento exacto
odd/              documentación ODD: tasks/, notas (rondas 1-11 con sus mediciones)
```

## Garantías (SPEC-Agente-Mariposas-RedABC.md)

- **S6 fuente única**: solo `agente-datos/` (checklist + corpus RAG) y la web de RedABC;
  si el dato no está, se dice. Prohibido inventar o usar fuentes externas.
- **Tono**: español claro, frases cortas, sin emojis ni humor, comprensible para tercera edad.
- **Fuera de tema / comercial**: derivación a los canales oficiales de RedABC.
- **Protocolo de foto**: acotar antes de juzgar; candidatos, no verdad única; abstención
  ante duda; nunca especie fuera del corpus.
