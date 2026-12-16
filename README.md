# Red-Abc-Agente-IA

Agente identificador de mariposas de Colombia para RedABC (redabc.org). Requisito único
del cliente: **"clasifica e identifica especies de mariposas colombianas: mediante fotos y
descripciones"** — salida: familia, tipo (subfamilia/tribu) y especie, con fuente citada.

## Estado medido (protocolo y fecha por métrica — corte 2026-12-15)

Índice en producción **v14**: BioCLIP2 ViT-L/14 congelado (bioclip2.onnx) + k-NN de
**32.930 referencias / 4.145 taxones** (12.228 foto-guía + 936 iNat + 5.773 GBIF Colombia
+ 5.032 GBIF museos; deduplicadas por similitud >0,9995). Fecha de despliegue: 2026-12-13.

| Métrica | Benchmark | Consultas | Protocolo | Resultado | Fecha |
| --- | --- | --- | --- | --- | --- |
| Foto top-1 (declarada al usuario: "6 de cada 10") | leave-one-out sobre el índice completo | 32.930 | consulta excluida a sí misma, hermanas presentes | 56,1% | 2026-12-13 |
| Foto top-1 / top-3 | benchmark fijo (pngs de clases con ≥2 pngs) | 11.376 | leave-one-out | 49,3% / 66,9% | 2026-12-13 (r9) |
| Foto top-1 / top-3 | campo (iNat ext2, leave-one-out) | 8.961 | consultas nunca vistas | 56,8% / 80,2% | 2026-12-13 (r9) |
| Foto top-1 / top-3 | museos (GBIF ext4, leave-one-out) | 5.032 | consultas nunca vistas | 69,3% / 85,9% | 2026-12-13 (r9) |
| Familia / género / especie (por nivel) | guía fija + campo + banco real | 11.376 + 8.961 + 8.211 | leave-one-out / banco nunca visto | familia 98,6-99,3% · género 84,3-94,1% · especie 49,3-57,2% (top-3 81,9%) | 2026-12-15 |
| Clave guiada | banco de casos | 9 | respuestas exactas | 9/9 | 2026-12-08 |
| Banco F-01..F-15 (conducta esperada) | casos con foto+pista reales | 11 ejecutables | POST real al server | 10/11 (F-13 parcial) | 2026-12-15 |
| Confusión en grupos parecidos registrados | fotos de campo nunca vistas | 58 | top-3 canónico | 0% dirigida | 2026-12-14 |

Referentes externos para calibrar expectativas (fotos verificadas): mejor app comercial 61%
top-1 a nivel especie (Royal Entomological Society, Antenna 50(1), 2026). El 90-95% alcanzable
es en el **flujo completo** (candidatos + confirmación), no en top-1 especie.

**Cifra taxonómica citada por el agente**: 3.642 especies según el Checklist of Colombian
Butterflies (Garwood, Huertas, Ríos-Málaver & Jaramillo, jun-2021) — la base estructurada de
este proyecto. **Nota de vigencia (verificada 2026-12-15)**: la propia lista se actualizó en
nov-2022 a **3.877 especies / 218 endémicas** (nota Instituto Humboldt, 2022-12-22) y
registros y especies nuevas siguen publicándose (p. ej. *Lymanopoda chysquyco*, Zootaxa
2025; *Emesis pacis*). La cifra hablada del agente es la versión del checklist que usa como
base (2021); actualizarla a la lista 2022+ requiere decisión del cliente (S11) y re-mapeo del
índice — documentado en `modelos/metrica.json → cifra_taxonomica`.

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
