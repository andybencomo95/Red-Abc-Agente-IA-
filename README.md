# Red-Abc-Agente-IA

Agente identificador de mariposas de Colombia para RedABC (redabc.org). Requisito único
del cliente: **"clasifica e identifica especies de mariposas colombianas: mediante fotos y
descripciones"** — salida: familia, tipo (subfamilia/tribu) y especie, con fuente citada.

## Estado medido (protocolo y fecha por métrica — corte 2026-12-20)

Índice en producción **v17**: BioCLIP2 ViT-L/14 congelado (bioclip2.onnx) + k-NN de
**48.904 referencias / 4.093 taxones** (12.132 png guía + 936 ext_ + 8.961 ext2_ campo +
5.773 ext3_ campo + 5.032 ext4_ GBIF + 9.446 ext5_ GBIF profundo + 6.624 ext6_ vecinos iNat;
deduplicadas por similitud >0,9995). Las 4.093 etiquetas colapsan a **3.366 especies
canónicas** al deduplicar candidatos de foto. Fecha de despliegue: 2026-12-20.

### Candidatos de foto (protocolo de producción, leave-one-out)

`responder_foto` recupera k=20 vecinos, canonicaliza con `_nombre_checklist` + binomio de
especie y muestra hasta 3 especies únicas. Top-1/3/5 de candidatos canónicos y cobertura de
familia/género de esos candidatos:

| Benchmark | n | top-1 | top-3 | top-5 | familia top-1/3 | género top-1/3 |
| --- | --- | --- | --- | --- | --- | --- |
| Guía fija | 11.332 | 55,5% | 76,2% | 82,7% | 95,5 / 99,5 | 81,7 / 92,1 |
| Campo ext2 | 8.961 | 78,1% | 91,9% | 94,9% | 97,4 / 99,8 | 92,5 / 97,1 |
| Campo ext3 | 5.773 | 77,8% | 91,6% | 95,3% | 97,3 / 99,7 | 92,5 / 97,7 |
| GBIF ext4 | 5.032 | 76,4% | 92,9% | 95,9% | 97,9 / 99,8 | 92,3 / 97,9 |
| GBIF3 ext5 | 9.446 | 77,1% | 92,5% | 95,8% | 97,9 / 99,8 | 91,2 / 97,4 |
| Vecinos ext6 | 6.624 | 72,6% | 89,4% | 94,1% | 97,1 / 99,7 | 90,5 / 97,4 |

Tasa declarada al usuario: **60,2%** top-1 crudo LOO del índice completo ("6 de cada 10";
60,1-60,2% según desempate float32/float64 en 1.893 filas casi empatadas).
Etiqueta cruda top-1/3 en los mismos benchmarks: guía 49,3/67,2 · campo 57,0/80,6 · ext3
61,0/81,1 · ext4 69,4/86,2 · ext5 73,5/87,7 · vecinos 60,2/79,6.

### Flujo completo (candidatos + confirmación)

El 90-95% que interesa es el flujo completo, no top-1 especie. **Techo medido de candidatos**:
si la especie correcta está entre los 3 candidatos que devuelve producción y una confirmación
ideal la elige, acierta 91,5-92,9% en campo/ext3/ext4/ext5 (top-3 canónico 91,6-92,9%);
vecinos ext6 queda en 89,4%; guía fija en 76,2%; ponderado total 87,9% (47.168 consultas) y
ponderado sin guía 91,6% (35.836). **No existe todavía un conjunto independiente de
confirmaciones etiquetadas**, y la evidencia de confirmación en el corpus es escasa (planta
hospedera 0,3% de las clases verdaderas del banco histórico; fila regional 18,2%; caracteres
regionales 8,2%). Por eso **no se declara 90-95% como acierto confirmado por usuario**: es
techo de candidatos con confirmación ideal, no una tasa de confirmación medida. Detalle
reproducible en `modelos/eval_flujo_confirmacion.json`.

| Métrica | Benchmark | Consultas | Protocolo | Resultado | Fecha |
| --- | --- | --- | --- | --- | --- |
| Foto top-1 declarada ("6 de cada 10") | leave-one-out índice completo | 48.904 | etiqueta cruda | 60,2% | 2026-12-20 |
| Foto top-1/3/5 candidatos producción | seis benchmarks LOO | 47.168 | k=20 → especie única → máx 3 | tabla superior; ponderado 71,5 / 87,9 / 92,2 | 2026-12-20 |
| Flujo completo (techo de candidatos) | campo/ext3/ext4/ext5 | 29.212 | top-3 canónico | 92,2%; guía 76,2%; vecinos 89,4%; total 87,9% | 2026-12-20 |
| Flujo completo con confirmación de usuario | — | — | sin conjunto etiquetado | NO MEDIBLE aún | 2026-12-20 |
| Banco histórico re-puntuado | 9.620 filas (imágenes ya no locales) | 9.619 | top-3 almacenado + canon actual | 62,9 / 71,3% (sin Commons 72,6 / 81,9%) | 2026-12-18 |
| Clave guiada | banco de casos | 9 | respuestas exactas | 9/9 | 2026-12-08 |
| Banco F-01..F-15 (conducta esperada) | casos con foto+pista reales | 13 ejecutables | POST real al server | 9/13 (3 limitación, 1 parcial) | 2026-12-20 |
| Confusión en grupos parecidos registrados | fotos de campo nunca vistas | 58 | top-3 canónico | 0% dirigida | 2026-12-14 |

Referentes externos para calibrar expectativas (fotos verificadas): mejor app comercial 61%
top-1 a nivel especie (Royal Entomological Society, Antenna 50(1), 2026). El 90-95% alcanzable
es en el **flujo completo** (candidatos + confirmación), no en top-1 especie; hoy está medido
como techo de candidatos, no como acierto de usuario confirmado.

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

# pruebas (22 checks: 13 núcleo + 9 clave; pruebas enfocadas por argv: fotodedup,
# fototres, lookalikecola, fotosubespecie, fotosinonimos)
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
tests/            22 checks de comportamiento exacto
odd/              documentación ODD: tasks/, notas (rondas 1-11 con sus mediciones)
```

## Garantías (SPEC-Agente-Mariposas-RedABC.md)

- **S6 fuente única**: solo `agente-datos/` (checklist + corpus RAG) y la web de RedABC;
  si el dato no está, se dice. Prohibido inventar o usar fuentes externas.
- **Tono**: español claro, frases cortas, sin emojis ni humor, comprensible para tercera edad.
- **Fuera de tema / comercial**: derivación a los canales oficiales de RedABC.
- **Protocolo de foto**: acotar antes de juzgar; candidatos, no verdad única; abstención
  ante duda; nunca especie fuera del corpus.
