# Red-Abc-Agente-IA

Agente identificador de mariposas de Colombia para RedABC (redabc.org). Requisito único
del cliente: **"clasifica e identifica especies de mariposas colombianas: mediante fotos y
descripciones"** — salida: familia, tipo (subfamilia/tribu) y especie, con fuente citada.

## Estado medido (protocolo y fecha por métrica — corte 2026-12-22)

Índice en producción **v17**: BioCLIP2 ViT-L/14 congelado (bioclip2.onnx) + k-NN de
**48.904 referencias / 4.093 taxones** (12.132 png guía + 936 ext_ + 8.961 ext2_ campo +
5.773 ext3_ campo + 5.032 ext4_ GBIF + 9.446 ext5_ GBIF profundo + 6.624 ext6_ vecinos iNat;
deduplicadas por similitud >0,9995). Las 4.093 etiquetas colapsan a **3.366 especies
canónicas** al deduplicar candidatos de foto. Fecha de despliegue: 2026-12-20.

### Candidatos de foto (protocolo de producción, leave-one-out)

`responder_foto` recupera k=50 vecinos crudos, canonicaliza con `_nombre_checklist` +
binomio de especie, suma votos ponderados `exp((s-s0)/0,01)` por especie (T5) y muestra
hasta 5 especies únicas (T7). Top-1/3/5 de producción por voto; la cobertura de
familia/género se mide sobre los 3 primeros candidatos:

| Benchmark | n | top-1 | top-3 | top-5 | familia top-1/3 | género top-1/3 |
| --- | --- | --- | --- | --- | --- | --- |
| Guía fija | 11.332 | 56,6% | 76,7% | 83,4% | 95,8 / 99,6 | 82,4 / 92,0 |
| Campo ext2 | 8.961 | 78,2% | 92,1% | 94,9% | 97,6 / 99,7 | 92,5 / 97,2 |
| Campo ext3 | 5.773 | 78,0% | 92,0% | 95,8% | 97,6 / 99,7 | 93,1 / 97,6 |
| GBIF ext4 | 5.032 | 77,6% | 93,2% | 96,0% | 97,9 / 99,8 | 92,5 / 97,9 |
| GBIF3 ext5 | 9.446 | 77,9% | 92,8% | 96,1% | 98,2 / 99,7 | 91,4 / 97,4 |
| Vecinos ext6 | 6.624 | 72,8% | 89,7% | 94,3% | 97,5 / 99,7 | 90,9 / 97,4 |

Tasa declarada al usuario: **60,2%** top-1 crudo LOO del índice completo ("6 de cada 10";
60,1-60,2% según desempate float32/float64 en 1.893 filas casi empatadas).
Etiqueta cruda top-1/3 en los mismos benchmarks: guía 49,3/67,2 · campo 57,0/80,6 · ext3
61,0/81,1 · ext4 69,4/86,2 · ext5 73,5/87,7 · vecinos 60,2/79,6.

### Flujo completo (candidatos + confirmación)

El 90-95% que interesa es el flujo completo, no top-1 especie. **Techo medido de candidatos**
(voto T5, producción muestra hasta 5 candidatos, T7): si la especie correcta está entre los
5 candidatos que devuelve producción y una confirmación ideal la elige, acierta 94,3-96,1% en
campo/ext3/ext4/ext5/vecinos; guía fija queda en 83,4%; ponderado total 92,5% (47.168
consultas) y ponderado sin guía 95,4% (35.836). Con el tope anterior de 3 candidatos era
92,0-93,2% en campo/ext3/ext4/ext5 (vecinos 89,7%, guía 76,7%, total 88,3% y sin guía
92,0%); el cambio T7 es aditivo: top-1 y top-3 no cambiaron. **No existe todavía un conjunto independiente de
confirmaciones etiquetadas**, y la evidencia de confirmación en el corpus es limitada (planta
hospedera 0,3% de las clases verdaderas del banco histórico; fila regional 84,0%; caracteres
regionales 47,3%, tras T9/T11). Por eso **no se declara 90-95% como acierto confirmado por usuario**: es
techo de candidatos con confirmación ideal, no una tasa de confirmación medida. Detalle
reproducible en `modelos/eval_flujo_confirmacion.json`.

**Confirmación simulada con evidencia de corpus (T9, `modelos/eval_confirmacion_flujo.json`)**:
la evidencia regional se amplió extrayendo de las tres guías nacionales (`fotoguia_2024.txt`,
`guia_hesp.txt`, `guia_lyca.txt`) la info `CO-código, altitud mes` de cada foto y la tabla
código→departamento de cada guía (sin fusionar tablas entre guías, código ambiguo `Rmo`
excluido, códigos con mayúsculas/minúsculas exactas). `agente-datos/data/caracteres_regionales.csv`
pasa de 1.472 a 3.847 filas (1.624 especies, 22 departamentos; las 1.472 filas legacy se
conservan idénticas) y `agente/regiones.py` añade los aliases de los departamentos nuevos.
Sobre las consultas LOO cuya especie verdadera tiene fila regional en el corpus (66,8% de
47.168; sin guía 66,3%; 67.135 ensayos de pista), la foto sola acierta top-1 75,5% (sin guía
80,1%) y el techo ideal top-5 es 94,0% (96,2%); la confirmación regional simulada con la regla
combinada de producción (intersección con las especies votadas por la foto, orden de foto,
fallback top-1) acierta 89,8% de los ensayos (variante solo top-5: 88,8%; sin guía 92,2/91,5%)
y retiene la especie verdadera en 98,9% (top-5: 95,1%). Frente a T8 la cobertura casi se
triplica (25,0% → 66,8%; 18.495 → 67.135 ensayos) y la tasa condicional baja de 93,9% a 89,8%
porque entran consultas más difíciles; la planta hospedera sigue cubriendo 0,6%. La pista se
deriva del corpus para la especie verdadera, así que es una **cota superior optimista** para un
usuario que acierta la pista, no una tasa de confirmación medida; el tercio restante de
consultas no tiene evidencia regional y sigue dependiendo del techo de candidatos. También se
corrigió `region_de_texto` para que los alias de región coincidan solo como palabra completa
(antes "calidad" -> Cali, "procesar" -> Cesar).

**Cobertura regional desde GBIF Colombia (T11, `modelos/eval_confirmacion_flujo.json`)**: se
consultaron las ocurrencias de GBIF.org para las 3.642 especies del checklist con match
estricto (EXACT, rango especie, mismo binomio; se rechazan matches a género o difusos) y
faceta por departamento (`country=CO&facet=stateProvince`). Respuestas crudas en
`agente-datos/raw/gbif_regional/` (excluidas de git; reproducibles con
`scripts/importar_gbif_regional.py`) y `agente-datos/data/regionales_gbif.csv` con 15.909
filas taxón-departamento (2.250 taxones, 33 departamentos; solo departamentos reconocidos,
incluidas grafías documentadas como `Boyaca` o `Bogota, District Capital`; provincias
extranjeras o desconocidas se descartan, no se adivinan). La cobertura regional sube de
66,8% a 88,0% de las consultas (392.642 ensayos, 9,46 por consulta), pero la confirmación
condicional BAJA: 84,7% de ensayos (84,3 top-5-only; 82,7%/82,1% por consulta con peso
igual) frente a 89,8%/88,2% de T9, y 5,12 especies retenidas por ensayo (antes 3,69). Un
proxy combinado (confirmación por consulta en cubiertas + foto top-1 en no cubiertas) queda
plano: 79,8% vs 80,6% de T9. La razón es honesta: una especie presente en muchos
departamentos da una pista menos discriminante en cualquiera de ellos. GBIF mejora el
filtro por región de la clave (todos los departamentos) y la evidencia regional del banco
histórico (fila regional 56,1% -> 84,0%; 2.663 taxones), pero NO mueve el objetivo de flujo
completo: es presencia de ocurrencias, no una señal de confirmación.

| Métrica | Benchmark | Consultas | Protocolo | Resultado | Fecha |
| --- | --- | --- | --- | --- | --- |
| Foto top-1 declarada ("6 de cada 10") | leave-one-out índice completo | 48.904 | etiqueta cruda | 60,2% | 2026-12-20 |
| Foto top-1/3/5 candidatos producción | seis benchmarks LOO | 47.168 | k=50 → voto ponderado por especie → máx 5 | tabla superior; ponderado 72,1 / 88,3 / 92,5 | 2026-12-21 |
| Flujo completo (techo de candidatos) | campo/ext3/ext4/ext5/vecinos | 35.836 | top-5 producción (voto T5, T7) | 94,3-96,1%; guía 83,4%; total 92,5% | 2026-12-21 |
| Confirmación simulada (región de corpus + GBIF) | consultas con región conocida (88,0% de 47.168) | 392.642 ensayos de pista | pista derivada para la especie verdadera; regla combinada de producción | foto top-1 73,9% -> 84,7% top-1 por ensayo / 82,7% por consulta; techo top-5 93,4% (cota superior optimista; T9 con 66,8%: 89,8%/88,2%) | 2026-12-23 |
| Barrido T5 de retrieval (17 variantes + baseline raw) | seis benchmarks LOO | 47.168 | baseline v17 exacto + transforms | voto top-50 T=0,01: +0,3 pooled top-3, +0,4 same-5, +0,6 top-1, sin regresiones; centering/whitening/PCA/QE/DBA pierden | 2026-12-20 |
| Flujo completo con confirmación de usuario | — | — | sin conjunto etiquetado | NO MEDIBLE aún | 2026-12-21 |
| Banco histórico re-puntuado | 9.620 filas (imágenes ya no locales) | 9.619 | top-3 almacenado + canon actual | 62,9 / 71,3% (sin Commons 72,6 / 81,9%) | 2026-12-18 |
| Clave guiada | banco de casos | 9 | respuestas exactas | 9/9 | 2026-12-08 |
| Banco F-01..F-15 (conducta esperada) | casos con foto+pista reales | 13 ejecutables | POST real al server | 9/13 (3 limitación, 1 parcial) | 2026-12-20 |
| Confusión en grupos parecidos registrados | fotos de campo nunca vistas | 58 | top-3 canónico | 0% dirigida | 2026-12-14 |

Barrido T5 (`modelos/eval_mejoras_recuperacion.json`, 17 variantes + baseline raw, 3 hilos): centering, remoción
de PCs, whitening, PCA-256, query expansion y DBA no mejoran (pierden 0,1-4,8 pt top-3);
CSLS suma +0,3 pooled pero cae 0,4 en web top-3; el voto ponderado sobre top-50 con T=0,01
sube en los 6 benchmarks sin caídas y se desplegó (k=50, `especies_por_voto`).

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

Honestidad por diseño: el agente **nunca afirma especie por foto** — ofrece hasta 5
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
