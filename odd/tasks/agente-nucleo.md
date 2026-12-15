# Feature: núcleo del agente (recuperación + taxonomía + respuesta citada)

Dos a tres líneas: primera unidad de código del agente de mariposas para RedABC. Recupera sobre el
corpus ya preparado, clasifica por nombre contra el checklist 2021 y compone respuestas en español
claro con cita obligatoria. Sin dependencias externas ni APIs: Python estándar, verificable y
determinista.

## Specs (del documento SPEC-Agente-Mariposas-RedABC.md, raíz del proyecto)

- S1/S2: tono amable y proactivo, **sin emojis y sin humor**, frases cortas, una idea por frase,
  palabras simples, siempre en español.
- S5: respuestas precisas, con fuente citada; si no es segura, pide aclaración en lugar de adivinar.
- S6: **fuente única** — sólo `agente-datos/` (corpus RAG + checklist) y la web cosechada de
  RedABC. Si el dato no está, se dice explícitamente. Prohibido inventar o usar fuentes externas.
- S8/S14: fuera de tema o comercial → derivar con los canales oficiales (WhatsApp 3138367385,
  centro.desarrollo.tecnológico.zizua@redabc.org, 607 6839843).
- S11: la cifra oficial es 3.642 especies (checklist 2021) citando la fuente.
- S3(a): por nombre → clasificación (familia, subfamilia, tribu, rango, endémica).

## Tasks

- T1 — Recuperación (`agente/recuperacion.py`): BM25 en español sobre el corpus; estable y
  determinista. Entrada: `../agente-datos/rag/corpus.jsonl`. Salida: chunks ordenados con score.
- T2 — Taxonomía (`agente/taxonomia.py`): lookup en `../agente-datos/data/checklist_2021.csv`;
  por nombre científico o coloquial (glosario) devuelve familia/subfamilia/tribu/rango/endémica/
  página de la fuente; por género lista especies del checklist.
- T3 — Compositor (`agente/respuesta.py`): arma la respuesta final en español con cita por
  afirmación; abstention cuando no hay soporte; redirección amable para comercial/fuera de tema.
- T4 — Pruebas (`tests/test_nucleo.py`): cubren las reglas anteriores con aserciones sobre
  salidas exactas (ver "Casos de prueba").

## Casos de prueba (mínimo)

1. "¿Cuántas especies de mariposas hay en Colombia?" → contiene "3.642" y la cita del checklist.
2. "¿Qué es una Siproeta stelenes?" → familia Nymphalidae + hospederas + cita.
3. "¿Cuál es el precio de la mariposa monarca?" → redirección a canales oficiales, sin precio.
4. "¿Quién ganó el partido de ayer?" → fuera de tema + canales oficiales.
5. "Háblame de Xyzzy inexistente" → declara que no está en el corpus; no inventa.
6. "¿Cuántas especies endémicas hay?" → 289 citando el Anexo 1 del checklist.
7. Clasificar por nombre común del glosario (p. ej. "casco de vaca") → reconoce Danaus plexippus.
8. Respuesta con foto-quality/ambigüedad: pide aclaración en lugar de adivinar.

## Log

- L1 (usuario): "ya es el nuevo dia empezamos" → inicio del proyecto; primera unidad T1-T4.- L2 (usuario): dia 2 - T1-T4 ejecutados inline (worker fallo por cuota otra vez):
  agente/{recuperacion,taxonomia,respuesta,nucleo}.py + tests/test_nucleo.py 12/12 PASS.
  Commit 8d416b6 en rama feature/agente-nucleo. Incluye faceta (hospedera/habitat) con cita,
  correccion de errores de tipeo por distancia de edicion con aclaracion, ruteo comercial,
  fuera-de-tema y abstencion. Nota: el repo git quedo con raiz en la carpeta paraguas.
- L3 (usuario, CAMBIO DE ALCANCE): "la empresa me dio instruciones para modificar el agente lo
  unico mas importante es que el agente logre identificar familias,tipo ,especie. lo de responder
  preguntas y interactuar con usuarios teniendo personalidad y demas ya no importa elimina
  eso...nos centraremos en : familias,tipo ,especie" -> el agente se reduce a IDENTIFICACION:
  nombre/clave/foto -> familia, tipo (subfamilia/tribu) y especie. Se eliminan: cortesias,
  personalidad, respuestas de contenido web, facetas de habitat/planta, conteos. Permanecen:
  citacion de fuentes (S6), foto honesta, clave guiada, canales en el mensaje de alcance.

- L4 (usuario, ALCANCE DEFINITIVO): "Ingenieria de requisitos Agente IA - clasifica e identifica
  especies de mariposas colombianas: mediante fotos y descripciones" -> requisito unico y
  definitivo; implementacion ya verificada (foto S3c + nombre S3a + clave/descriptores S3b).

- L5 (ronda 6 nomenclatura, 2026-12): los 31 casos requiere_revision de
  equivalencias_nomenclatura.csv quedaron resueltos: 28 confirmados con
  evidencia externa (+20 BOA, +8 GBIF/NCBI/Wikispecies/Zenodo/IRMNG) y 3 pares
  falsos por epíteto/homonimia deshechos (Autochton reducta M&B 1919,
  Euptychoides albofasciata Hewitson 1869, Themone poecila Bates 1868: taxas
  reales de la guía ausentes del checklist, documentados en
  agente-datos/notas/paquete-curador-ronda6.md). CSV final: 265/268
  confirmados (99%), 0 requiere_revision. fotoguia_indice.csv: +28 enlaces
  via_equivalencia (278 total), revisar_nomenclatura 42->11. Xeniades pteras
  se enlaza a la especie #882 Xeniades chalestra (el checklist la trata como
  subespecie X. chalestra pteras Godman, 1900, fila de subespecies #329;
  enlazar al número de subespecie rompería la resolución 1:1 contra la sección
  especies que hace agente/nucleo.py). Los números del checklist se repiten
  entre secciones (especies/subespecies/endemicas/posibles): todo enlace debe
  apuntar a una fila de la sección especies. Tests: 22/22 (13 nucleo + 9 clave).
