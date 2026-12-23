# Nota — ruta por foto (S3c): medición honesta y decisión pendiente

## Lo que se hizo

Prototipo local (`agente/vision.py`): descriptores de color y textura (recorte central, retícula
8×8, histograma de tono, histograma de gradientes) sobre las 219 fotos etiquetadas de la
foto-guía, con similitud coseno. Sin red, sin modelos externos: todo PIL + numpy.

## Lo que midió (leave-one-out sobre las 219 fotos)

| Versión del descriptor | top-1 | top-5 |
| --- | --- | --- |
| Color básico (retícula 6×6) | 5,5% | 12,8% |
| + recorte central y textura | 6,4% | 17,4% |

Calibración del umbral (precisión sobre las fotos cuya mejor coincidencia lo supera):

| Umbral | Cobertura | Precisión |
| --- | --- | --- |
| 0,90 | 198/219 | 7% |
| 0,95 | 92/219 | 10% |
| 0,97 | 23/219 | 17% |
| 0,98 | 6/219 | 67% |

## Conclusión

Con descriptores clásicos la ruta por foto **no alcanza precisión útil**: a umbral razonable la
precisión ronda el 10%, muy por debajo del 61% a nivel especie que mide el mejor producto
comercial (Royal Entomological Society, 2026). Por eso el agente **abstiene** cuando recibe una
foto: lo dice, pide describir color/tamaño/región/planta y ofrece la clave guiada. No se finge
reconocimiento (S6).

## Decisión pendiente (del usuario)

1. **Modelo de visión local** (p. ej. CLIP/ONNX instalado en `.venv`): coherente con S6 (nada
   externo) y con los 219 tiles etiquetados para validar. Costo: instalación pesada.
2. **API de visión externa**: contradice S6 tal como está escrito; requeriría una revisión
   explícita de la spec por el usuario.
3. **Posponer la foto** y profundizar la clave guiada por descripción (ya funciona y está
   verificada con 15/15 del banco).

Recomendación del implementador: opción 1 si el proyecto sigue la regla de fuente única; la 3
como paso intermedio mientras se decide.
---

## Segunda fase: modelo CLIP local (decisión del usuario: modelo local)

Se instaló `.venv` (Python 3.12) con `onnxruntime` y el codificador de visión CLIP
cuantizado (`Xenova/clip-vit-base-patch32`, 89 MB) en `modelos/clip_vision_quant.onnx`.
La ruta (`agente/vision.py`) compara el embedding de la foto consultada contra los embeddings
de las 219 fotos etiquetadas (cacheados en `modelos/tiles_embeds.npy`).

Medición leave-one-out sobre las 219 fotos:

| Métrica | Descriptores clásicos | CLIP local |
| --- | --- | --- |
| top-1 | 6,4% | **30,1%** |
| top-5 | 17,4% | **55,3%** |

Calibrado el umbral: la similitud NO discrimina (precisión 30% arbitrariamente entre 0,70 y
0,85), así que el agente **no** usa umbral para afirmar: devuelve hasta 3 candidatos, declara
la tasa de acierto (3 de 10 a la primera) y pide confirmación por planta hospedera, región o
la clave guiada. Verificado con una foto real: devuelve el taxón correcto primero.

Pendiente del modelo: con una sola foto por especie el techo es bajo; el ciclo 2 debe sumar
fotos por especie (la guía tiene 3.899 taxones indexados) y combinar foto + descriptores.

---

## Ciclo 2: más fotos y foto + pista

Se amplió el índice de 219 a **663 fotos etiquetadas (205 taxones)** con las páginas de los
géneros del banco (Morpho, Caligo, Siproeta, Colobura, Hamadryas, Mechanitis, Danaus,
Heliconius). Medido leave-one-out: **top-1 17,8%, top-5 38,6%**.

Dato honesto: ampliar la referencia **bajó** el top-1 (de 30,1%) porque ahora las especies
parecidas también están representadas y compiten. Es la realidad de 3.000+ especies parecidas, y
confirma el diseño de candidatos + clave en vez de verdad única.

Nueva capacidad: `responder_foto(pista=...)` cruza los candidatos de la foto con las reglas de
descriptores (planta hospedera, altitud). Cuando coinciden, la respuesta lo dice y sube la
confianza; si no, mantiene el encuadre honesto. La tasa de acierto ya no está escrita a mano: se
mide (`-m agente.vision`) y se guarda en `modelos/metrica.json`, y el mensaje la declara
("acierta 2 de cada 10 veces a la primera").

Pruebas puntuales: 3 fotos al azar devolvieron el taxón correcto primero; combinación
verificada con Caligo atreus + Heliconia y Colobura dirce + Cecropia.

---

## Ciclo 6: evaluación honesta (y una trampa evitada)

Se intentó medir la ruta combinada de extremo a extremo consultando fotos del propio índice:
la foto consultada **estaba incluida** en el índice, así que su vecino más cercano era ella
misma (similitud 1,0) y la medición era inválida (dio 101/101, imposible).

**Número honesto que se declara al usuario**: el *leave-one-out* de `agente/vision.py`
(excluye la foto consultada del índice): **top-1 17,8%, top-5 38,6%** sobre 663 fotos / 205
taxones. Ese escenario sí representa el uso real: el usuario trae una foto nueva y el índice
tiene las fotos de la guía.

Pendiente para medir el cruce de señales con rigor: un conjunto de validación con fotos
*disjuntas* por especie (dorsal/ventral de la misma página sirven: una entra al índice y la otra
se consulta). Queda anotado como tarea de datos, no como resultado.


## Arranque en frío (cycle 6b): la similitud NO detecta "no la conozco"

Medición nueva (`evaluar_frio()`): para 101 especies con al menos 3 fotos, se consulta una foto
suya contra el índice **sin ninguna foto de su especie** (escenario real: el usuario trae una
especie que el índice no cubre). Resultado: **202/202 consultas con similitud por encima del
umbral 0,82**, con mediana de similitud incorrecta 0,943 — prácticamente igual a la de los
aciertos (0,947).

Consecuencia de diseño (ya implementada): el agente **nunca** afirma la especie por similitud;
ofrece hasta 3 candidatos y pide confirmación. La mitigación real es la cobertura del índice:
extraer más páginas de la guía (3.899 taxones disponibles) reduce la frecuencia del arranque en
frío. Queda como siguiente ciclo de datos.


## Ampliación de cobertura (cycle 7)

Índice llevado de 663 fotos / 205 taxones a **1.647 fotos / 463 taxones** (85 páginas nuevas).
Leave-one-out: top-1 18,3%, top-5 37,6% — la precisión por especie **no mejora** con más fotos
(como se predijo: el techo está en la semejanza entre especies). Arranque en frío: 262 especies
consultadas, 524/524 con similitud sobre el umbral (0,941 de mediana incorrecta). Es decir: la
cobertura baja la *frecuencia* del arranque en frío (463 de 3.642 especies = 12,7% del catálogo),
pero no lo detecta. El diseño (nunca afirmar, candidatos + confirmación) sigue siendo la única
protección, y la ampliación es la mitigación estadística.


## Prueba de campo (del usuario) y correcciones

El usuario probó el agente en el clon y reportó tres cosas:

1. **"hola" caía en fuera-de-tema** — defecto de conversación. Corregido: ahora saludos,
   agradecimientos y despedidas se detectan antes de cualquier filtro (con manejo de signos:
   "Hola!", "buenas tardes"). Durante la corrección se encontró un bug propio: se pasaba
   `re.IGNORECASE` como argumento posicional de `Pattern.match()`, que es la *posición* de
   inicio — corría el matching dos caracteros más adelante y por eso "hola" no matcheaba.
2. **La foto de *Phoebis philea* devolvía especies de otras familias** — la especie no estaba en
   el índice de fotos. Acción: se extrajeron 26 páginas de Pieridae y el índice pasó a
   **1.956 fotos / 572 taxones**; ahora *Phoebis philea* es el primer candidato de su propia foto.
3. **Pedido de producto**: que el agente esté en toda la web con un ícono de robot flotante, no en
   una página aparte. Implementado: `web/flotante.js` (botón flotante + panel con texto, foto y
   pista) inyectado en las 9 páginas de contenido del espejo; el servidor los sirve junto a la
   API en el mismo origen (`--root`).

Tasa declarada al usuario: 2 de cada 10 a la primera (medición leave-one-out).


## Validación disjoint (ciclo 7b): la métrica de despliegue confirmada

Escenario real medido (`evaluar_despliegue()`): cada foto se consulta contra el índice **sin esa
foto exacta pero con sus hermanas de especie** (el usuario trae una foto nueva de una especie que
sí está en el índice). Resultado sobre 1.842 consultas / 458 especies con ≥2 fotos:

| Métrica | Valor |
| --- | --- |
| top-1 | 17,8% |
| top-3 | 30,6% |
| top-5 | 37,4% |
| similitud del correcto (mediana) | 0,946 |
| similitud del incorrecto (mediana) | 0,941 |

**Conclusión**: idéntico al leave-one-out — las fotos hermanas **no** ayudan. Un CLIP genérico no
separa mariposas colombianas al nivel de especie (las similitudes dentro y entre especies son
indistinguibles). El diseño (candidatos + tasa declarada + confirmación por planta/región/clave)
sigue siendo el comportamiento correcto, y la vía para subir el número es un modelo entrenado en
este dominio (fine-tuning con las fotos etiquetadas), no más fotos genéricas.

---

## Sonda lineal probada y descartada (ciclo 7c)

Se probó un clasificador lineal (ridge regression sobre los embeddings CLIP, cerrado y
determinista) entrenado solo con nuestras fotos etiquetadas, con validación 5-fold:

| Clasificador | top-1 | top-3 |
| --- | --- | --- |
| k-NN coseno (actual) | 17,8% | ~31% |
| ridge λ=0,1 | 18,6% | 32,7% |
| ridge λ=1,0 | 14,9% | 27,7% |
| nearest-class-mean | (bug de índices, no comparable) | — |

Con ~3,4 fotos por clase y 572 clases, el sondeo lineal **no supera** al k-NN. Conclusión: el
techo está en el codificador genérico (CLIP base), no en el clasificador. La única palanca real
para subir el 17-19% es el **fine-tuning del codificador** con las fotos etiquetadas (decisión
pendiente del usuario; cómputo mayor). La ruta por foto se queda con k-NN + candidatos +
confirmación, que es honesta y ya implementada.


## Ciclo 8: FINE-TUNING — la apuesta salió (34% top-1 en despliegue)

Entrenamiento (`scripts/entrenar_foto.py`, PyTorch CPU): solo los bloques 10-11 del codificador +
post_layernorm + cabeza nueva de 572 clases; 1.727 fotos train / 229 test estratificadas,
augmentación (recorte aleatorio, espejo), 12 épocas a ~120 s = 25 min; mejor época guardada por
top-1 de hold-out (época 12: 43,2% top-1 / 64,2% top-3 sobre el hold-out).

Exportado a ONNX (`modelos/fine_tuned.onnx`, 333 MB, mismo contrato pixel_values → image_embeds)
y medido con onnxruntime sobre TODAS las fotos etiquetadas:

| Métrica de despliegue | CLIP base | CLIP fine-tuned |
| --- | --- | --- |
| top-1 | 17,8% | **34,0%** |
| top-3 | 30,6% | **52,8%** |
| top-5 | 37,4% | **62,1%** |

vision.py carga `fine_tuned.onnx` cuando existe (fallback al cuantizado base) y el índice fue
reconstruido (embeddings 768-d). La tasa declarada al usuario ahora sale de `metrica.json`
(0,32 → "acierta 3 de cada 10 veces a la primera"). El encuadre de honestidad no cambia: son
candidatos, no verdad única.


## Ronda 2 del fine-tuning: cobertura masiva (ciclo 8b)

Índice ampliado a **12.228 fotos / 3.761 taxones** (todas las páginas de los taxones con registro
en el checklist: 61,7% del catálogo). Reentrenado con el mismo régimen (8 épocas, ~2 h CPU).

| Generación | Clases | Hold-out top-1 | Despliegue top-1 | top-3 | top-5 |
| --- | --- | --- | --- | --- | --- |
| CLIP base (k-NN) | 572 | — | 17,8% | 30,6% | 37,4% |
| Fine-tuned r1 | 572 | 43,2% | 34,0% | 52,8% | 62,1% |
| **Fine-tuned r2** | **3.761** | **41,4%** | **35,2%** | **51,4%** | **58,9%** |

La exactitud por consulta se mantiene (~35%) **multiplicando por 6,5 las clases identificables**:
el arranque en frío baja de 84% a ~15% de especies sin referencia. Hold-out no comparable entre
rondas (distinto número de clases); el despliegue sí: 35,2% sobre 11.376 consultas.

Servidor v9 en producción con la ronda 2. Verificado en vivo: 4 fotos al azar → 4/4 aciertos
top-1 (Milanion leucaspis, Pyrisitia leuce athalia, Lamprospilus draudti, Eunica carias carias).
Tasa declarada actualizada desde metrica.json: "acierta 3 de cada 10 veces a la primera".

## Ronda 3 del fine-tuning: mejor hold-out, PEOR despliegue — se mantiene la ronda 2

Régimen mejorado (14 épocas en vez de 8, decay coseno del LR, label smoothing 0,1; mismos
bloques 10-11 y semilla 7 → mismo split): entrenamiento ~3,1 h. Hold-out mejoró:

| Generación | Hold-out top-1 | Despliegue top-1 | top-3 | top-5 |
| --- | --- | --- | --- | --- |
| Fine-tuned r2 (en producción) | 41,4% | **35,2%** | **51,4%** | **58,9%** |
| Fine-tuned r3 | **42,4%** | 34,1% | 49,8% | 57,1% |

El despliegue de r3 es ~2,4 desvíos estándar por debajo de r2 sobre 11.376 consultas (no es
ruido). Lectura: la cabeza clasificadora mejoró, pero los EMBEDDINGS que usa el k-NN coseno
quedaron un pelo peores (hipótesis: el LR coseno que muere en 0 colapsa variedad direccional en
las últimas épocas). Decisión aplicada según regla acordada: NO desplegar r3; restaurar r2
(verificado por md5). Artefactos: r3 archivado en modelos/fine_tuned_r3.{pt,onnx} y
fine_tuning_resultado_r3.json; r2 respaldado en modelos/fine_tuned_r2.{pt,onnx}.

Consecuencia de diseño: con las 12.228 fotos de la guía ya exprimidas (r2/r3 divergen menos de
1,5 pt en cualquier dirección), la palanca que queda no es el régimen de entrenamiento sino los
DATOS: ronda 4 con fotos externas (iNaturalist/fuentes abiertas con licencia CC, mapeadas al
checklist) — aprobado por el usuario para ENTRENAMIENTO (las respuestas siguen citando sólo
agente-datos). Quedan además dos medidos baratos pendientes: cruce foto+pistas con validación
disjunta y re-medición del arranque en frío con embeddings fine-tuned.

## Ronda 4: +1.532 fotos externas (iNaturalist) — y ronda 5: más datos HICIERON PEOR el modelo

Ingesta (scripts/ingestar_fotos_externas.py, reanudable, con manifiesto de licencias):
1.052 especies sin cobertura intentadas, 385 con fotos, 1.532 fotos CC (1.249 cc-by-nc,
262 cc-by, 10 cc0, 11 cc-by-sa; sin ND). 668 especies (andinas/raras) no tienen foto pública
research-grade en Colombia: para ellas el arranque en frío sigue siendo esperable. Trampa
corregida: las especies movidas de género ya estaban cubiertas por tiles bajo el género
anterior (columna genero_anterior del checklist). Índice: 3.761 -> 4.145 clases,
12.228 -> 13.760 fotos (fotos ext_ copiadas a tiles/; entrenar/exportar aceptan jpg).

Ronda 5 (misma receta de r2, 8 épocas, sobre los datos ampliados, ~2,1 h): hold-out 38,7%
(no comparable: 4.145 clases). El despliegue lo decide:

| Evaluación | Ronda 2 | Ronda 5 |
| --- | --- | --- |
| Despliegue total (r5: 12.823 consultas, incluye ext_) | 35,2% top-1 | 34,6% top-1 |
| **Sólo tiles originales (11.376 consultas, mismo benchmark)** | **35,2%** | **31,8%** |

La caída de r5 en el benchmark original (−3,4 pt, ~7 s.d.) es concluyente: mezclar el dominio
"foto de guía" con el dominio "foto de campo de teléfono" en un solo fine-tune DAÑA el modelo
sobre las consultas del índice principal. Regla aplicada: NO se despliega r5; r2 restaurada
(verificada por md5) y archivada como fine_tuned_r5.{pt,onnx}. Los datos externos quedan en
tiles/ (útiles para el futuro) y en externas/ con su manifiesto.

Opciones reales para la ronda 6 (decisión pendiente del usuario):
1. Índices separados por dominio: r2 para consultas tipo guía + un índice propio para fotos
   de campo (las ext_), con enrutamiento o promedio de candidatos.
2. Filtrar ext_ con más rigor antes de reintentar (una sola mariposa, dorsal, buena calidad).
3. En lugar de fotos externas: augmentación fuerte de los tiles propios (recortes, brillo,
   fondo) para simular fotos de campo sin cambiar la distribución de clases.
4. Los dos medidos baratos pendientes (cruce foto+pistas, arranque en frío con r2).

## Ronda 6: el filtro ayudó pero reentrenar sigue dañando — GANA el índice ampliado con r2

El usuario eligió "filtrar ext_ y reintentar". Filtro con embeddings de r2 (autoconsistencia
por especie: descarte si sim-al-centroide < mediana−0,15 o < 0,55; tope 3/especie;
validado visualmente: descartadas = fotos irreconocibles, guardadas límite = identificables).
936/1.532 guardadas (manifiesto en externas/filtro_externas.csv). Ronda 6 = receta r2 sobre
13.164 fotos / 4.145 clases (~1,9 h):

| Evaluación | Ronda 2 | Ronda 5 (ext_ sin filtrar) | Ronda 6 (ext_ filtradas) | **R2 + índice ampliado** |
| --- | --- | --- | --- | --- |
| Benchmark fijo (11.376 consultas, sólo tiles) | **35,2%** | 31,8% | 32,4% | **35,2%** |
| top-3 mismo benchmark | **51,4%** | 48,0% | 48,4% | 51,3% |

Conclusión doble y clara: (1) reentrenar con ext_ daña el modelo EVEN filtradas (−2,8 pt);
(2) usar las ext_ como REFERENCIAS del k-NN con embeddings de r2 no cuesta NADA (35,2%
idéntico; −0,1 pt en top-3 = ruido) y añade 384 especies identificables (3.761 -> 4.145
clases; el arranque en frío baja de 1.068 a ~684 especies sin referencia).

**Despliegue**: modelo r2 (restaurado, md5 verificado) + índice reconstruido con 13.164
referencias (12.228 tiles + 936 ext_ con embeddings de r2). metrica.json regenerada por
`python -m agente.vision --construir`. Los modelos r3/r5/r6 quedan archivados en
modelos/fine_tuned_r{3,5,6}.{pt,onnx} como evidencia. Lección: con un codificador entrenado,
el índice es la palanca segura para COBERTURA; el reentrenamiento con datos fuera de dominio
es la palanca equivocada para exactitud.

## Ronda 7: más referencias por clase (hasta 8) — GANA también en fotos de campo

Barrido iNat v2 (`scripts/ingestar_v2.py`, reanudable, fotos large 1024 px, descargas
paralelas con tope duro 45 s/25 MB): 9.393 fotos CC nuevas en 2.554 clases. Filtro de
autoconsistencia con embeddings r2 (misma regla de ronda 6): 8.961 guardadas / 432
descartadas (filtro_v2.csv) -> tiles/ como ext2_*. Índice reconstruido: 22.125 referencias,
4.145 taxones. Correcciones de proceso: el primer intento de ingesta quedó 4 h pegado en una
descarga goteante (leer el original completo en un solo read() evita que el timeout salte);
el primer benchmark de ronda 7 corrió con 11.745 consultas por contar clases con >=2
referencias de cualquier tipo — el benchmark congelado cuenta >=2 pngs (11.376).

| Medida | índice v10 (13.164) | **índice ronda 7 (22.125)** |
| --- | --- | --- |
| Benchmark fijo 11.376 consultas (top-1/top-3/top-5) | 35,2 / 51,4 / 57,4 | **35,5 / 51,7 / 59,3** |
| Fotos de campo (8.961 ext2, leave-one-out, top-1/top-3) | — | **40,9 / 56,1** |
| Tasa declarada (leave-one-out 22.125, top-1/top-5) | 33,6 / 55,0 | **38,0 / 59,4** |

Hallazgo central: las fotos de campo se reconocen MEJOR que las de guía (40,9% vs 35,5%):
con hermanas de campo en el índice, una foto real encuentra vecinos de su propio dominio.
Esto mide directamente el caso de uso real del agente. Declarado al usuario: "4 de cada 10"
(tasa_top1 0,38). Decisiones pendientes con este número: cambio de esqueleto (DINOv2,
reconocimiento fino-grano) y medidas baratas (cruce foto+pistas, arranque en frío).

## Fase 2: investigación quirúrgica hacia 90-95% (mediciones, no opiniones)

Contexto: SIN GPU (8 núcleos CPU, 15 GB RAM). Literatura levantada: BioCLIP2 (ViT-L/14
entrenado con 1,17 M fotos de Lepidoptera) congelado + cabeza simple logra 83,9% top-1 /
95,8% top-5 sobre 6.687 especies globales (192.570 fotos de prueba, HF mohammedelabbas);
prior geográfico publicado con +6-7 pt (Mac Aodha ICCV 2019; iNat SINR 2025); DINOv2
congelado validado en Lepidóptera en tesis 2025-26 (Bamberg, 1,39 M imágenes).

Mediciones sobre NUESTROS benchmarks exactos (referencia: r2+índice r7 guía 35,5/51,7;
campo 40,9/56,1):

1. DINOv2-small/base CONGELADOS (eval_fundacion.py): guía 24,6/23,7% top-1 — pierde 11 pt
   contra r2. En campo casi empata (39,9/39,2). CONCLUSIÓN: el fine-tune de r2 es
   especialista del dominio guía y DINOv2 genérico no lo supera; el cuello de botella es el
   DOMINIO, no el tamaño del backbone. DINOv2 descartado como swap directo.
2. Prior geográfico (eval_geoprior.py): re-rankeo top-10 con bonus por ocurrencia dentro de
   25/50/100 km (9.392 coordenadas públicas iNat, observación propia excluida). Efecto CERO
   en toda la grilla (40,9 -> 40,8). Causa: lookalikes simpátricos + tabla de ocurrencias
   demasiado escasa para especies raras (sin otra obs cerca, no hay bonus). El +6-7 pt
   publicado exige ocurrencias a escala iNat. Puerta cerrada con evidencia.
3. BioCLIP2 congelado (eval_bioclip2.py): GANA — guía 49,2% top-1 / 66,7% top-3; campo
   57,9% / 79,5% (+17,0 y +23,4 pt vs r2 en top-1/top-3 de campo). Sin reentrenar: solo el
   espacio de embeddings. Tasa declarada (leave-one-out 22.125): 52,2% top-1 / 77,1% top-5.

**DESPLEGADO (v12)**: bioclip2.onnx (1,2 GB, paridad ONNX cos=1.000000), índice con
embeddings BioCLIP2 (tiles_embeds.npy reemplazado desde el cache, cero re-embeddeado),
umbral 0,60 (piso anti-basura; sims comprimidas ~0,95 correcto vs ~0,94 fallido → la
discriminación está en el ranking, la honestidad en la tasa declarada y los candidatos),
metrica.json con benchmark_fijo_bioclip2 y foto_campo_bioclip2. Server v12 verificado en
vivo: foto de campo real -> candidatos correctos, declara "5 de cada 10", latencia ~2,4 s
por consulta (ViT-L CPU). vision.py: preferencia bioclip2.onnx > fine_tuned.onnx (r2 queda
como respaldo de rollback). Suite 13/13 + dedup 1/1 + clave 9/9.

4. Cabeza ArcFace ligera sobre BioCLIP2 congelado (entrenar_cabeza.py, protocolo honesto:
   entrena con ~80% de fotos por clase, evalua sobre RETENIDAS nunca vistas, manzana con
   manzana): congelado 53,8/72,5 vs con cabeza 54,6/73,3 (+0,8 pt). Marginal: el espacio de
   BioCLIP2 ya es metrico y con 3-8 refs/clase no hay margen. NO desplegada (no justifica
   complicar el protocolo de metricas); guardada en modelos/cabeza_arcface.pt.

## Ronda 8: densidad de referencias, el engaño de los duplicados y el número honesto

Ingesta v3 (ingestar_v3.py, misma receta robusta): 14.759 fotos CC / 2.757 clases. Embebidas
con BioCLIP2 (embed_v3_bioclip2.py, cache tiles_embeds_v3raw.npy, ~3 h). El primer benchmark
marco 68,3% top-1 (+19) — DEMASIADO BUENO. Dos anomalías cazadas:
1. Duplicados: v3 barrió las MISMAS observaciones top-votadas que v2 (71% de solape de
   obs_id); las fotos 0-5 de cada obs son archivos identicos -> gemelos pixel en el índice
   (ext2_01.jpg == ext3_01.jpg) que el leave-one-out no quita. El leave-one-out mide contra
   hermanas, no contra copias exactas.
2. Desalineo: al mezclar cache viejo (22.125) + nuevo, etiquetas y archivos desalinearon
   (benchmark con 11.622 consultas en vez de 11.376; el assert de longitud pasó porque
   ambos llegaron a 36.744). El assertion del FIX (puntero_bio == n_viejas) atrapó el
   índice de producción ya contaminado; reconstruido canónicamente desde el escaneo de
   tiles/ excluyendo ext3 (orden determinista == orden del cache bio).

FIX (ronda8_fix.py): deduplicación por sim > 0,9995 contra referencias no-ext3 de la clase
(8.846 gemelos eliminados del índice y del disco; los ángulos nuevos de las mismas obs se
conservan). Índice limpio: 27.898 referencias / 4.145 taxones. Números honestos:

| Benchmark | v12 (22.125) | **Ronda 8 limpia (27.898)** |
| --- | --- | --- |
| Guía fija (11.376 exactas) | 49,2 / 66,7 | 49,3 / 66,9 (+0,1) |
| Campo ext2 | 57,9 / 79,5 | 56,8 / 80,2 (−1,1 / +0,7) |
| Campo ext3 limpias (5.773) | — | 59,5 / 81,3 |
| Tasa declarada | 52,2% | 53,3% |

Conclusión: la densidad vía observaciones top-votadas SATURA (re-descargan las mismas obs);
el +19 pt era humo de duplicados. Las 5.773 fotos de ángulos genuinamente nuevos son las
mejores referencias del índice (59,5%). DESPLEGADO v13 (índice limpio: tasa +1,1, cobertura
de ángulos nueva, sin costo de exactitud). Siguiente pasada de datos debe muestrear
OBSERVACIONES DISTINTAS (order_by=random, cola de votos) o venir de fotos del usuario.

## Prueba de campo a escala (prueba_campo.py): fotos nunca vistas contra la API de producción

El trabajo manual del usuario automatizado: 580 fotos NUNCA vistas (obs iNat distintas de
las ingestas, order_by=random + cadena de nombres completo->binomio->paginas profundas),
2 por clase, 259 clases distintas, POST a /api/foto, registro JSONL por caso.

| Métrica | Valor |
| --- | --- |
| top-1 bruto | 56,9% |
| Sinonimia (especie correcta, género moderno de iNat) | 30 casos -> **top-1 ajustado 62,1%** |
| top-3 | 70,2% |
| Grupos de parecidas registradas (38 consultas) | top-1 76,3%, **confusión dirigida 0%** |
| Casos duros (fuera de top-3 ni con sinonimia) | 147 (25,3%) |

Confusiones visuales reales concentradas en complejos conocidos: Heliconius hecalesia->
longarena, Morpho helenor->achilles, Panyapedaliodes->Pedaliodes, Parides neophilus->
eurimedes. Trayectoria del acierto real: 17,8% (CLIP base) -> 35,2% (r2, benchmark tiles)
-> 62,1% ajustado en campo real. Accionable: una capa de normalización de sinónimos
(equivalencias o GBIF) convertiría ~5% de errores en aciertos declarados. Cobertura de la
prueba: 259/4.145 clases (las demás sin foto CC fresca con estas estrategias); reanudable
para ampliar.

## Ronda 9: otras webs (GBIF + Commons) — el dominio espécimen es oro, Commons es trampa

Cosecha web (ingestar_web.py): 9.000 fotos con licencia clara (7.590 GBIF Colombia con
imagen + 1.405 Commons) en 2.514 clases — los ángulos de museo/espécimen que iNat no tiene.
Probadas como CONSULTAS contra v13 (probar_web.py):

| Fuente | Consultas | top-1 | top-3 |
| --- | --- | --- | --- |
| GBIF | 7.591 | **73,6%** | 82,5% |
| Commons | 1.408 | 6,7% ❌ | 10,0% ❌ |

GBIF: el agente reconoce especímenes MEJOR que fotos de campo de iNat (BioCLIP2 entrenó con
TreeOfLife). Commons: etiquetas falsas (la búsqueda devuelve fotos de otras especies) ->
EXCLUIDAS del banco Y NO fusionadas como referencias (fusionar etiquetas falsas envenena el
índice — lección de la ronda 8 aplicada a tiempo). Métrica canónica ya integrada al banco.

Fusión (ronda9_pipeline.py): embebed GBIF cacheado, filtro autoconsistencia (7.525/65),
fusión ext4_ (falla inicial: el manifiesto web usa espacios y tiles/ guiones bajos), dedup
de 2.493 gemelos (GBIF incluye imágenes que vienen de iNat), índice canónico con asserts de
puntero. **DESPLEGADO v14**: índice 32.930 refs / 4.145 taxones.

| Benchmark | v13 (27.898) | **v14 (32.930)** |
| --- | --- | --- |
| Guía fija (11.376) | 49,3 / 66,9 | 49,3 / 66,9 (idéntico) |
| Campo ext2 | 56,8 / 80,2 | 57,2 / 80,4 |
| Web ext4 | — | 69,3 / 85,9 |
| Tasa declarada | 53,3% | **56,1% ("6 de cada 10")** |

Server v14 verificado en vivo: foto web real -> candidato correcto, tasa "6 de cada 10".
Dos servers aparecieron tras el stop del v13: falso positivo del pgrep (el wrapper bash) —
verificar con ss -ltnp que un solo PID escucha el puerto.

Entorno: el torch 2.15.0+cpu del venv era build previa sin torchvision compatible; el par
estable torch 2.13.0+cpu + torchvision 0.28.0+cpu (curl + instalación local --no-deps) dejó
la pila sana. open_clip 4.3.0 instalado. Lección de proceso: con CDN inestable, curl -C -
reanudable > pip retries.

Camino honesto a 90-95%: top-1 puro a nivel especie con 4.145 clases está limitado por
datos por clase (3-8 refs); el 90-95% alcanzable es el FLUJO COMPLETO (top-3 correcto +
confirmación con planta/región/pistas). BioCLIP2 + cabeza ArcFace ligera + TTA multi-crop +
más fotos de campo del usuario son las palancas restantes, en ese orden.

## Ronda 10: las palancas autónomas restantes, medidas y cerradas

Con el índice multi-dominio (guía + campo + museo), el operador "max sobre referencias"
es el correcto y las alternativas publicadas pierden — medido sobre los benchmarks exactos:

| Palanca | Veredicto | Evidencia |
| --- | --- | --- |
| Centroide por clase | ❌ pierde | guía 0% útil: centros multi-dominio lavan el detalle (sim propia ~0,87 < rivales) |
| Fusión RRF r2+BioCLIP2 | ❌ pierde | guía 29,9% vs 49,3%: r2 dominado en todos los dominios y errores correlacionados |
| Cabeza ArcFace | ⚪ +0,8 pt | marginal con 3-15 refs/clase; guardada en modelos/cabeza_arcface.pt |
| TTA lado-consulta (centro+espejo) | ❌ +0,3 pt | no vale 2× latencia (58,2→58,5, top-3 baja 0,1) |

Conclusión: el sistema alcanzó su TECHO AUTÓNOMO con los datos actuales (tasa declarada
56,1%, top-1 real ~60%). Todo punto adicional exige DIVERSIDAD DE DATOS: fotos de campo del
usuario (el banco de 8.219 casos queda como línea base y regresión). Artefactos:
eval_tta.py, embed_r2_todos.py (cache r2full), tiles_embeds_r2full.npy.

## Ronda 11: museos mundiales — incidente del caché negro y veredicto neutral

Cosecha GBIF MUNDIAL (ingestar_web2.py): 22.827 fotos CC en 2.977 clases (5,5/clase) desde
museos de EE.UU., México, Centroamérica y Sudamérica — BOLD descartado (API sin imágenes en la
forma probada). Incidente: la primera pasada de embebido corrió con rutas rotas (espacios vs
guiones bajos, invertido del bug de la ronda 9) y embebió una IMAGEN NEGRA por cada foto —
22.827 filas idénticas. Delatado por anomalías (filtro 0/22.827 descartadas, dedup 0,
benchmark ext5 0,0% absoluto) y confirmado por prueba quirúrgica (cos 1,000000 contra el
caché). Los asserts impidieron desplegar; el server v14 sirvió intacto durante todo el
incidente. Re-embed real (~5,5 h) → filtro 22.574/253, dedup 3.783 gemelos GBIF/iNat.

VEREDICTO (honesto): NEUTRAL — guía fija 49,5/67,2 (+0,2), campo 56,8/80,7 (−0,4), tasa
declarada 55,4% (−0,7). Los espécimenes mundiales no mejoran el reconocimiento como
referencias (distractores simpátricos compensan los ángulos nuevos). DECISIÓN: v14 sigue en
producción; restauración bit-fiel del índice v14 (restaurar_v14.py, sanity 49,3/66,9
exacto). Las 19.044 referencias ext5 quedan como MATERIAL DE ENTRENAMIENTO para la fase GPU:
sus embeddings están cacheados (tiles_embeds_wwraw.npy, 2,9 GB — la parte cara) y las imágenes
son re-descargables vía manifiesto_web2.csv. Ext5 retiradas de tiles/.

## Fase B: metricas por nivel taxonomico (SPEC) + banco F-01..F-15 puntuado

Metricas por nivel (metricas_niveles.py; SPEC: familia >=95%, genero >=85%, abstencion
correcta = acierto):

| Nivel | Meta | Guia fija | Campo | Banco real (8.211) |
| --- | --- | --- | --- | --- |
| Familia | >=95% | 98,6% | 99,3% | 98,9% |
| Genero | >=85% | 84,3% | 94,1% | 90,4% |
| Especie | candidatos+confirmacion | 49,3 top-1 | 57,2 top-1 | 81,9 top-3 |

Familia CUMPLIDA en todos los conjuntos; genero cumple en campo/banco y queda a 0,7 de la
meta solo en guia. Bugs corregidos al medir: columna del checklist es "family" (no "familia")
y la comparacion de especie comparaba contra la fila removida.

Banco F-01..F-15 (banco_f.py, POST real al server con pista del escenario): **10/11
ejecutables pasan** (3 no ejecutables por falta de material: polilla, oruga, especie foranea).
F-13 queda PARCIAL (foto destruida sigue puntuando sobre umbral; gate de calidad pendiente).
Mejoras desplegadas en el agente para cumplir el banco:

1. **Gate de no-mariposa (F-09)**: BioCLIP2 es multimodal — embeddings de texto precalculados
   una sola vez (modelos/prompt_embeds.npy: mariposa/hormiga/polilla/oruga/otro_insecto/
   no_organismo, ES+EN) y en runtime el costo es un producto punto. Si el top prompt no es
   "mariposa" con brecha >=0,03, el agente responde "Esto no parece una mariposa diurna..."
   con la diferencia en una linea (validado: hormiga real -> hormiga 0,584 vs mariposa 0,506;
   mariposa real -> 0,602 vs 0,488).
2. **Fallback a genero en grupos lookalike (F-05)**: si entre los candidatos hay 2+ del mismo
   genero de un grupo registrado en caracteres_lookalike.csv y el personaje del corpus es un
   CODIGO (p. ej. "HN-PE" de Caligo = el corpus no registra aun el caracter), la respuesta es
   a nivel genero con "no le aseguro la especie" + derivacion a la clave guiada. Los grupos con
   caracter real (Morpho: altitud/hospedera) siguen ofreciendo candidatos + confirmacion.
3. Ambas con tests de regresion (test_foto_nomariposa_y_lookalike, 2/2) y suite completa
   13/13 + 9/9 + dedup 1/1 + sinonimos 4/4.

Leccion de depuracion: el loop entraba al grupo Caligo pero no retornaba — el loader leia
discrimina_de (texto largo) cuando el detector de sin-caracter necesita personaje_clave_con_
fuente (el codigo "HN-PE"). Dos columnas, dos propositos.

## Auditoria Cleanlab (2026-12-15/16): bug de S6 en el indice + gate de contenido desactivado

**Hallazgo 1 (real, corregido)**: 52 clases `desconocido_N` (105 referencias PNG sin resolver contra
el checklist) estaban DENTRO del indice de produccion. Violaban S6 (el agente podia ofrecer
"desconocido 763" como candidato) y falseaban el conteo de taxones (4.145 incluia 52 basura).
Retiradas a `agente-datos/imagenes/pendientes_curador/`. Indice v15: 32.825 refs / 4.093 taxones.
Re-medicion sin ellas: guia 49,1/66,8 (vs 49,3/66,9), campo 57,1/80,4, tasa 56,0% (vs 56,1) = neutral,
como debe ser. Cleanlab marco ademas 38 referencias de "evidencia abrumadora" (0 de 15 vecinos de su
clase) — verificadas visualmente (p. ej. Ministrymon azia): son L ALIKEs naturales, no errores
demostrables; quedan como material de curador, no se retiran solas.

**Hallazgo 2 (gate de contenido, desactivado)**: el gate multimodal (prompts de texto BioCLIP2)
no separa mariposas reales de no-mariposas con margen suficiente — calibrado: tiles reales
dan brechas 0,000-0,024 vs prompts equivocados (Caligo->"polilla" 0,024, Colobura->"oruga" 0,010,
Siproeta->"otro_insecto" 0,003) y la oruga REAL da 0,030: solapamiento 0,006. Activarlo producia
abstenciones FALSAS sobre mariposas reales (F-04/05/07 del banco). DESACTIVADO con justificacion
medida; banco F en su estado honesto: 9/13 (7/7 casos de identificacion pasan; F-09/F-10/F-11
registrados como LIMITACION con causa; F-13 PARCIAL; F-12 no ejecutable). Leccion: un gate que
solo mide similitud prompt-imagen sin separacion estadistica comprobada es peor que ningun gate.

**Incidente de alineacion (leccion de disciplina)**: al purgar desconocidos, el scan canonico debe
usar `sorted()` SENSIBLE A MAYUSCULAS (las carpetas "desconocido_" con minuscula ordenan al FINAL
del cache, no en el medio); usar `key=name.lower()` desalineo 105 filas y la tasa callo a 41%
hasta detectarlo. Regla: al reconstruir indices, verificar el benchmark ANTES y DESPUES.

## Limite de hardware medido: fine-tune ViT-L/14 en CPU congela el PC (2026-12-17)

Se intento el especialista de campo afinando la torre BioCLIP2 (ViT-L/14, 427M params) con
19.766 fotos ext (campo+museo) en CPU (8 nucleos, 15 GB RAM). Resultado: cada época tomo
~2 h acaparando los 8 nucleos y el sistema se congelo hasta el reinicio. CANCELADO: con
este PC no se afina una ViT-L. El fine-tuning de arquitecturas grandes queda BLOQUEADO por
hardware (GPU), no por faltar codigo: el andamiaje (entrenador, exportador, eval) quedo
listo y probado en scripts/. Lo que SI corre en CPU: extraccion de features (embed),
k-NN (BLAS), tareas I/O y analisis de embeddings (Cleanlab, filtros, metricas).

## Cierre del ciclo desconocido (curadoria S13 aplicada)

De los 105 tiles desconocido: 9 resolubles por regla de pagina unica del indice de la
foto-guia (propuesta en notas/propuesta_curador_desconocidos.csv) -> fusionados a sus
taxones (Spathilepia clonius, Nerula fibrena, Parelbella macleannani, Zariaspes mys,
Libytheana carinenta, 2 tiles c/u). Los 96 restantes quedan en pendientes_curador/ para
curaduria humana (paginas con multiples taxones: resolverlos seria adivinar). Indice final:
32.834 refs / 4.093 taxones, CERO clases desconocido. Benchmarks: guia 49,0/66,7,
campo 57,0/80,5, tasa 56,0% (neutral: las 9 refs caen en clases ya cubiertas; el valor es
la integridad S6, no la tasa).

## Ronda 12: GBIF PROFUNDO (paginacion a 300 por especie) — +4,2 pt tasa declarada

La cosecha de las rondas 9/11 solo veia las primeras 25 ocurrencias por especie. La paginacion
profunda (10 paginas x 30) encontro material nuevo: 10.089 fotos en 1.850 clases, de las que
9.446 pasaron el filtro de autoconsistencia + dedup (643 descartadas: gemelos iNat/GBIF o
inconsistentes). Indice v16: 42.280 referencias / 4.093 taxones (12.132 png + 936 ext_ +
8.961 ext2_ + 5.773 ext3_ + 5.032 ext4_ + 9.446 ext5_). (Correccion 2026-12-20: el conteo
de png guia anotado entonces era 12.954; el real es 12.132, que suma 42.280.)

| Benchmark | v15 (32.834) | v16 (42.280) |
| --- | --- | --- |
| Guia fija (11.332) | 49,0 / 66,7 | 49,2 / 66,9 |
| Campo ext2 | 57,0 / 80,5 | 56,9 / 80,3 |
| Web ext4 | 69,0 / 85,7 | 70,0 / 86,4 |
| GBIF3 ext5 (nuevas) | — | 74,0 / 87,7 |
| Tasa declarada | 56,0% | 60,2% |

Las referencias nuevas son material de museo (records de ocurrencia de instituciones): la
mejor calidad del sistema. DESPLEGADO v16 y verificado (server 200, suites 13/13 + 9/9,
banco F 9/13 honesto). Imagenes fuente liberadas (14 GB, re-descargables via
manifiesto_gbif3.csv); embeddings cacheados en tiles_embeds_g3raw.npy.

Palancas CERRADAS con medicion en este ciclo: consenso de vecindario (36,2 vs 48,6), blend
con centroide (16,9 vs 58,6 con leave-one-out correcto — la fuga del centroide inflo +7 pt
en la primera version), LoRA sobre BioCLIP2 (perdida estancada en nivel aleatorio, ~11 h por
epoca con 3 hilos; el margen ArcFace divergia por la geometria comprimida del espacio:
perdida 10,9 vs 8,3 aleatorio). Bugs propios cazados y corregidos: alineacion y_train vs perm
(entrenaba la cabeza con etiquetas desplazadas), referencia con indices de dos matrices.

## T3a/T3b/T4 (corte 2026-12-18, antes de fusionar ronda 13)

**Candidatos de foto en produccion.** `responder_foto` recupera k=20 vecinos crudos,
canonicaliza con `_nombre_checklist` + binomio de especie (un trinomio de subespecie y su
especie son un solo candidato) y muestra hasta 3 especies unicas; el gate lookalike ve todas
las especies unicas recuperadas. `_nombre_checklist` memoizado (0,005 ms/llamada vs ~13 ms).
Commits `5de1326`, `1572a60`, `eb57b52`; tests 13/13 + 9/9 + enfocados fotodedup, fototres,
lookalikecola, fotosubespecie, fotosinonimos.

| Benchmark (LOO v16) | crudo top1/3 | canon `_nombre_checklist` top1/3 | especie top1/3/5 |
| --- | --- | --- | --- |
| Guia fija (11.332) | 49,2 / 66,9 | 49,6 / 70,7 | 55,4 / 75,9 / 82,5 |
| Campo ext2 (8.961) | 56,9 / 80,3 | 63,4 / 88,2 | 77,9 / 91,7 / 94,7 |
| Ext3 (5.773) | 60,8 / 81,0 | 65,2 / 88,6 | 77,4 / 91,7 / 95,4 |
| Web ext4 (5.032) | 70,0 / 86,4 | 71,3 / 91,2 | 76,6 / 92,8 / 95,9 |
| Museo ext5 (9.446) | 74,0 / 87,7 | 74,8 / 91,4 | 77,5 / 92,5 / 95,9 |

Las 4.093 etiquetas del indice colapsan a 3.366 especies canonicas. Cobertura de familia
(top1/top3) 95,5/99,5 a 98,1/99,8; genero 81,6/92,0 a 92,5/97,6.

**Higiene de duplicados exactos (md5, read-only, `scripts/auditar_duplicados.py`).** 2.019
grupos duplicados / 4.219 filas: 1.317 grupos misma-especie (2.725 filas) y 702 grupos con
conflicto de especie (1.494 filas). Los conflictos vienen de etiquetas fuente contradictorias
(ej. `Abaeis albula` vs `Eurema albula`; `Anastrus neaeris narva` vs `Anastrus obscurus`,
mismo `fuente_id`) y el corpus no permite decidir la verdad: NO se muto el indice.

**Flujo completo (honesto).** No existe un conjunto independiente de confirmaciones
etiquetadas de usuario. Con confirmacion ideal (elegir la verdad si esta en el top-3), el
techo de candidatos es 91,6-92,7% en campo/ext3/web/museo; guia 75,9%; ponderado 40.544 =
87,6% (ponderado sin guia 92,1%). Evidencia de confirmacion en el corpus sobre 2.285 clases
verdaderas del banco historico: planta hospedera 0,3%, fila regional 18,2%, caracteres
regionales 8,2%. Banco F 9/13 ejecutables (3 limitacion, 1 parcial, 1 no ejecutable). El
banco historico de 9.620 filas re-puntuado con canon actual da 62,9/71,3% (sin Commons
72,6/81,9%), con recuperacion vieja k=3 y sin imagenes locales. Conclusion: 90-95% no puede
declararse como acierto confirmado por usuario; es techo de candidatos. Evidencia en
`modelos/eval_flujo_confirmacion.json`.

**Ronda 13 en curso.** `ingestar_vecinos.py` dejo 7.051 fotos / 1.307 clases en
`externas_vecinos/`; la ingesta se detuvo en la clase 3.600/4.093. Se corrigio un bug:
archivos <=10 KB quedaban en disco sin fila de manifiesto (2 archivos: `Charidia lucaria/v_5.jpg`,
`Euselasia extensa/v_3.jpg`); se excluiran antes de fusionar. Embebido ONNX (3 hilos, nice)
en curso ~0,9 img/s sobre 7.053 rutas (cache reanudable).

## Ronda 13: vecinos de paises vecinos (iNat) — v17 DESPLEGADO (2026-12-20)

Ingesta detenida en la clase 3.600/4.093 con 7.051 fotos de manifiesto (las 2 files <=10 KB
quedaron excluidas tras el fix de `ingestar_vecinos.py`, commit `6911eb1`). El embebido ONNX
se reanudo tras el reinicio del servidor y completo **7.051/7.051** (3.851 nuevos, 3.235 s a
~1,2 img/s con 3 hilos y nice); cache `modelos/tiles_embeds_vecraw.npy` + `vec_rutas.json`.
Filtro: **6.624 guardadas / 427 descartadas** (dedup >0,9995 + autoconsistencia).

Dos bugs del pipeline corregidos en el camino: (1) `ecdeff9` — rutas solo desde
`manifiesto_vecinos.csv` (7.051, asserts de existencia/unicidad), filas en ceros o no finitas
de la cache cuentan como pendientes y toda ruta sin vector se excluye antes de fusionar;
(2) `2363608` — al anadir `ext6_` se perdio la rama `ext5_` y sus 9.446 filas cayeron al
consumo secuencial de `bio` (22.125 filas), agotandolo; se restauro `ext5_` desde la cache g3
(`tiles_embeds_g3raw.npy` + `g3_rutas.json`). Verificacion de integridad: **48.904 refs /
4.093 taxones / 3.366 especies canonicas**; las 6.624 filas `ext6_` coinciden con la cache
vecinos (0 mismatch); las 42.280 filas no-`ext6_` son identicas byte a byte al backup v16;
normas 1, sin NaN ni ceros.

| Benchmark (LOO, canon top1/3/5) | v16 (42.280) | v17 (48.904) |
| --- | --- | --- |
| Guia fija (11.332) | 55,4 / 75,9 / 82,5 | 55,5 / 76,2 / 82,7 |
| Campo ext2 (8.961) | 77,9 / 91,7 / 94,7 | 78,1 / 91,9 / 94,9 |
| Ext3 (5.773) | 77,4 / 91,7 / 95,4 | 77,8 / 91,6 / 95,3 |
| Web ext4 (5.032) | 76,6 / 92,8 / 95,9 | 76,4 / 92,9 / 95,9 |
| Museo ext5 (9.446) | 77,5 / 92,5 / 95,9 | 77,1 / 92,5 / 95,8 |
| Vecinos ext6 (6.624) | — | 72,6 / 89,4 / 94,1 |
| Ponderado mismos 5 (40.544) | 71,3 / 87,6 / 91,8 | 71,3 / 87,7 / 91,9 |
| Ponderado 6 benchmarks (47.168) | — | 71,5 / 87,9 / 92,2 |
| Ponderado sin guia (35.836) | — | 76,5 / 91,6 |

Hay caidas pequenas por benchmark en top-1 (museo -0,4, web -0,2; ext3 top-3 -0,1), pero el
agregado de los 5 benchmarks previos no retrocede (+0,1 top-3) y se anade un dominio nuevo
de 6.624 fotos de campo de paises vecinos con 72,6/89,4. Decision: **desplegado v17** (backup
v16 conservado en `modelos/backup_v16/`). Tasa declarada global LOO crudo: **60,2%**
(29.450/48.904, igual que v16; top-5 84,3%, mediana sim correcta 0,953). Nota de precision:
en float64 con `argmax` da 60,22% (29.450); con float32/`argpartition` hay 1.893 filas con
empate <1e-7 y da 60,1-60,2%, asi que la cifra honesta es 60,1-60,2% tie-sensitive.
Flujo completo honesto: techo top-3 canon 91,6-92,9% (agent_actual con max 3: 91,5-92,9%)
en campo/ext3/web/museo, 89,4% vecinos, 76,2% guia, 87,9% total; sigue sin existir conjunto
independiente de confirmaciones etiquetadas, asi que 90-95% no se declara como acierto
confirmado. Banco F re-ejecutado real contra el servidor: 9/13 ejecutables (3 limitacion,
1 parcial, 1 no ejecutable). Tests: 13/13 nucleo + 9/9 clave.

## T5: barrido de retrieval sobre v17 — voto ponderado DESPLEGADO (2026-12-21)

Script `scripts/eval_mejoras_recuperacion.py` (3 hilos + nice, 458,9 s) midio 17 variantes + baseline raw en
el espacio de recuperacion de v17 con el protocolo canonico exacto (LOO, self=-10,
`_nombre_checklist` + binomio de especie) y reprodujo el baseline raw contra
`modelos/eval_flujo_completo.json` con `max_abs_diff = 0.0`. Evidencia:
`modelos/eval_mejoras_recuperacion.json/.log`.

Resultados negativos (pooled6 top-3 vs raw 88,0): mean-centering -0,1; quitar top-1/3 PCs
-0,1/0,0; whitening eps 0,1/1,0 -0,6/-0,1; PCA-256 -0,1; alpha-QE k=3/5/10/pure
-0,5/-1,7/-4,8/-2,8; DBA k=3/5 -0,3/-0,5 (caveat transductivo). CSLS k=10 suma +0,3 pooled
pero cae 0,4 en web top-3 (k=5 cae 0,7 de minimo por benchmark). Nada de eso se despliega.

Ganadora: `vote_m50_T0.01` = voto ponderado `exp((s-s0)/0,01)` por especie canonica sobre los
top-50 vecinos crudos. Pooled6 (47.168): 72,1 / 88,3 / 92,5 top-1/3/5 (raw 71,5 / 88,0 /
92,2); mismos-5 (40.544): top-3 88,1 (raw 87,7); delta pooled top-3 +0,3, top-1 +0,6,
same-5 top-3 +0,4, minimo por benchmark top-3 +0,2 y top-1 +0,1. Los 6 benchmarks suben
top-1 y top-3: guia 56,6/76,7, campo 78,2/92,1, ext3 78,0/92,0, web 77,6/93,2, museo
77,9/92,8, vecinos 72,8/89,7. Despliegue: `K_RECUPERACION_FOTO=50`,
`TEMPERATURA_VOTO_FOTO=0,01`, helper `especies_por_voto` compartido por produccion y
evaluador; el gate lookalike sigue viendo todas las especies unicas votadas y el tope de 3
solo recorta la respuesta. Re-medicion fresca: `eval_flujo_completo.json` coincide exacto
con el barrido en top-1/3 por benchmark; `eval_flujo_confirmacion.json` da pooled 72,1/88,3
y field-like (sin guia, 35.836) 77,0/92,0. Tasa declarada cruda global sin cambios
(60,2%). Tests: 13/13 nucleo + 9/9 clave + focalizados de foto/voto.

Honestidad: el techo de candidatos queda en 92,0-93,2% en campo/ext3/web/museo, pero guia
(76,7%), vecinos (89,7%) y el pooled (88,3%) siguen por debajo de 90-95; el barrido muestra
que las transformaciones baratas de retrieval estan agotadas. El siguiente salto debe venir
de datos/dominio (mas referencias para clases con pocas fotos, p. ej. guia con 1.296
consultas en clases con <=5 refs totales) y/o de un conjunto independiente de confirmaciones
etiquetadas, que sigue sin existir: 90-95% no se declara como acierto confirmado.

## Ronda 14: arreglo de ingesta + lote priorizado — indice revertido a v17 (2026-12-21)

Diagnostico (L12 + sondeo): la cola plana de `vecinos13.log` no era solo falta de datos:
`consultar()` devolvia `[]` ante cualquier excepcion (probable HTTP 429) y no habia pausa
por request. Ademas iNat devuelve 0 al consultar trinomios/subespecies de la guia pero si
observaciones al consultar el **binomio de especie del checklist** (`Adelpha irmina tumida`
crudo 0 vs `Adelpha irmina` 30 nuevas; `Ancyluris mira furia` 0 vs 13).

Cambios de codigo (ronda 14): `scripts/ingestar_vecinos.py` consulta por
`nombre_busqueda(clase)` (binomio canonico), lanza `ErrorAPI` explicito con reintentos y
backoff en 429/5xx/timeout, aplica throttle de 0,7 s por request, aborta tras 3 errores
consecutivos y registra contadores; anade `--prioridad guia-pobres` (690 etiquetas con
>=2 png de guia y <=5 refs totales) y `--max-clases`; deduplica `obs_id` entre etiquetas.
`scripts/ronda13_pipeline.py`: re-ejecucion segura sobre indice con `ext6_` ya fusionados
(excluye auto-match, conserva filas fusionadas, reconstruye todo `ext6_` desde cache).
Nuevo `tests/test_ronda14.py` (7/7, TDD RED->GREEN): binomio, prioridad, 429 con
reintento, error persistente != lista vacia. Backup `modelos/backup_v17/`.

Ingesta real priorizada (nice, I/O bound): 690 clases, 2.508 fotos nuevas licenciadas
(6 del smoke + 2.502 del lote), 0 errores API, 1.923 respuestas sin datos. Pipeline con 3
hilos + nice: 2.508 embebidas en 2.015 s (~1,24 img/s), filtro 8.996 guardadas / 563
descartadas (2.372 nuevas), indice temporal 51.276 refs. Las fotos nuevas son consistentes
con el centroide de produccion de su clase (p10/p50/p90 = 0,805/0,869/0,921; sin evidencia
de ruido de etiqueta).

Medicion exacta mismo protocolo sobre los 40.544 queries fijos (guia/campo/ext3/web/museo,
T5 v17 vs temporal 51.276):

| Benchmark | v17 top1/3 | ronda14 top1/3 | top1 +/- | top3 +/- |
| --- | --- | --- | --- | --- |
| Guia fija (11.332) | 56,57 / 76,68 | 56,71 / 77,00 | +16 / -0 | +41 / -4 |
| Campo ext2 (8.961) | 78,17 / 92,08 | 78,17 / 92,14 | +35 / -35 | +40 / -34 |
| Ext3 (5.773) | 78,00 / 92,00 | 77,98 / 91,79 | +12 / -13 | +9 / -21 |
| Web ext4 (5.032) | 77,56 / 93,20 | 77,29 / 93,12 | +1 / -15 | +5 / -9 |
| Museo ext5 (9.446) | 77,95 / 92,81 | 77,64 / 92,66 | +27 / -56 | +14 / -28 |
| Total fijo (40.544) | 71,98 / 88,07 | 71,91 / 88,10 | -28 neto | +13 neto |

Subconjunto objetivo (690 etiquetas con <=5 refs): guia 41,0/60,7 -> 41,6/62,6 (n=1.852),
campo 46,5/62,0 -> 58,0/75,5 (n=200), museo 38,5/50,0 -> 53,8/73,1 (n=26): las clases
pobres mejoran claro en fotos de campo, pero el efecto neto global es plano/tirando a
negativo en top-1 (-28 de 40.544, McNemar ~p=0,05) y no cumple la vara "sin regresiones o
claramente positivo".

Decision: **no desplegar; indice restaurado a v17** (`modelos/backup_v17/`, 48.904
archivos alineados con labels, hashes iguales a HEAD, copias `ext6_` nuevas retiradas de
`tiles/`, artefactos de evaluacion revertidos). Se conservan: correcciones de
`ingestar_vecinos.py` y `ronda13_pipeline.py`, `tests/test_ronda14.py`, fotos descargadas y
filas 7.052-9.559 del manifiesto + caches en `agente-datos` (no versionado), y
`modelos/backup_v17/`. Aviso: el manifiesto actual incluye las filas de ronda 14; re-ejecutar
`ronda13_pipeline.py` las re-fusionaria salvo que se recorte el manifiesto o se filtre.
Conclusion honesta: anadir referencias a clases pobres no mueve el techo global; el cuello
sigue en confirmacion/cobertura y 90-95% sigue sin ser acierto confirmado por usuario.

## T7: hasta 5 candidatos mostrados — techo de flujo completo en 90-95% (2026-12-21)

Motivo (evidencia T5): con `MAX_CANDIDATOS_FOTO=3` el techo de candidatos de produccion
(voto ponderado, k=50, T=0,01) era 92,0-93,2% top-3 en campo/ext3/web/museo, 89,7% en
vecinos, 76,7% en guia, 88,3% ponderado (47.168) y 92,0% sin guia; el ranking de voto ya
tenia top-5 en 94,3-96,1% (campo/ext3/web/museo/vecinos), 83,4% guia, 92,5% ponderado y
95,4% sin guia.

Cambio: `MAX_CANDIDATOS_FOTO = 5` en `agente/nucleo.py`; el gate lookalike sigue viendo
todas las especies unicas votadas y el tope solo recorta la lista mostrada. Evaluadores:
`eval_flujo_completo.py` reporta `agent_actual.top1/top3/top5` con `max_candidatos=5` y
`avg_unique_candidates` (~4,9-5,0); `eval_flujo_confirmacion.py` agrega techo top-5;
`eval_mejoras_recuperacion.py` conserva explicito el cap 3 historico de su baseline; test
`foto_tres_candidatos` actualizado a 5.

Medicion fresca (v17, 48.904 refs, LOO): top-1/top-3 identicos a antes (cambio puramente
aditivo): guia 56,6/76,7/83,4; campo 78,2/92,1/94,9; ext3 78,0/92,0/95,8; web
77,6/93,2/96,0; museo 77,9/92,8/96,1; vecinos 72,8/89,7/94,3 (top-1/3/5). Ponderado 47.168:
72,1/88,3/92,5; sin guia 35.836: 77,0/92,0/95,4. Con top-5 los 5 benchmarks de campo/GBIF/
vecinos quedan en 94,3-96,1% (todos >=90); solo guia queda en 83,4%. Tasa declarada cruda
sin cambios (60,2%). Tests: test_nucleo 13/13, test_clave 9/9, votofoto 6/6, focalizados de
foto verdes. Banco F re-ejecutado real contra el servidor: 9/13 (sin cambios).

Honestidad: sigue siendo techo de candidatos con confirmacion ideal, NO una tasa de
confirmacion medida por usuario; no existe aun conjunto independiente etiquetado, y la
evidencia de confirmacion en el corpus sigue siendo escasa (planta 0,3%, fila regional
18,2%, caracteres regionales 8,2%). Mostrar 5 candidatos amplia el techo y baja la
especificidad por candidato a cambio; por eso no se declara acierto confirmado del 90-95%.

Bug encontrado al ejecutar el banco F real con T7 (pre-existente, expuesto por el voto
k=50): el gate lookalike buscaba el caracter/fuente con `grupos[primer_miembro_del_genero]`;
si el voto ponia primero un miembro del genero ausente del CSV (p. ej. `Caligo telamonius`
en la foto de polilla), lanzaba `KeyError` -> HTTP 500 en `/api/foto`. Corregido para
elegir el primer miembro registrado del grupo (fallback `miembros[0]`); test TDD nuevo
`test_foto_lookalike_genero_no_registrado` (`lookalikegenero`) y banco F re-ejecutado:
9/13 pasan, sin caida (F-10 ahora responde genero Caligo; F-11 candidatos Danaus).

## T8: confirmación simulada con evidencia de corpus y detección de región (2026-12-21)

Objetivo: medir el paso de confirmación (región/planta) con la evidencia que el corpus
realmente tiene, y corregir la detección de región en texto libre. `region_de_texto`
(en `agente/regiones.py`) coincidía aliases como subcadenas: "calidad" -> Cali/Valle del
Cauca, "procesar" -> Cesar, "bugambilia" -> Buga. Ahora usa límites de palabra
(`(?<![a-z0-9])alias(?![a-z0-9])` sobre texto normalizado); TDD
`tests/test_confirmacion.py`: 13/13 (RED 10/13 -> GREEN), `test_clave` 9/9 intacto.

Evaluador nuevo `scripts/eval_confirmacion_flujo.py` (v17 LOO, 47.168 consultas, 27 s):
- Foto de producción (voto k=50, T=0,01, top-5): pooled top-1/top-5 72,1/92,5; sin guía
  77,0/95,4 (idéntico a T7).
- Evidencia regional (`caracteres_regionales.csv`, región distinta de "Colombia"): cubre
  11.794 consultas pooled = 25,0% (sin guía 25,7%); 18.495 ensayos pista (varias regiones
  por especie).
- Sobre consultas cubiertas: foto top-1 79,7%; techo ideal top-5 95,9% (sin guía 97,1%);
  la confirmación regional simulada con la regla de producción (intersección con las
  especies votadas por la foto, orden de foto, fallback top-1) acierta 93,9% de los
  ensayos (variante solo top-5: 92,7%; sin guía 94,9/94,2); retiene la especie verdadera
  en 99,3% de ensayos (top-5: 96,5%); 2,52 especies retenidas por ensayo.
- Planta hospedera (`hospederas.py`): cubre solo 0,6% de consultas (284; sin guía 225);
  demasiado escasa para mover nada (top-1 condicional 100% con 1,0 especie retenida).

Honestidad: la pista simulada se deriva de la evidencia del corpus PARA LA ESPECIE
VERDADERA, así que es una cota superior optimista para un usuario que da la pista correcta,
no una tasa de confirmación medida; 75% de las consultas no tiene evidencia regional; no
existe conjunto independiente de confirmaciones etiquetadas. 90-95% sigue SIN ser acierto
confirmado por usuario. `eval_flujo_completo.py` actualizó su cadena de protocolo (decía
max 3) para leer K/T/MAX; re-ejecución fresca reprodujo los números T7. Salida:
`modelos/eval_confirmacion_flujo.json` y `.log`.

## T9: cobertura regional desde guías nacionales (2026-12-22)

Objetivo: T8 midió solo 25,0% de cobertura regional (18.495 ensayos, 93,9% confirmación
simulada sobre cubiertas); el corpus tiene tres guías nacionales con info `CO-código, altitud
mes` por foto y tabla código→departamento (`fotoguia_2024.txt` 2 columnas; `guia_hesp.txt` /
`guia_lyca.txt` 1 columna). `agente-datos/scripts/parse_regionales.py` se extendió: parser
estructural por guía, `leer_info` (rechaza rangos de país, `ND` excluido, altitudes 1-4
dígitos, mes `Ene24` o `-`), tablas 2col/1col con límite en el siguiente país y continuación
de líneas, `SNc`≠`SnC`, `Rmo` ambiguo excluido en fotoguia y hesp, taxón por checklist +
equivalencias confirmadas, nombre impreso por `dx`/línea anterior. `data/caracteres_regionales.csv`
pasa de 1.472 a 3.847 filas (+2.375 pares taxón-departamento nuevos; 1.624 especies; 22
departamentos: Antioquia 888, Risaralda 559, Putumayo 203, Boyacá 107, Vaupés 102, Chocó 95,
Meta 93, Magdalena 59, Guaviare 50, Sucre 47, Caquetá 41, Cundinamarca 27, Amazonas 25,
Caldas 23, Guainía 17, Vichada 10, Quindío 9, Valle del Cauca 9, Cauca 6, Santander 2,
Atlántico 2, Huila 1; las 1.472 filas legacy se conservan idénticas). Registros extraídos
6.747 (fotoguia 4.786 de 5.091 info; hesp 1.500 de 1.677; lyca 461 de 499). Commit en
`agente-datos`: `e043b97`. `agente/regiones.py` añade 16 aliases departamentales (mantiene
límites de palabra); TDD `tests/test_regionales.py` 76/76 (fixtures sintéticos de parser
1col/2col, límite de país, `Rmo`, `SNc`/`SnC`, `leer_info` y round-trip de aliases;
`test_confirmacion` 13/13, `test_nucleo` 13/13, `test_clave` 9/9, `test_ronda14` OK).

Evaluador fresco `scripts/eval_confirmacion_flujo.py` (28,7 s, 3 hilos, v17 LOO 47.168):
- Foto de producción: pooled top-1/top-5 72,1/92,5; sin guía 77,0/95,4 (sin cambios).
- Cobertura regional: 31.485 consultas pooled = 66,8% (antes 25,0%); sin guía 23.742 = 66,3%;
  67.135 ensayos de pista (antes 18.495).
- Sobre cubiertas: foto top-1 75,5% (sin guía 80,1%; antes 79,7/82,7), techo ideal top-5
  94,0% (96,2%; antes 95,9/97,1); confirmación simulada 89,8% de ensayos (top-5-only 88,8%;
  sin guía 92,2/91,5%), retiene verdadera 98,9% (top-5 95,1%); 3,69 especies retenidas/ensayo.
  La tasa condicional baja respecto a T8 (93,9%) porque entran consultas más difíciles, pero
  los ensayos confirmados pasan de ≈17.366 a ≈60.287.
- Planta hospedera: 0,6% de cobertura, sin cambios.
- Evidencia de confirmación en banco histórico (2.285 clases): fila regional 18,2% → 56,1%
  (1.281), caracteres regionales 8,2% → 47,3% (1.081), taxa regionales en corpus 488 → 1.743.

Honestidad: la pista se deriva del corpus para la especie verdadera → cota superior optimista
para un usuario que acierta la pista, no una tasa medida; 33,2% de consultas sigue sin
evidencia regional; no existe conjunto independiente etiquetado; 90-95% sigue SIN ser acierto
confirmado por usuario. `eval_flujo_completo.py` sin cambios (pooled 72,1/88,3/92,5).

## T11: ocurrencias GBIF Colombia como evidencia regional (2026-12-23)

Objetivo: tras T9, 33,2% de las consultas LOO (15.683) seguían sin ningún departamento
para su especie verdadera. Se añadió una fuente externa nueva autorizada por el usuario:
ocurrencias de GBIF.org en Colombia.

Ingesta (`agente-datos/scripts/importar_gbif_regional.py`): por cada uno de los 3.642
binomiales del checklist se consulta `species/match` y solo se acepta un match EXACT de
rango especie cuyo nombre canónico sea el mismo binomio (un match a género, difuso o de otro
nombre se rechaza: p. ej. `Actinote ozomene` cae a género `Actinote`). Con la `speciesKey`
aceptada (captura sinónimos) se consulta
`occurrence/search?country=CO&facet=stateProvince&facetLimit=100&limit=0`. Sesión HTTP
keep-alive y backoff ante 429 (con `Retry-After`); reanudable por el JSONL crudo
(`raw/gbif_regional/especies.jsonl`, excluido de git igual que el resto de `raw/`). Resultado
del fetch: 3.642 consultadas, 0 errores, 2.809 matches estrictos, 2.253 con registros en
Colombia. El build escribe `data/regionales_gbif.csv` (taxon, region, registros, fuente,
archivo): 15.909 filas, 2.250 taxones, 33 departamentos. Solo se mapean departamentos
colombianos reconocidos, con grafías documentadas de GBIF (`Boyaca`, `Chocó Department`,
`Bogota, District Capital`, `Santiago de Cali`, `Distrito Capital`...); provincias
extranjeras o desconocidas (`Other`, `[Not Stated]`, `North Dakota`, `Loreto`, `Iquitos`...)
se descartan, no se adivinan. Solo 3 especies con match estricto y facetas quedaron sin
ningún departamento mapeado.

Consumo (`agente/regiones.py`): el loader carga ambos CSV con el mismo `_registrar`
(filtro de checklist intacto: nunca se responde un nombre fuera del checklist 2021) y
`ALIAS` cubre los 33 departamentos; la clave guiada (S3b) puede filtrar por cualquier
departamento. TDD nuevo `tests/test_gbif_regional.py` 56/56 (match estricto, mapeo y
rechazos de departamento, agregación del builder, invariantes del CSV real, loader);
`test_regionales` 86/86 (más round-trips de alias), `test_confirmacion` 13/13,
`test_nucleo` 13/13, `test_clave` 9/9, `test_ronda14` OK. En `test_clave` la aserción
regional pasó de un conteo fijo pre-GBIF (<400) a un estrechamiento relativo (<50% del total
de Nymphalidae), porque los registros reales de GBIF amplían legítimamente Boyacá a 422 de
1.122.

Evaluador fresco `scripts/eval_confirmacion_flujo.py` (31,2 s, 3 hilos, v17 LOO 47.168;
antes se repitió el baseline T9 con el mismo script: 66,8% cobertura, 89,8% ensayos,
88,2% macro, idéntico a lo documentado):
- Foto de producción: pooled top-1/top-5 72,1/92,5; sin guía 77,0/95,4 (sin cambios).
- Cobertura regional: 41.500 consultas = 88,0% (antes 66,8%); sin guía 32.068 = 89,5%;
  392.642 ensayos (antes 67.135; 9,46 por consulta vs 2,13).
- Sobre cubiertas: foto top-1 73,9% (antes 75,5), techo ideal top-5 93,4% (94,0),
  confirmación simulada 84,7% de ensayos (top-5-only 84,3; sin guía 86,7/86,4), 82,7%
  promedio macro por consulta (82,1 top-5; antes 88,2/87,1), retiene la verdadera 99,0%,
  5,12 especies retenidas por ensayo (antes 3,69).
- Proxy combinado (macro en cubiertas + foto top-1 en no cubiertas): 79,8% vs 80,6% en T9
  → plano: se gana en las consultas nuevas pero se pierde en las ya cubiertas.
- Banco histórico (2.285 clases): fila regional 56,1% → 84,0% (1.919), taxa regionales en
  corpus 1.743 → 2.663; caracteres regionales 47,3% sin cambios; planta hospedera 0,3%.

Lectura honesta: GBIF es presencia de ocurrencias, no una señal de confirmación. Una especie
citada en muchos departamentos hace que cualquier departamento aislado sea poco
discriminante (más regiones por especie → más ensayos, muchos en departamentos grandes, y
más especies retenidas). La cobertura y el filtro por región de la clave mejoran de forma
real y medible, pero el objetivo de flujo completo (90-95%) NO mejora con esta fuente. La
pista sigue siendo cota superior optimista (se deriva de datos de la especie verdadera, y
las ocurrencias de GBIF pueden solaparse con las fuentes de las fotos del corpus); no existe
conjunto independiente etiquetado; 90-95% sigue SIN ser acierto confirmado por usuario.

## T13: auditoría de fuga por duplicados exactos (2026-12-23)

Pregunta: el protocolo LOO excluye solo la fila de la consulta; si hay una copia exacta
de la imagen en otra ruta, sería un vecino con similitud 1,0 e inflaría el top-1. Con los
md5 de las 48.904 imágenes del índice v17 se repitió el voto de producción excluyendo
TODAS las filas con el mismo md5 de la consulta (LOO honesto por contenido) y se comparó
con el protocolo publicado. El script `scripts/auditar_fuga_duplicados.py` reproduce
exactamente lo publicado (assert 72,1/88,3/92,5) y luego mide el otro protocolo.

Resultado: 2.394 grupos md5 / 5.009 filas; pooled top-1 72,1 → 72,3, top-3 88,3 → 88,1,
top-5 92,5 → 92,4 (por benchmark signo mixto, máximo ±2,4: web +2,4 top-1, ext3 −1,2).
Conclusión NEGATIVA: no hay fuga material; los números publicados no están inflados por
duplicados y deduplicar el índice no es una palanca de top-1.
