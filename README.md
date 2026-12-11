# Agente de recomendación de arquitecturas modernas de datos

Prototipo del trabajo de grado MADSI: *Agente inteligente para la caracterización de casos de uso de inteligencia artificial y la recomendación multicriterio de arquitecturas modernas de datos*.

Este primer incremento implementa el **núcleo determinista** de la solución:

- modelo de caracterización (OE2);
- motor AHP-TOPSIS con análisis de sensibilidad (OE3);
- catálogo inicial de criterios y matriz de capacidades con fuentes por celda (OE1).

El componente RAG, el agente LLM y la interfaz se construirán sobre este núcleo. El LLM no modificará pesos, puntuaciones ni ranking: solo extraerá la ficha y explicará el resultado.

## Estructura

```
config/
  criterios.yaml          Jerarquía AHP (3 grupos, 10 criterios), alternativas y parámetros
  ahp_expertos.yaml       Juicios por pares de los expertos (hoy: marcador preliminar del autor)
  matriz_capacidades.csv  Capacidad 1-5 por alternativa y criterio, con justificación, fuentes y estado
  ajustes_matriz.yaml     Ajustes de la matriz según la ficha (p. ej., plataforma actual -> esfuerzo de migración)
  caracterizacion.yaml    Variables de la ficha -> niveles de requerimiento por criterio
  reglas_exclusion.yaml   Requisitos críticos y reglas específicas previas a TOPSIS
src/agente_arquitecturas/
  caracterizacion/        Ficha Pydantic (también será el esquema de salida estructurada del LLM) y perfil
  mcdm/                   ahp.py, topsis.py, sensibilidad.py
  motor.py                Orquestación del cálculo
  cli.py                  Línea de comandos: evaluar, indexar, buscar, evidencia-matriz
  rag/                    Ingesta de PDF, embeddings (Ollama), índice híbrido y evidencia para la matriz
  agente/                 LLM (Groq/Ollama), extracción, grafo LangGraph, explicación verificada, reporte y agente conversacional
docs/                     Diagrama del grafo (Mermaid y PNG) para el Apéndice D
config/corpus.csv         Catálogo bibliográfico: PDF -> cita APA, año y estado de la cita
config/rag.yaml           Parámetros del RAG, etiquetas y consultas de evidencia
datos/indice/             Índice generado (no se versiona)
evaluacion/escenarios/    Cinco escenarios sintéticos del capítulo 5 (A-E)
tests/                    Pruebas, incluida la verificación cruzada con pymcdm
```

## Instalación

Crea el entorno virtual **fuera de Google Drive** para evitar que se sincronicen miles de archivos:

```powershell
py -3.13 -m venv $env:USERPROFILE\.venvs\agente_arquitecturas
& $env:USERPROFILE\.venvs\agente_arquitecturas\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

## Uso

```powershell
# Un escenario
python -m agente_arquitecturas evaluar evaluacion\escenarios\escenario_a_reporting.yaml

# Todos los escenarios, guardando JSON y bitácora
python -m agente_arquitecturas evaluar evaluacion\escenarios --salida evaluacion\resultados

# Variar el peso del perfil del caso frente a los expertos
python -m agente_arquitecturas evaluar evaluacion\escenarios --alfa 0.3

# Pruebas (en Google Drive conviene no escribir bytecode, porque la sincronización puede dejar versiones desactualizadas)
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m pytest
```

En las fichas YAML, escribe `linaje_explicabilidad: "no"` entre comillas: sin comillas, YAML lo interpreta como un booleano y la ficha se rechaza.

## Modelo de decisión

1. **Perfil de requerimientos.** Cada variable de la ficha aporta niveles de 1 a 5 a uno o más criterios (`caracterizacion.yaml`). El nivel del criterio es el máximo aporte. En los criterios de costo, el nivel indica cuánto importa minimizar ese costo.
2. **Pesos con AHP jerárquico.** Para los grupos y para cada grupo de criterios se combinan dos matrices de comparación por pares:
   - matriz experta: agregación por media geométrica de los juicios del panel (AIJ);
   - matriz del caso: `a_ij = b^(l_i - l_j)`, con `b = 9^(1/4)`. Es consistente por construcción, y una diferencia de 4 niveles equivale a 9 en la escala de Saaty.
   - combinación: `A = A_exp^(1-α) · A_caso^α`. Esta fórmula conserva la reciprocidad. Con `α = 0` el ranking ya no depende del caso.
   - Se informa la razón de consistencia (CR) de la matriz experta y de la combinada. Peso global = peso del grupo × peso local.
3. **Matriz de capacidades** ajustada según la ficha (`ajustes_matriz.yaml`).
4. **Exclusiones.** Si el perfil exige un criterio con nivel 5, se excluyen las alternativas con capacidad ≤ 2 o con costo de 5. Además se aplican reglas específicas, como Data Mesh con menos de 3 dominios.
5. **Adecuación saturada.** En los criterios de beneficio se usa `min(capacidad, requerimiento)`. La capacidad que excede el requerimiento no suma puntos, de modo que el modelo no premia soluciones sobredimensionadas; el exceso se refleja en los criterios de costo.
6. **TOPSIS** con normalización vectorial, usada para el ranking principal, y min-max. Se informan ambas cercanías y la correlación de Spearman entre los dos rankings (enfoque 2N, Maêda et al., 2021).
7. **Sensibilidad.** Se varía cada peso por separado en ±10 % y ±20 % (OAT) y se ejecutan 1 000 simulaciones Monte Carlo con muestreo Dirichlet alrededor de los pesos. La estabilidad es el porcentaje de simulaciones en que se conserva el primer lugar.

## Base de conocimiento (RAG)

Requiere Ollama local con el modelo de embeddings multilingüe `bge-m3`, que es gratuito y no envía datos a terceros:

```powershell
ollama pull bge-m3
python -m agente_arquitecturas indexar            # construye datos/indice (reutiliza embeddings en caché)
python -m agente_arquitecturas buscar "retos del gobierno federado en data mesh" --arquitectura DM -k 5
python -m agente_arquitecturas evidencia-matriz   # evaluacion/evidencia_matriz.csv
```

- **Catálogo** (`config/corpus.csv`): asocia cada PDF de `../../Artículos` con su cita APA, año y estado (`en_documento`, `no_citado`, `discrepancia_edicion_...`, `..._verificar_...`). Si se agrega un PDF que no está en el catálogo, la indexación se detiene para impedir evidencia sin cita.
- **Ingesta**: texto por página con PyMuPDF; fragmentos de ~1.200 caracteres con solapamiento de 200 que conservan el rango de páginas. Se etiquetan arquitecturas (DW, LH, DM, DF, DL) y criterios (C1-C10) por palabras clave. Los fragmentos con alta densidad de citas, como las listas de referencias, se marcan y se omiten por defecto.
- **Recuperación híbrida**: similitud coseno con `bge-m3` y BM25, fusionados con Reciprocal Rank Fusion. Se puede filtrar por arquitectura, criterio, año mínimo o fuentes ya citadas en el documento.
- **Evidencia para la matriz**: `evidencia-matriz` propone, para cada celda alternativa × criterio, los 3 fragmentos más relevantes con cita y páginas. Son candidatos: deben leerse antes de citarlos.

## Agente LLM

Copia `.env.example` como `.env` y elige el proveedor:

- `LLM_PROVIDER=groq` con `GROQ_MODEL=openai/gpt-oss-120b`. Usa el nivel gratuito de Groq, que tiene límites de uso, y fue el modelo validado para este proyecto.
- `LLM_PROVIDER=ollama` funciona sin enviar datos a terceros, pero `llama3.2` (3B) produce explicaciones de baja calidad.

```powershell
# Recomendación explicada a partir de una ficha completa
python -m agente_arquitecturas recomendar --ficha evaluacion\escenarios\escenario_b_ia_gran_volumen.yaml

# A partir de texto libre: el LLM extrae la ficha; si faltan datos, el grafo los pide en consola (o --no-interactivo)
python -m agente_arquitecturas recomendar --texto "Una aseguradora quiere..." --id caso1 --nombre "Fraude"

# Preguntas de seguimiento con herramientas
python -m agente_arquitecturas conversar evaluacion\escenarios\escenario_e_multidominio.yaml --pregunta "¿Por qué no Data Mesh?"
```

**Flujo de `recomendar`.** Es un grafo LangGraph (`agente/grafo.py`), con su diagrama en `docs/grafo_recomendacion.png`, que puede regenerarse con `python -m agente_arquitecturas grafo --png`:

```
START ─┬─(ficha YAML)───────────────────────────────► calcular
       └─(--texto)─► extraer ─► validar ─┬─(faltan datos)─► completar (pausa) ─► validar
                                          └─────────────────► calcular
calcular ─► recuperar ─► redactar ─► verificar ─┬─(problemas, quedan reintentos)─► redactar
                                                 └─► finalizar ─► END
```

- **Enrutamiento determinista**, como el coordinador de `03_multiagente.py`: ningún LLM decide la ruta, y la recomendación la toma AHP-TOPSIS.
- **Pausa para completar datos:** `interrupt()` con `MemorySaver` y un `thread_id`. Si el texto no permite determinar variables, el grafo se detiene, pide los datos con sus opciones válidas y continúa. Los valores inválidos se vuelven a pedir. Con `--no-interactivo` se genera un borrador YAML.
- **Autocorrección acotada:** si el verificador encuentra citas no respaldadas, cifras no verificables, IDs inexistentes o listas deficientes, devuelve la explicación al redactor con observaciones concretas. El número de reescrituras se controla con `--reintentos`, que por defecto es 1.
- **Registro en el reporte y el JSON:** quedan las versiones evaluadas en `metadatos.autocorreccion`, los tiempos por etapa y los tokens.

La verificación de cada versión comprueba:
   - que la recomendación coincida con el motor; si no coincide, se restituye la del motor;
   - que no se citen fragmentos inexistentes;
   - qué proporción de afirmaciones documentales tiene fuente válida;
   - qué cifras no coinciden con el cálculo;
   - si hay listas vacías o repetidas;
   - **fidelidad de las citas**: un LLM evaluador clasifica cada afirmación documental como respaldada, parcial o no respaldada por el fragmento citado. Es una prerrevisión automática; la revisión manual sigue siendo la referencia y puede omitirse con `--sin-fidelidad`.

El reporte Markdown, el JSON y la bitácora se guardan en `evaluacion/resultados`.

**Cadena frente a agente.** `recomendar` es una cadena (LCEL) con pasos fijos y verificables. `conversar` es un agente ReAct (Yao et al., 2023) que decide qué herramientas usar.

**Agente conversacional** (`create_agent` de LangChain) con cuatro herramientas:
- `consultar_resultado`: devuelve el resultado calculado.
- `comparar_alternativas`: indica la contribución de cada criterio a la diferencia entre dos alternativas, para responder los “¿por qué?” con la causa real.
- `simular_cambios`: recalcula escenarios del tipo “¿qué pasaría si...?”.
- `buscar_evidencia`: consulta la literatura.

Para mantener la auditabilidad:
- La respuesta es estructurada (`response_format`) y separa el texto de las fuentes citadas.
- Los pasos están limitados con `AGENT_RECURSION_LIMIT`, que por defecto es 12.
- Se verifica que las fuentes citadas hayan sido recuperadas por `buscar_evidencia`.
- Se comprueba que las cifras provengan de las herramientas o de los fragmentos citados.
- Se evalúa la fidelidad de cada cita.
- `--verbose` muestra las llamadas a herramientas, y `--salida` las registra en la bitácora.
- En modo interactivo están disponibles los comandos `/memoria`, `/historial` y `/limpiar`.

**Memoria e identificador de sesión** (patrón de la Sesión 3 del seminario):
- `MEMORY_TYPE=buffer` envía todo el historial; `MEMORY_TYPE=window` envía solo los últimos `MEMORY_WINDOW_SIZE` turnos de pregunta y respuesta, para controlar los tokens.
- Solo se guardan preguntas y respuestas. Los resultados de las herramientas no se reenvían en turnos posteriores, porque son extensos.
- `--sesion experto1-escenarioE` identifica la conversación. Cada turno queda en la bitácora con su sesión y su número, lo que permite agrupar las evaluaciones por experto y escenario.

## Herramientas bibliográficas (para el autor)

Consultan APIs académicas gratuitas. No las usa el agente en tiempo de ejecución, para no introducir fuentes ajenas al corpus validado.

```powershell
# Contrasta cada PDF del catálogo con Crossref, y con OpenAlex si Crossref no lo encuentra (preprints de arXiv)
python -m agente_arquitecturas verificar-catalogo          # evaluacion/verificacion_catalogo.csv

# Busca literatura candidata por relevancia y marca la que ya está en el corpus
python -m agente_arquitecturas buscar-literatura "data fabric architecture governance" --desde 2020 --salida evaluacion/literatura_data_fabric.csv
```

- `verificar-catalogo` propone DOI, autores, revista y cita APA, e informa discrepancias de año (considera el año en línea y el impreso) o de primer autor.
- `config/corpus.csv` no se modifica automáticamente: los cambios deben revisarse.
- Crossref aplica límites de tasa; el comando reintenta con espera.
- OpenAlex sin clave comparte una cuota diaria con toda la IP pública. Opcionalmente se puede configurar `OPENALEX_API_KEY` y `CROSSREF_MAILTO` en `.env`.

## Despliegue en Railway

El despliegue usa dos servicios en el mismo proyecto de Railway:

1. **`ollama`**: servicio con la imagen Docker `ollama/ollama`, que sirve el modelo de embeddings `bge-m3` usado por el RAG. Sin dominio público.
   - Start command: `sh -c "ollama serve & sleep 5 && ollama pull bge-m3 && wait"`
   - Variable: `OLLAMA_HOST=[::]:11434` (para que otros servicios de Railway puedan conectarse por la red privada).
   - Volumen montado en `/root/.ollama`, para no volver a descargar el modelo en cada reinicio.
   - Requiere unos 2 GB de RAM.
2. **`arquidatos`**: este repositorio. Railway lo construye con Nixpacks y arranca con `railway.toml` (`/health` como health check).

Variables del servicio `arquidatos` (los secretos se configuran en Railway, nunca en el repositorio):

| Variable | Valor |
|---|---|
| `LLM_PROVIDER` | `groq` |
| `GROQ_API_KEY` | tu clave de Groq (secreto) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` |
| `OLLAMA_URL` | `http://ollama.railway.internal:11434` (ajusta `ollama` si el servicio tiene otro nombre) |

El índice RAG ya viene en `datos/indice/`, construido con `ollama/bge-m3`, así que no hay que reindexar. Para verificar el despliegue, abre `https://<tu-dominio>/health` y prueba `POST /chat`.

## Estado y pendientes

- Los juicios AHP y la matriz de capacidades son **preliminares del autor**. Las celdas marcadas como `preliminar_autor_requiere_fuente` (casi todo Data Fabric) necesitan respaldo bibliográfico.
- Para incorporar el panel, agrega cada experto en `ahp_expertos.yaml`. La agregación es automática y la CR se valida en cada ejecución.
- Siguiente fase: interfaz Streamlit basada en el mockup y ejecución del protocolo de evaluación con expertos.
