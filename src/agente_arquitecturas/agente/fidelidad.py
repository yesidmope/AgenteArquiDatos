"""Verificación de fidelidad: ¿los fragmentos citados respaldan lo que el texto les atribuye? (LLM como evaluador).

Es una prerrevisión automática; la revisión manual de citas sigue siendo la referencia para la evaluación formal.
El evaluador comparte sesgos con el generador cuando se usa el mismo modelo; conviene registrarlo como limitación.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from .esquemas import EvaluacionFidelidad

PROMPT_FIDELIDAD = ChatPromptTemplate.from_messages([
    ("system",
     "Eres un verificador estricto de citas. Recibes un texto y los fragmentos de las fuentes que cita. "
     "Identifica cada afirmación del texto que se atribuye a una fuente (por su etiqueta o por la cita autor-año) y "
     "decide si el FRAGMENTO de esa fuente la respalda. 'respaldada' solo si el fragmento lo dice explícitamente o se "
     "deduce de forma directa; 'parcial' si respalda solo una parte; 'no_respaldada' si no lo dice, lo contradice, "
     "exagera o generaliza su contenido, o si el fragmento no es pertinente (por ejemplo, una lista de referencias). "
     "No uses conocimiento externo: juzga solo con los fragmentos. Responde en español."),
    ("human", "Texto a verificar:\n{texto}\n\nFragmentos citados:\n{fragmentos}"),
])


def resumir(evaluacion: EvaluacionFidelidad) -> dict:
    juicios = evaluacion.juicios
    conteo = {v: sum(j.veredicto == v for j in juicios) for v in ("respaldada", "parcial", "no_respaldada")}
    return {
        "juicios": [j.model_dump() for j in juicios],
        **conteo,
        "tasa_respaldo": (conteo["respaldada"] / len(juicios)) if juicios else None,
    }


def evaluar_fidelidad(llm, texto: str, fragmentos: dict[str, str]) -> tuple[dict, dict]:
    """`fragmentos`: etiqueta de la fuente -> texto del fragmento. Devuelve (resumen, uso de tokens)."""
    from .flujo import _invocar_estructurado

    if not fragmentos:
        return {"juicios": [], "respaldada": 0, "parcial": 0, "no_respaldada": 0, "tasa_respaldo": None}, {}
    lista = "\n\n".join(f"[{etiqueta}]: {contenido}" for etiqueta, contenido in fragmentos.items())
    evaluacion, uso = _invocar_estructurado(llm, EvaluacionFidelidad, PROMPT_FIDELIDAD, {"texto": texto, "fragmentos": lista})
    return resumir(evaluacion), uso
