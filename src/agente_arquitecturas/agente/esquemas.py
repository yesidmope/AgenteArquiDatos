"""Esquemas de salida estructurada del LLM."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, create_model

from ..caracterizacion.ficha import FichaCasoUso

_CAMPOS_IDENTIFICACION = {"id", "nombre", "descripcion", "sector", "origen"}
CAMPOS_CARACTERIZACION = [c for c in FichaCasoUso.model_fields if c not in _CAMPOS_IDENTIFICACION]

# Borrador de ficha: mismas variables que la ficha, todas opcionales, para que el LLM deje en null
# lo que la descripción no permite determinar en vez de inventarlo.
FichaBorrador = create_model(
    "FichaBorrador",
    __doc__="Variables del caso de uso extraídas de una descripción en texto libre. Use null si el texto no lo indica.",
    **{c: (Optional[FichaCasoUso.model_fields[c].annotation],
           Field(default=None, description=FichaCasoUso.model_fields[c].description))
       for c in CAMPOS_CARACTERIZACION},
    sector=(Optional[str], Field(default=None, description="Sector económico si se menciona")),
)


class Afirmacion(BaseModel):
    texto: str = Field(description="Una afirmación de la justificación, en español")
    tipo: Literal["hecho_calculado", "evidencia_documental", "inferencia"] = Field(
        description="hecho_calculado: proviene del resultado del motor; evidencia_documental: se apoya en fragmentos E#; "
                    "inferencia: razonamiento propio sin fuente directa")
    fuentes: list[str] = Field(default_factory=list,
                               description="IDs de evidencia que la respaldan, p. ej. ['E1', 'E4']. Vacío si no aplica.")


class ExplicacionRecomendacion(BaseModel):
    resumen_ejecutivo: str = Field(description="Síntesis de 3 a 5 oraciones para un arquitecto de datos")
    recomendacion_principal: str = Field(description="Código de la alternativa en primer lugar del ranking (p. ej. LH)")
    alternativa_secundaria: Optional[str] = Field(default=None, description="Código de la alternativa en segundo lugar")
    justificacion: list[Afirmacion] = Field(description="Entre 4 y 8 afirmaciones que justifican la recomendación")
    condiciones_adopcion: list[str] = Field(description="Condiciones necesarias para que la recomendación funcione")
    riesgos: list[str] = Field(description="Riesgos de adoptar la recomendación")
    supuestos_y_limitaciones: list[str] = Field(description="Supuestos, incertidumbre y datos faltantes")


class FuenteCitada(BaseModel):
    cita: str = Field(description="Cita tal como la devolvió buscar_evidencia, p. ej. 'Bode et al. (2024)'")
    paginas: str = Field(description="Páginas tal como las devolvió buscar_evidencia, p. ej. 'p. 10' o 'pp. 3-4'")


class RespuestaConversacional(BaseModel):
    respuesta: str = Field(description="Respuesta en español para el usuario, en Markdown")
    fuentes: list[FuenteCitada] = Field(
        default_factory=list,
        description="Fuentes de la literatura usadas en la respuesta; solo las devueltas por buscar_evidencia en esta conversación")

class JuicioFidelidad(BaseModel):
    afirmacion: str = Field(description="Afirmación del texto que se apoya en la fuente, citada o parafraseada brevemente")
    fuente: str = Field(description="Etiqueta de la fuente tal como aparece en la lista de fragmentos")
    veredicto: Literal["respaldada", "parcial", "no_respaldada"] = Field(
        description="respaldada: el fragmento lo dice o se deduce directamente; parcial: solo una parte; "
                    "no_respaldada: el fragmento no lo dice, lo contradice o no es pertinente")
    motivo: str = Field(description="Justificación breve del veredicto")


class EvaluacionFidelidad(BaseModel):
    juicios: list[JuicioFidelidad] = Field(description="Un juicio por cada par afirmación-fuente")