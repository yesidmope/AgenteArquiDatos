"""Ficha estructurada del caso de uso de IA.

El mismo esquema servirá como salida estructurada del LLM cuando el agente extraiga
la ficha a partir de una descripción en texto libre.
"""

from __future__ import annotations

from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class FichaCasoUso(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="Identificador corto del caso")
    nombre: str = Field(description="Nombre del caso de uso")
    descripcion: str = Field(default="", description="Descripción del caso de uso y su objetivo de IA")
    sector: str = Field(default="", description="Sector económico")
    origen: Literal["sintetico", "anonimizado", "publico"] = Field(
        default="sintetico", description="Procedencia del escenario")

    tipo_carga_ia: Literal["analitica_bi", "ml_clasico", "deep_learning", "ia_generativa_rag"] = Field(
        description="Tipo principal de carga analítica o de IA")
    volumen_datos: Literal["bajo", "medio", "alto", "muy_alto"] = Field(
        description="Volumen aproximado: bajo (GB), medio (cientos de GB), alto (TB), muy_alto (cientos de TB o más)")
    variedad_datos: Literal["estructurados", "semiestructurados", "no_estructurados", "mixtos"] = Field(
        description="Tipo predominante de datos")
    latencia_requerida: Literal["batch_diario", "intradia", "casi_tiempo_real", "tiempo_real"] = Field(
        description="Latencia de disponibilidad de los datos para el caso")
    crecimiento_esperado: Literal["bajo", "medio", "alto"] = Field(description="Crecimiento esperado de datos y uso")
    disponibilidad_requerida: Literal["estandar", "alta", "critica"] = Field(description="Exigencia de disponibilidad")
    sensibilidad_datos: Literal["publica", "interna", "confidencial", "regulada"] = Field(
        description="Clasificación de sensibilidad de los datos")
    linaje_explicabilidad: Literal["no", "deseable", "obligatorio"] = Field(
        description="Exigencia de linaje, trazabilidad y explicabilidad")
    num_fuentes: Literal["pocas", "varias", "muchas"] = Field(
        description="Número de fuentes: pocas (hasta 5), varias (6 a 20), muchas (más de 20)")
    entorno_despliegue: Literal["on_premise", "nube", "hibrido_multinube"] = Field(
        description="Entorno de despliegue de las fuentes y la plataforma")
    num_dominios: int = Field(ge=1, description="Número de dominios de negocio que producen o consumen los datos")
    autonomia_dominios: Literal["centralizada", "mixta", "descentralizada"] = Field(
        description="Modelo deseado de propiedad de los datos")
    necesidad_autoservicio: Literal["baja", "media", "alta"] = Field(description="Necesidad de autoservicio de datos")
    restriccion_presupuesto: Literal["baja", "media", "alta"] = Field(description="Qué tan restrictivo es el presupuesto")
    madurez_equipo: Literal["baja", "media", "alta"] = Field(description="Madurez técnica y organizacional en datos")
    plataforma_actual: Literal["ninguna", "data_warehouse", "data_lake", "mixta"] = Field(
        description="Plataforma analítica existente")
    tolerancia_migracion: Literal["baja", "media", "alta"] = Field(
        description="Tolerancia al esfuerzo y riesgo de migración")


def cargar_ficha(ruta) -> FichaCasoUso:
    with open(ruta, encoding="utf-8") as f:
        return FichaCasoUso.model_validate(yaml.safe_load(f))
