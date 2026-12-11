"""Rutas para el mockup HTML: devuelven los escenarios con la forma que consume el mockup."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool

from ...caracterizacion.ficha import FichaCasoUso
from ..core.servicio import servicio
from ..core.vista_mockup import construir_escenario

router = APIRouter(prefix="/mockup", tags=["mockup"])


def _evaluar_y_formatear(ficha: FichaCasoUso) -> dict:
    return construir_escenario(servicio.evaluar(ficha))


@router.get("/escenarios")
async def escenarios_mockup():
    """Evalúa todos los escenarios de referencia (equivale a datos_motor.js)."""
    def evaluar_todos():
        # ficha_id es el identificador que acepta GET /escenarios/{id} (nombre del archivo YAML).
        return [{**_evaluar_y_formatear(servicio.ficha_escenario(e["id"])), "ficha_id": e["id"]}
                for e in servicio.escenarios()]
    return {"escenarios": await run_in_threadpool(evaluar_todos)}


@router.post("/evaluar")
async def evaluar_mockup(ficha: FichaCasoUso):
    """Evalúa una ficha construida desde el formulario del mockup."""
    return await run_in_threadpool(_evaluar_y_formatear, ficha)
