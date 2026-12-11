"""Rutas de evaluación multicriterio: escenarios de referencia y ranking AHP-TOPSIS."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool

from ...caracterizacion.ficha import FichaCasoUso
from ..core.servicio import servicio
from ..models.schemas import EscenarioResumen

router = APIRouter(tags=["evaluación"])


@router.get("/escenarios", response_model=list[EscenarioResumen])
def listar_escenarios():
    return servicio.escenarios()


@router.get("/escenarios/{escenario_id}", response_model=FichaCasoUso)
def obtener_escenario(escenario_id: str):
    ficha = servicio.ficha_escenario(escenario_id)
    if ficha is None:
        raise HTTPException(status_code=404, detail=f"No existe el escenario '{escenario_id}'.")
    return ficha


@router.post("/evaluar")
async def evaluar(ficha: FichaCasoUso):
    # El motor es síncrono y CPU-intensivo (Monte Carlo); se ejecuta fuera del bucle de eventos.
    return await run_in_threadpool(servicio.evaluar, ficha)
