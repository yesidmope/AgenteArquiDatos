"""Rutas del agente conversacional ArquiDatos (equivalente a routes/chat.py de la Sesión 5)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool

from ..core.servicio import servicio
from ..models.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["agente"])


@router.post("", response_model=ChatResponse)
async def conversar(solicitud: ChatRequest):
    try:
        r = await run_in_threadpool(servicio.preguntar, solicitud.ficha, solicitud.pregunta, solicitud.id_sesion)
    except RuntimeError as e:  # p. ej. falta GROQ_API_KEY o el proveedor no está configurado
        raise HTTPException(status_code=503, detail=str(e)) from e
    return ChatResponse(id_sesion=r.id_sesion, turno=r.turno, respuesta=r.respuesta, fuentes=r.fuentes,
                        herramientas=r.herramientas, verificacion=r.verificacion, tiempo_s=r.tiempo_s)


@router.delete("/{id_sesion}")
def cerrar_conversacion(id_sesion: str):
    if not servicio.cerrar_sesion(id_sesion):
        raise HTTPException(status_code=404, detail="La sesión no existe o ya fue cerrada.")
    return {"cerrada": id_sesion}
