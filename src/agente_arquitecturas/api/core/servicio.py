"""Servicio que envuelve al motor AHP-TOPSIS y al agente conversacional para la API.

Equivale a `core/agent_core.py` de la Sesión 5: una instancia compartida que guarda el
estado (configuración, índice RAG, sesiones del agente) y que las rutas consultan.
"""

from __future__ import annotations

from pathlib import Path

from ...caracterizacion.ficha import FichaCasoUso, cargar_ficha
from ...config import cargar_configuracion
from ...motor import evaluar

RAIZ_PROYECTO = Path(__file__).resolve().parents[4]
DIRECTORIO_ESCENARIOS = RAIZ_PROYECTO / "evaluacion" / "escenarios"


class ServicioArquiDatos:
    def __init__(self) -> None:
        self.config = cargar_configuracion()
        self._indice = None
        self._indice_cargado = False
        self._llm = None
        self._sesiones: dict[str, object] = {}

    def escenarios(self) -> list[dict]:
        return [{"id": f.stem, "nombre": cargar_ficha(f).nombre}
                for f in sorted(DIRECTORIO_ESCENARIOS.glob("*.yaml"))]

    def ficha_escenario(self, escenario_id: str) -> FichaCasoUso | None:
        ruta = DIRECTORIO_ESCENARIOS / f"{escenario_id}.yaml"
        return cargar_ficha(ruta) if ruta.is_file() else None

    def evaluar(self, ficha: FichaCasoUso) -> dict:
        return evaluar(ficha, self.config).a_dict()

    def _indice_rag(self):
        # El índice se carga una sola vez; si no existe, el agente responde sin evidencia documental.
        if not self._indice_cargado:
            from ...rag.embeddings import crear_proveedor
            from ...rag.indice import cargar_config_rag, cargar_indice

            try:
                config_rag, directorio = cargar_config_rag()
                self._indice = cargar_indice(config_rag, directorio, crear_proveedor(config_rag))
            except FileNotFoundError:
                self._indice = None
            self._indice_cargado = True
        return self._indice

    def indice_disponible(self) -> bool:
        return self._indice_rag() is not None

    def _llm_agente(self):
        if self._llm is None:
            from ...agente.llm import crear_llm

            self._llm = crear_llm()  # lanza RuntimeError si falta la configuración del proveedor
        return self._llm

    def preguntar(self, ficha: FichaCasoUso, pregunta: str, id_sesion: str | None):
        from ...agente.conversacional import SesionAgente

        sesion = self._sesiones.get(id_sesion) if id_sesion else None
        if sesion is None:
            sesion = SesionAgente(ficha, self.config, self._indice_rag(), self._llm_agente(), id_sesion=id_sesion)
            self._sesiones[sesion.id_sesion] = sesion
        return sesion.preguntar(pregunta)

    def cerrar_sesion(self, id_sesion: str) -> bool:
        return self._sesiones.pop(id_sesion, None) is not None


servicio = ServicioArquiDatos()
