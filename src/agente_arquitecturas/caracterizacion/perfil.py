"""Generación del perfil de requerimientos a partir de la ficha del caso."""

from __future__ import annotations

from dataclasses import dataclass, field

from .ficha import FichaCasoUso


@dataclass
class Perfil:
    niveles: dict[str, float]
    origen: dict[str, list[str]] = field(default_factory=dict)


def _niveles_de_variable(nombre: str, especificacion: dict, valor) -> dict[str, float]:
    if "opciones" in especificacion:
        clave = str(valor)
        if clave not in especificacion["opciones"]:
            raise ValueError(f"Valor {valor!r} de '{nombre}' sin mapeo en caracterizacion.yaml.")
        return especificacion["opciones"][clave]
    for rango in especificacion["rangos"]:
        if rango["hasta"] is None or valor <= rango["hasta"]:
            return rango["niveles"]
    raise ValueError(f"Valor {valor!r} de '{nombre}' fuera de los rangos definidos.")


def generar_perfil(ficha: FichaCasoUso, mapeo: dict, criterios: list[str], nivel_por_defecto: float) -> Perfil:
    """Asigna a cada criterio el máximo nivel aportado por las variables de la ficha."""
    aportes: dict[str, list[tuple[float, str]]] = {c: [] for c in criterios}
    for nombre, especificacion in mapeo["variables"].items():
        valor = getattr(ficha, nombre)
        for criterio, nivel in _niveles_de_variable(nombre, especificacion, valor).items():
            aportes[criterio].append((float(nivel), f"{nombre}={valor} -> {nivel}"))

    perfil = Perfil(niveles={})
    for criterio in criterios:
        if aportes[criterio]:
            perfil.niveles[criterio] = max(n for n, _ in aportes[criterio])
            perfil.origen[criterio] = [t for _, t in aportes[criterio]]
        else:
            perfil.niveles[criterio] = float(nivel_por_defecto)
            perfil.origen[criterio] = ["sin variables asociadas (nivel por defecto)"]
    return perfil
