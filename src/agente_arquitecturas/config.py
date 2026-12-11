"""Carga y validación de la configuración del modelo de decisión."""

from __future__ import annotations

import csv
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .caracterizacion.ficha import FichaCasoUso
from .mcdm.topsis import BENEFICIO, COSTO

DIRECTORIO_POR_DEFECTO = Path(__file__).resolve().parents[2] / "config"


@dataclass
class Configuracion:
    version: str
    grupos: dict[str, dict]
    criterios: list[str]
    info_criterios: dict[str, dict]
    tipos: np.ndarray
    alternativas: list[str]
    nombres_alternativas: dict[str, str]
    matriz_base: np.ndarray  # alternativas x criterios
    celdas: dict[tuple[str, str], dict]  # metadatos por (alternativa, criterio)
    ajustes_matriz: dict
    expertos: list[dict]
    caracterizacion: dict
    exclusion: dict
    parametros: dict

    def grupo_de(self, criterio: str) -> str:
        return next(g for g, d in self.grupos.items() if criterio in d["criterios"])


def _leer_yaml(ruta: Path) -> dict:
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def cargar_configuracion(directorio: str | Path | None = None) -> Configuracion:
    d = Path(directorio) if directorio else DIRECTORIO_POR_DEFECTO
    base = _leer_yaml(d / "criterios.yaml")
    criterios = [c for g in base["grupos"].values() for c in g["criterios"]]
    alternativas = list(base["alternativas"])

    matriz = np.full((len(alternativas), len(criterios)), np.nan)
    celdas: dict[tuple[str, str], dict] = {}
    with open(d / "matriz_capacidades.csv", encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            a, c = fila["alternativa"], fila["criterio"]
            if a not in alternativas or c not in criterios:
                raise ValueError(f"Celda desconocida en matriz_capacidades.csv: {a}, {c}.")
            if (a, c) in celdas:
                raise ValueError(f"Celda duplicada en matriz_capacidades.csv: {a}, {c}.")
            matriz[alternativas.index(a), criterios.index(c)] = float(fila["valor"])
            celdas[(a, c)] = fila

    config = Configuracion(
        version=str(base.get("version", "")),
        grupos=base["grupos"],
        criterios=criterios,
        info_criterios=base["criterios"],
        tipos=np.array([BENEFICIO if base["criterios"][c]["tipo"] == "beneficio" else COSTO for c in criterios]),
        alternativas=alternativas,
        nombres_alternativas=base["alternativas"],
        matriz_base=matriz,
        celdas=celdas,
        ajustes_matriz=_leer_yaml(d / "ajustes_matriz.yaml"),
        expertos=_leer_yaml(d / "ahp_expertos.yaml")["expertos"],
        caracterizacion=_leer_yaml(d / "caracterizacion.yaml"),
        exclusion=_leer_yaml(d / "reglas_exclusion.yaml"),
        parametros=base["parametros"],
    )
    validar_configuracion(config)
    return config


def _opciones_literal(campo: str) -> set[str] | None:
    anotacion = FichaCasoUso.model_fields[campo].annotation
    if typing.get_origin(anotacion) is typing.Literal:
        return {str(v) for v in typing.get_args(anotacion)}
    return None


def validar_configuracion(config: Configuracion) -> None:
    """Detecta inconsistencias entre los archivos de configuración y la ficha."""
    errores: list[str] = []
    if np.isnan(config.matriz_base).any():
        faltan = [f"{config.alternativas[i]}-{config.criterios[j]}" for i, j in np.argwhere(np.isnan(config.matriz_base))]
        errores.append(f"Celdas sin valor en matriz_capacidades.csv: {faltan}")
    if set(config.info_criterios) != set(config.criterios):
        errores.append("Los criterios de 'criterios' y de 'grupos' no coinciden en criterios.yaml.")

    for variable, especificacion in config.caracterizacion["variables"].items():
        if variable not in FichaCasoUso.model_fields:
            errores.append(f"caracterizacion.yaml: variable '{variable}' no existe en la ficha.")
            continue
        opciones = _opciones_literal(variable)
        if "opciones" in especificacion and opciones is not None:
            mapeadas = {str(k) for k in especificacion["opciones"]}
            if mapeadas != opciones:
                errores.append(f"caracterizacion.yaml: '{variable}' mapea {sorted(mapeadas)} pero la ficha admite {sorted(opciones)}.")
        niveles = (especificacion.get("opciones") or {}).values() if "opciones" in especificacion else \
            [r["niveles"] for r in especificacion.get("rangos", [])]
        for n in niveles:
            for criterio in n:
                if criterio not in config.criterios:
                    errores.append(f"caracterizacion.yaml: criterio desconocido '{criterio}' en '{variable}'.")

    for variable, valores in config.ajustes_matriz.items():
        if variable not in FichaCasoUso.model_fields:
            errores.append(f"ajustes_matriz.yaml: variable '{variable}' no existe en la ficha.")
        for ajustes in (valores or {}).values():
            for criterio, por_alt in (ajustes or {}).items():
                if criterio not in config.criterios or set(por_alt) - set(config.alternativas):
                    errores.append(f"ajustes_matriz.yaml: ajuste inválido en '{variable}' / '{criterio}'.")

    for regla in config.exclusion.get("reglas", []):
        if regla["alternativa"] not in config.alternativas:
            errores.append(f"reglas_exclusion.yaml: alternativa desconocida en {regla['id']}.")
        for cond in regla["si_cualquiera"]:
            if cond["variable"] not in FichaCasoUso.model_fields:
                errores.append(f"reglas_exclusion.yaml: variable desconocida en {regla['id']}.")

    if not config.expertos:
        errores.append("ahp_expertos.yaml: no hay expertos definidos.")
    if errores:
        raise ValueError("Configuración inválida:\n- " + "\n- ".join(errores))
