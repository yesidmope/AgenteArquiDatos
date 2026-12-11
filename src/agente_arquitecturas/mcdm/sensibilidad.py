"""Análisis de sensibilidad del ranking TOPSIS frente a variaciones de los pesos."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .topsis import Normalizacion, topsis


def perturbar_peso(pesos: np.ndarray, indice: int, delta: float) -> np.ndarray:
    """Multiplica el peso `indice` por (1 + delta) y reescala los demás proporcionalmente para que sumen 1."""
    w = np.asarray(pesos, dtype=float).copy()
    nuevo = min(max(w[indice] * (1.0 + delta), 0.0), 1.0)
    resto = 1.0 - w[indice]
    w_resto = np.delete(w, indice)
    if resto > 0:
        w_resto = w_resto * (1.0 - nuevo) / resto
    w = np.insert(w_resto, indice, nuevo)
    return w / w.sum()


@dataclass
class ResultadoSensibilidad:
    top1_base: int
    cambios_oat: list[dict] = field(default_factory=list)
    escenarios_oat: int = 0
    frecuencia_top1: np.ndarray | None = None
    estabilidad_montecarlo: float = 1.0


def analizar(matriz: np.ndarray, pesos: np.ndarray, tipos: np.ndarray, criterios: Sequence[str],
             deltas: Sequence[float], iteraciones: int, concentracion: float, semilla: int,
             normalizacion: Normalizacion = "vector") -> ResultadoSensibilidad:
    """Ejecuta análisis uno-a-la-vez (OAT) y Monte Carlo con muestreo Dirichlet alrededor de los pesos."""
    base = topsis(matriz, pesos, tipos, normalizacion)
    top1 = int(base.ranking[0])
    resultado = ResultadoSensibilidad(top1_base=top1)

    for i, criterio in enumerate(criterios):
        for delta in deltas:
            r = topsis(matriz, perturbar_peso(pesos, i, delta), tipos, normalizacion)
            resultado.escenarios_oat += 1
            if int(r.ranking[0]) != top1:
                resultado.cambios_oat.append({"criterio": criterio, "delta": float(delta), "nuevo_top1": int(r.ranking[0])})

    n_alt = matriz.shape[0]
    frecuencia = np.zeros(n_alt)
    if iteraciones > 0 and n_alt > 1:
        rng = np.random.default_rng(semilla)
        muestras = rng.dirichlet(np.asarray(pesos) * concentracion, size=iteraciones)
        for w in muestras:
            frecuencia[topsis(matriz, w, tipos, normalizacion).ranking[0]] += 1
        frecuencia /= iteraciones
    else:
        frecuencia[top1] = 1.0
    resultado.frecuencia_top1 = frecuencia
    resultado.estabilidad_montecarlo = float(frecuencia[top1])
    return resultado
