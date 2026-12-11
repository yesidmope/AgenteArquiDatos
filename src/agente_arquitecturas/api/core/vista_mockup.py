"""Transforma el resultado del motor AHP-TOPSIS en la forma que consume el mockup HTML.

Es la fuente única de esa forma: la API (/mockup) y exportar_datos_mockup.py la usan.
"""

NOMBRES_CRITERIOS = {
    "C1": "Volumen y variedad de datos",
    "C2": "Latencia y procesamiento de eventos",
    "C3": "Escalabilidad y disponibilidad",
    "C4": "Soporte a cargas de IA/ML",
    "C5": "Gobierno, seguridad y linaje",
    "C6": "Integración e interoperabilidad",
    "C7": "Autonomía por dominio y autoservicio",
    "C8": "Costo total estimado",
    "C9": "Complejidad operativa y madurez requerida",
    "C10": "Esfuerzo de migración desde la plataforma actual",
}

NOMBRES_ALTERNATIVAS = {
    "DW": "Data Warehouse",
    "LH": "Data Lakehouse",
    "DM": "Data Mesh",
    "DF": "Data Fabric",
    "HY": "Arquitectura Híbrida",
}


def legible(valor) -> str:
    """Convierte un código de la ficha (p. ej. batch_diario) en texto legible."""
    texto = str(valor).replace("_", " ")
    return texto[:1].upper() + texto[1:]


def construir_caso(ficha: dict) -> dict:
    return {
        "sector": ficha.get("sector", ""),
        "latencia": legible(ficha.get("latencia_requerida", "")),
        "volumen": legible(ficha.get("volumen_datos", "")),
        "dominios": f"{ficha.get('num_dominios', '')} dominios, autonomía "
                    f"{str(ficha.get('autonomia_dominios', '')).replace('_', ' ')}",
        "descripcion": ficha.get("descripcion", ""),
        "num_dominios": ficha.get("num_dominios"),
        "variedad": ficha.get("variedad_datos", ""),
        "autonomia": ficha.get("autonomia_dominios", ""),
        "madurez": ficha.get("madurez_equipo", ""),
        "presupuesto": ficha.get("restriccion_presupuesto", ""),
        "tipo_carga": ficha.get("tipo_carga_ia", ""),
        "crecimiento": ficha.get("crecimiento_esperado", ""),
        "disponibilidad": ficha.get("disponibilidad_requerida", ""),
        "sensibilidad": ficha.get("sensibilidad_datos", ""),
        "linaje": ficha.get("linaje_explicabilidad", ""),
        "fuentes": ficha.get("num_fuentes", ""),
        "despliegue": ficha.get("entorno_despliegue", ""),
        "autoservicio": ficha.get("necesidad_autoservicio", ""),
        "plataforma": ficha.get("plataforma_actual", ""),
        "tolerancia": ficha.get("tolerancia_migracion", ""),
        "chips": [
            f"Sensibilidad: {legible(ficha.get('sensibilidad_datos', ''))}",
            f"Despliegue: {legible(ficha.get('entorno_despliegue', ''))}",
            f"Plataforma actual: {legible(ficha.get('plataforma_actual', ''))}",
            f"Tolerancia a migración: {legible(ficha.get('tolerancia_migracion', ''))}",
        ],
    }


def construir_escenario(resultado: dict) -> dict:
    """Recibe ResultadoEvaluacion.a_dict() y devuelve un escenario para datos_motor.js."""
    ficha = resultado["ficha"]
    cr_valores = []
    grupos = []
    for matriz in resultado["matrices_ahp"]:
        cr = max(matriz["cr_experto"], matriz["cr_combinada"])
        cr_valores.append(cr)
        grupos.append({"nombre": matriz["nombre"], "cr": cr})

    excluidas = [
        {
            "codigo": codigo,
            "nombre": NOMBRES_ALTERNATIVAS.get(codigo, codigo),
            "motivos": motivos,
        }
        for codigo, motivos in resultado["excluidas"].items()
    ]

    sensibilidad = resultado["sensibilidad"]
    return {
        "id": ficha["id"],
        "nombre": ficha["nombre"],
        "caso": construir_caso(ficha),
        "criterios": [
            {
                "codigo": codigo,
                "nombre": NOMBRES_CRITERIOS[codigo],
                "nivel": resultado["perfil"]["niveles"][codigo],
                "peso": resultado["pesos_globales"][codigo],
            }
            for codigo in sorted(resultado["pesos_globales"], key=lambda c: int(c[1:]))
        ],
        "ahp": {"cr_max": max(cr_valores), "grupos": grupos},
        "ranking": [
            {
                "codigo": codigo,
                "nombre": NOMBRES_ALTERNATIVAS.get(codigo, codigo),
                "cercania": resultado["cercania_vector"][codigo],
            }
            for codigo in resultado["ranking"]
        ],
        "excluidas": excluidas,
        "sensibilidad": {
            "estabilidad": sensibilidad["estabilidad_montecarlo"],
            "frecuencia_top1": sensibilidad["frecuencia_top1_montecarlo"],
            "cambios_top1_oat": len(sensibilidad["cambios_top1_oat"]),
            "escenarios_oat": sensibilidad["escenarios_oat"],
        },
        "spearman_normalizaciones": resultado["spearman_normalizaciones"],
        "advertencias": resultado["advertencias"],
    }
