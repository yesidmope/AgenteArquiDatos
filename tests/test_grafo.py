from pathlib import Path

import pytest
from langgraph.types import Command

from agente_arquitecturas.agente.esquemas import CAMPOS_CARACTERIZACION, Afirmacion, ExplicacionRecomendacion
from agente_arquitecturas.agente.grafo import construir_grafo
from agente_arquitecturas.caracterizacion.ficha import cargar_ficha
from agente_arquitecturas.config import cargar_configuracion

ESCENARIO = Path(__file__).resolve().parents[1] / "evaluacion" / "escenarios" / "escenario_b_ia_gran_volumen.yaml"


@pytest.fixture(scope="module")
def config():
    return cargar_configuracion()


@pytest.fixture(scope="module")
def ficha():
    return cargar_ficha(ESCENARIO)


def _explicacion(resultado):
    return ExplicacionRecomendacion(
        resumen_ejecutivo="Resumen del caso.", recomendacion_principal=resultado.recomendacion,
        alternativa_secundaria=resultado.alternativa_secundaria,
        justificacion=[Afirmacion(texto="Afirmación basada en el cálculo del motor.", tipo="hecho_calculado")],
        condiciones_adopcion=["Disponer de un catálogo de datos activo."], riesgos=["Aumento de la complejidad operativa."],
        supuestos_y_limitaciones=["Los valores de la matriz son preliminares."])


def test_ficha_completa_va_directo_al_calculo_sin_llm(config, ficha):
    app = construir_grafo(config)
    salida = app.invoke({"ficha": ficha}, {"configurable": {"thread_id": "t1"}})
    informe = salida["informe"]
    assert informe.resultado.recomendacion == salida["resultado"].ranking[0]
    assert informe.explicacion is None and informe.metadatos["intentos_redaccion"] == 0


def test_pausa_para_completar_datos_y_reanuda(config, ficha):
    valores = ficha.model_dump(include=set(CAMPOS_CARACTERIZACION))
    incompletos = {k: v for k, v in valores.items() if k not in ("num_dominios", "madurez_equipo")}
    app = construir_grafo(config, extractor=lambda _: (incompletos, ["madurez_equipo", "num_dominios"], {"total_tokens": 10}))
    hilo = {"configurable": {"thread_id": "t2"}}

    salida = app.invoke({"descripcion": "texto libre", "id_caso": "x", "nombre_caso": "Caso X"}, hilo)
    pausa = salida["__interrupt__"][0].value
    assert pausa["faltantes"] == ["num_dominios", "madurez_equipo"]  # orden de los campos de la ficha
    assert "alta" in pausa["opciones"]["madurez_equipo"]

    # Un valor inválido se descarta y se vuelve a pedir.
    salida = app.invoke(Command(resume={"madurez_equipo": "altísima", "num_dominios": 3}), hilo)
    assert salida["__interrupt__"][0].value["faltantes"] == ["madurez_equipo"]

    salida = app.invoke(Command(resume={"madurez_equipo": "alta"}), hilo)
    assert "__interrupt__" not in salida
    assert salida["ficha"].num_dominios == 3 and salida["ficha"].madurez_equipo == "alta"
    assert salida["informe"].metadatos["uso_tokens"] == {"total_tokens": 10}


def test_autocorreccion_reescribe_con_retroalimentacion(config, ficha):
    retroalimentaciones = []

    def redactor(_ficha, resultado, _evidencias, retro):
        retroalimentaciones.append(retro)
        return _explicacion(resultado), {"total_tokens": 100}

    verificaciones = iter([
        {"recomendacion_coincide": True, "fidelidad": {"no_respaldada": 1, "juicios": [
            {"afirmacion": "X reduce costos 40 %", "fuente": "E2", "veredicto": "no_respaldada", "motivo": "El fragmento no lo dice."}]}},
        {"recomendacion_coincide": True, "fidelidad": {"no_respaldada": 0, "juicios": []}},
    ])
    app = construir_grafo(config, redactor=redactor, verificador=lambda *_: (next(verificaciones), {"total_tokens": 5}))
    informe = app.invoke({"ficha": ficha}, {"configurable": {"thread_id": "t3"}})["informe"]

    assert informe.metadatos["intentos_redaccion"] == 2
    assert retroalimentaciones[0] == "" and "X reduce costos 40 %" in retroalimentaciones[1]
    assert [a["requeria_correccion"] for a in informe.metadatos["autocorreccion"]] == [True, False]
    assert informe.metadatos["uso_tokens"] == {"total_tokens": 210}


def test_autocorreccion_respeta_el_limite_de_reintentos(config, ficha):
    siempre_falla = lambda *_: ({"recomendacion_coincide": True, "numeros_no_verificados": ["99 %"]}, {})
    app = construir_grafo(config, max_reintentos=1, redactor=lambda f, r, e, x: (_explicacion(r), {}), verificador=siempre_falla)
    informe = app.invoke({"ficha": ficha}, {"configurable": {"thread_id": "t4"}})["informe"]
    assert informe.metadatos["intentos_redaccion"] == 2
    assert informe.verificacion["numeros_no_verificados"] == ["99 %"]
