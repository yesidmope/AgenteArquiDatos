from pathlib import Path

import pytest

from agente_arquitecturas.agente.esquemas import CAMPOS_CARACTERIZACION, Afirmacion, ExplicacionRecomendacion
from agente_arquitecturas.agente.flujo import EvidenciaCitada, Informe, completar_ficha, resumen_para_llm, verificar
from agente_arquitecturas.agente.reporte import generar_markdown
from agente_arquitecturas.caracterizacion.ficha import cargar_ficha
from agente_arquitecturas.config import cargar_configuracion
from agente_arquitecturas.motor import evaluar
from agente_arquitecturas.rag.indice import Evidencia
from agente_arquitecturas.rag.ingesta import Fragmento

ESCENARIO = Path(__file__).resolve().parents[1] / "evaluacion" / "escenarios" / "escenario_b_ia_gran_volumen.yaml"


@pytest.fixture(scope="module")
def contexto():
    config = cargar_configuracion()
    ficha = cargar_ficha(ESCENARIO)
    resultado = evaluar(ficha, config, sensibilidad=False)
    frag = Fragmento(id="x#0", archivo="x.pdf", cita="Autor (2024)", anio=2024, estado_cita="en_documento",
                     pagina_inicio=3, pagina_fin=3, texto="A lakehouse supports machine learning workloads.")
    evidencias = [EvidenciaCitada("E1", Evidencia(frag, 0.1, 0.8, 1, 1))]
    return config, ficha, resultado, evidencias, resumen_para_llm(resultado, config)


def _explicacion(resultado, **cambios):
    base = dict(
        resumen_ejecutivo=f"Se recomienda la alternativa con cercanía {resultado.cercania_vector[resultado.recomendacion]:.3f}.",
        recomendacion_principal=resultado.recomendacion, alternativa_secundaria=resultado.alternativa_secundaria,
        justificacion=[Afirmacion(texto="El lakehouse soporta cargas de aprendizaje automático E1.", tipo="evidencia_documental", fuentes=["E1"]),
                       Afirmacion(texto="El soporte a IA tiene el mayor peso del perfil.", tipo="hecho_calculado")],
        condiciones_adopcion=["Disponer de un catálogo de datos activo."],
        riesgos=["Aumento de la complejidad operativa inicial."],
        supuestos_y_limitaciones=["Los valores de la matriz son preliminares."],
    )
    return ExplicacionRecomendacion(**{**base, **cambios})


def test_verificacion_de_explicacion_fiel(contexto):
    config, _, resultado, evidencias, resumen = contexto
    v = verificar(_explicacion(resultado), resultado, evidencias, resumen, config)
    assert v["recomendacion_coincide"] and v["secundaria_coincide"]
    assert v["trazabilidad_documental"] == 1.0
    assert v["ids_citados_invalidos"] == [] and v["numeros_no_verificados"] == [] and v["listas_deficientes"] == []


def test_acepta_nombre_de_la_alternativa_en_vez_del_codigo(contexto):
    config, _, resultado, evidencias, resumen = contexto
    nombre = config.nombres_alternativas[resultado.recomendacion]
    assert verificar(_explicacion(resultado, recomendacion_principal=nombre), resultado, evidencias, resumen, config)["recomendacion_coincide"]


def test_detecta_alteraciones_citas_invalidas_cifras_y_listas_vacias(contexto):
    config, _, resultado, evidencias, resumen = contexto
    otra = next(a for a in resultado.ranking if a != resultado.recomendacion)
    ex = _explicacion(
        resultado, recomendacion_principal=otra, resumen_ejecutivo="La cercanía es 0.555 y reduce costos 37 %.",
        justificacion=[Afirmacion(texto="Afirmación con fuente inexistente sobre el lakehouse.", tipo="evidencia_documental", fuentes=["E9"]),
                       Afirmacion(texto="Afirmación con demasiadas fuentes citadas a la vez.", tipo="evidencia_documental",
                                  fuentes=["E1", "E1", "E1", "E1"])],
        riesgos=["Inferencia", "Inferencia"])
    v = verificar(ex, resultado, evidencias, resumen, config)
    assert not v["recomendacion_coincide"]
    assert v["ids_citados_invalidos"] == ["E9"]
    assert v["trazabilidad_documental"] == 0.0
    assert v["afirmaciones_con_exceso_de_fuentes"] == 1
    assert v["numeros_no_verificados"] == ["0.555", "37 %"]
    assert "riesgos" in v["listas_deficientes"]


def test_cifra_de_la_literatura_citada_no_se_marca(contexto):
    config, _, resultado, evidencias, resumen = contexto
    frag = evidencias[0].evidencia.fragmento
    con_cifra = EvidenciaCitada("E1", Evidencia(Fragmento(**{**frag.a_dict(), "texto": frag.texto + " Access improved by 62%."}),
                                                0.1, 0.8, 1, 1))
    ex = _explicacion(resultado, resumen_ejecutivo="La accesibilidad mejora un 62 % y otra cifra inventada de 27 %.")
    assert verificar(ex, resultado, [con_cifra], resumen, config)["numeros_no_verificados"] == ["27 %"]


def test_completar_ficha_informa_faltantes(contexto):
    _, ficha, _, _, _ = contexto
    valores = ficha.model_dump(include=set(CAMPOS_CARACTERIZACION))
    del valores["num_dominios"]
    completa, faltantes = completar_ficha(valores, "x", "Caso")
    assert completa is None and faltantes == ["num_dominios"]
    completa, faltantes = completar_ficha({**valores, "num_dominios": 3}, "x", "Caso")
    assert faltantes == [] and completa.num_dominios == 3


def test_reporte_resuelve_citas_e_informa_verificacion(contexto):
    config, _, resultado, evidencias, resumen = contexto
    ex = _explicacion(resultado)
    informe = Informe(resultado, evidencias, ex, verificar(ex, resultado, evidencias, resumen, config), {"modelo": "prueba"})
    md = generar_markdown(informe, config)
    assert "(Autor (2024), p. 3)" in md and "E1." not in md.split("## Evidencia recuperada")[0]
    assert config.nombres_alternativas[resultado.recomendacion] in md
    assert "## Verificación automática" in md


def test_registro_de_herramientas_y_verificacion_conversacional():
    from langchain_core.messages import AIMessage, ToolMessage

    from agente_arquitecturas.agente.conversacional import _normalizar, registrar_herramientas, verificar_respuesta
    from agente_arquitecturas.agente.esquemas import FuenteCitada, RespuestaConversacional

    mensajes = [
        AIMessage(content="", tool_calls=[{"name": "buscar_evidencia", "args": {"consulta": "data mesh"}, "id": "t1"}]),
        ToolMessage(content='[{"cita": "Bode et al. (2024)", "paginas": "p. 10", "texto": "..."}]', tool_call_id="t1"),
        AIMessage(content="respuesta final"),
    ]
    llamadas = registrar_herramientas(mensajes)
    assert llamadas == [{"herramienta": "buscar_evidencia", "argumentos": {"consulta": "data mesh"},
                         "resultado": '[{"cita": "Bode et al. (2024)", "paginas": "p. 10", "texto": "..."}]'}]

    recuperadas = {(_normalizar("Bode et al. (2024)"), _normalizar("p. 10"))}
    respuesta = RespuestaConversacional(
        respuesta="Data Fabric obtiene 0.611 frente a 0.333 de Data Mesh.",
        fuentes=[FuenteCitada(cita="Bode et al.(2024)", paginas="p.10"), FuenteCitada(cita="Dehghani (2022)", paginas="p. 5")])
    v = verificar_respuesta(respuesta, recuperadas, [0.611])
    assert v["fuentes_no_recuperadas"] == ["Dehghani (2022), p. 5"]
    assert v["numeros_no_verificados"] == ["0.333"]


def test_citas_textuales_deben_aparecer_en_el_fragmento():
    from agente_arquitecturas.agente.conversacional import citas_textuales_no_verificadas

    fragmento = "Data Mesh offers a promising\napproach to managing complex data ecosystems."
    texto = ('Según la fuente, “Data Mesh offers a promising approach to managing complex data ecosystems.” '
             'y también “Data Mesh reemplaza al data warehouse en todos los casos”.')
    assert citas_textuales_no_verificadas(texto, [fragmento]) == ["Data Mesh reemplaza al data warehouse en todos los casos"]


def test_atribuciones_distinguen_requisito_de_capacidad():
    from agente_arquitecturas.agente.conversacional import atribuciones_no_coherentes

    requisitos = {"C4": 2.0}
    capacidades = {"DM": {"C4": 4.0}}
    alias = {"Data Mesh": "DM", "DM": "DM"}
    malo = "Data Mesh tiene C4 = 2, por lo que soporta IA básica."
    bueno = "Data Mesh tiene C4 = 4, por encima de lo que exige el caso (2)."
    assert atribuciones_no_coherentes(malo, requisitos, capacidades, alias) == ["DM C4 = 2 (coincide con el requisito del caso; capacidad 4)"]
    assert atribuciones_no_coherentes(bueno, requisitos, capacidades, alias) == []

def test_resumen_de_fidelidad():
    from agente_arquitecturas.agente.esquemas import EvaluacionFidelidad, JuicioFidelidad
    from agente_arquitecturas.agente.fidelidad import resumir

    juicios = [JuicioFidelidad(afirmacion="a", fuente="E1", veredicto="respaldada", motivo="ok"),
               JuicioFidelidad(afirmacion="b", fuente="E2", veredicto="no_respaldada", motivo="lista de referencias"),
               JuicioFidelidad(afirmacion="c", fuente="E1", veredicto="parcial", motivo="solo una parte"),
               JuicioFidelidad(afirmacion="d", fuente="E3", veredicto="respaldada", motivo="ok")]
    r = resumir(EvaluacionFidelidad(juicios=juicios))
    assert (r["respaldada"], r["parcial"], r["no_respaldada"]) == (2, 1, 1)
    assert r["tasa_respaldo"] == 0.5
    assert resumir(EvaluacionFidelidad(juicios=[]))["tasa_respaldo"] is None

def test_ventana_de_memoria_recorta_por_turnos_completos():
    from langchain_core.messages import AIMessage, HumanMessage

    from agente_arquitecturas.agente.conversacional import ventana_de_memoria

    historial = [m for i in range(5) for m in (HumanMessage(content=f"p{i}"), AIMessage(content=f"r{i}"))]
    assert ventana_de_memoria(historial, "buffer", 2) == historial
    ventana = ventana_de_memoria(historial, "window", 2)
    assert [m.content for m in ventana] == ["p3", "r3", "p4", "r4"]
    assert isinstance(ventana[0], HumanMessage)
    assert ventana_de_memoria(historial, "window", 0) == []
    with pytest.raises(ValueError, match="MEMORY_TYPE"):
        ventana_de_memoria(historial, "resumen", 2)