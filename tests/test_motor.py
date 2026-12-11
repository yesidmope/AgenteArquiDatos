import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from agente_arquitecturas.caracterizacion.ficha import cargar_ficha
from agente_arquitecturas.caracterizacion.perfil import Perfil
from agente_arquitecturas.cli import main
from agente_arquitecturas.config import DIRECTORIO_POR_DEFECTO, cargar_configuracion
from agente_arquitecturas.motor import evaluar, matriz_de_decision

ESCENARIOS = Path(__file__).resolve().parents[1] / "evaluacion" / "escenarios"


@pytest.fixture(scope="module")
def config():
    return cargar_configuracion()


@pytest.fixture(scope="module")
def fichas():
    return {f.stem: cargar_ficha(f) for f in sorted(ESCENARIOS.glob("*.yaml"))}


def test_el_perfil_del_caso_cambia_pesos_y_recomendacion(config, fichas):
    resultados = {k: evaluar(f, config, sensibilidad=False) for k, f in fichas.items()}
    pesos = {tuple(round(w, 6) for w in r.pesos_globales.values()) for r in resultados.values()}
    assert len(pesos) == len(resultados)
    assert len({r.recomendacion for r in resultados.values()}) > 1


def test_alfa_cero_ignora_el_perfil_del_caso(config, fichas):
    pesos = {tuple(round(w, 9) for w in evaluar(f, config, alfa=0.0, sensibilidad=False).pesos_globales.values())
             for f in fichas.values()}
    assert len(pesos) == 1


def test_pesos_globales_suman_uno_y_matrices_expertas_son_consistentes(config, fichas):
    r = evaluar(next(iter(fichas.values())), config, sensibilidad=False)
    assert sum(r.pesos_globales.values()) == pytest.approx(1.0)
    assert all(m.cr_experto <= config.parametros["umbral_cr"] for m in r.matrices_ahp)


def test_ajuste_saturado_no_premia_capacidad_excedente():
    cfg = SimpleNamespace(parametros={"ajuste_requerimiento": "saturado"}, criterios=["C1", "C2"], tipos=np.array([1, -1]))
    perfil = Perfil(niveles={"C1": 2, "C2": 1})
    capacidades = np.array([[5.0, 4.0], [2.0, 2.0]])
    np.testing.assert_array_equal(matriz_de_decision(cfg, perfil, capacidades), [[2.0, 4.0], [2.0, 2.0]])


def test_reglas_de_exclusion_informan_motivo(config, fichas):
    ficha = fichas["escenario_e_multidominio"].model_copy(update={"num_dominios": 2})
    r = evaluar(ficha, config, sensibilidad=False)
    assert "DM" not in r.ranking
    assert any(m.startswith("R1_mesh_pocos_dominios") for m in r.excluidas["DM"])


def test_requisito_critico_excluye_capacidad_insuficiente(config, fichas):
    r = evaluar(fichas["escenario_d_eventos_baja_latencia"], config, sensibilidad=False)
    assert r.perfil.niveles["C2"] == 5
    assert any("C2" in m for m in r.excluidas["DW"])


def test_ajuste_de_matriz_por_plataforma_actual(config, fichas):
    ficha = fichas["escenario_a_reporting"].model_copy(update={"plataforma_actual": "ninguna"})
    r = evaluar(ficha, config, sensibilidad=False)
    assert {fila["C10"] for fila in r.matriz_capacidades.values()} == {1.0}


def test_configuracion_detecta_opcion_sin_mapeo(tmp_path):
    destino = tmp_path / "config"
    shutil.copytree(DIRECTORIO_POR_DEFECTO, destino)
    ruta = destino / "caracterizacion.yaml"
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    del datos["variables"]["latencia_requerida"]["opciones"]["tiempo_real"]
    ruta.write_text(yaml.safe_dump(datos, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="latencia_requerida"):
        cargar_configuracion(destino)


def test_sensibilidad_reproducible(config, fichas):
    ficha = fichas["escenario_c_integracion_hibrida"]
    assert evaluar(ficha, config).sensibilidad == evaluar(ficha, config).sensibilidad


def test_comparar_alternativas_identifica_criterios_decisivos(config, fichas):
    from agente_arquitecturas.motor import comparar_alternativas

    r = evaluar(fichas["escenario_e_multidominio"], config, sensibilidad=False)
    primero, ultimo = r.ranking[0], r.ranking[-1]
    comp = comparar_alternativas(r, config, primero, ultimo)
    filas = comp["criterios_por_impacto"]
    assert [abs(f["contribucion"]) for f in filas] == sorted((abs(f["contribucion"]) for f in filas), reverse=True)
    assert all(f["favorece_a"] == (primero if f["contribucion"] > 0 else ultimo) for f in filas if f["contribucion"] != 0)
    assert any(f["favorece_a"] == primero for f in filas)
    excluida = next(iter(r.excluidas))
    assert comparar_alternativas(r, config, primero, excluida)["alternativa_excluida"] == excluida


def test_cli_guarda_resultado_y_bitacora(tmp_path, capsys):
    assert main(["evaluar", str(ESCENARIOS / "escenario_b_ia_gran_volumen.yaml"), "--salida", str(tmp_path)]) == 0
    registro = json.loads((tmp_path / "B_ia_gran_volumen.json").read_text(encoding="utf-8"))
    assert registro["recomendacion"] == registro["ranking"][0]
    assert len((tmp_path / "bitacora.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert "B_ia_gran_volumen" in capsys.readouterr().out
