"""Interfaz de línea de comandos del motor de recomendación y del RAG.

Uso:
    python -m agente_arquitecturas evaluar evaluacion/escenarios/escenario_a_reporting.yaml
    python -m agente_arquitecturas evaluar evaluacion/escenarios --salida evaluacion/resultados
    python -m agente_arquitecturas indexar
    python -m agente_arquitecturas buscar "gobierno federado en data mesh" --arquitectura DM
    python -m agente_arquitecturas evidencia-matriz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .caracterizacion.ficha import cargar_ficha
from .config import cargar_configuracion
from .motor import ResultadoEvaluacion, evaluar

FICHA_CONVERSAR_POR_DEFECTO = "evaluacion/escenarios/escenario_a_reporting.yaml"


def formatear(r: ResultadoEvaluacion, nombres: dict[str, str]) -> str:
    lineas = [f"=== {r.ficha.id}: {r.ficha.nombre} ===",
              "Perfil de requerimientos (nivel 1-5): " + ", ".join(f"{c}={n:g}" for c, n in r.perfil.niveles.items()),
              "Pesos globales: " + ", ".join(f"{c}={w:.3f}" for c, w in r.pesos_globales.items()),
              "CR (experta / combinada): " + ", ".join(f"{m.nombre}={m.cr_experto:.3f}/{m.cr_combinada:.3f}" for m in r.matrices_ahp)]
    for a in r.ajustes_aplicados:
        lineas.append(f"Ajuste de matriz: {a}")
    for alt, motivos in r.excluidas.items():
        lineas.append(f"Excluida {alt}: " + " | ".join(motivos))
    lineas.append("Ranking TOPSIS (vector | min-max):")
    for pos, alt in enumerate(r.ranking, 1):
        lineas.append(f"  {pos}. {nombres[alt]:<70} {r.cercania_vector[alt]:.3f} | {r.cercania_minmax[alt]:.3f}")
    if r.spearman_normalizaciones is not None:
        lineas.append(f"Spearman entre normalizaciones: {r.spearman_normalizaciones:.3f}")
    if r.sensibilidad:
        s = r.sensibilidad
        lineas.append(f"Sensibilidad: estabilidad Monte Carlo del primer lugar = {s['estabilidad_montecarlo']:.1%}; "
                      f"cambios de primer lugar en OAT = {len(s['cambios_top1_oat'])}/{s['escenarios_oat']}")
    for a in r.advertencias:
        lineas.append(f"ADVERTENCIA: {a}")
    return "\n".join(lineas)


def _comando_evaluar(args: argparse.Namespace) -> int:
    config = cargar_configuracion(args.config)
    ruta = Path(args.ficha)
    fichas = sorted(ruta.glob("*.yaml")) if ruta.is_dir() else [ruta]
    if not fichas:
        print(f"No se encontraron fichas en {ruta}.", file=sys.stderr)
        return 1
    salida = Path(args.salida) if args.salida else None
    if salida:
        salida.mkdir(parents=True, exist_ok=True)
    for f in fichas:
        resultado = evaluar(cargar_ficha(f), config, alfa=args.alfa)
        print(formatear(resultado, config.nombres_alternativas) + "\n")
        if salida:
            registro = {"marca_tiempo": datetime.now(timezone.utc).isoformat(), "version_motor": __version__,
                        "archivo_ficha": f.name, **resultado.a_dict()}
            (salida / f"{resultado.ficha.id}.json").write_text(json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8")
            with open(salida / "bitacora.jsonl", "a", encoding="utf-8") as b:
                b.write(json.dumps(registro, ensure_ascii=False) + "\n")
    return 0


def _rag(args: argparse.Namespace):
    from .rag.embeddings import crear_proveedor
    from .rag.indice import cargar_config_rag

    config_rag, directorio = cargar_config_rag(args.config)
    return config_rag, directorio, crear_proveedor(config_rag)


def _comando_indexar(args: argparse.Namespace) -> int:
    from .rag.indice import construir_indice

    config_rag, directorio, proveedor = _rag(args)
    indice = construir_indice(config_rag, directorio, proveedor)
    m = indice.manifiesto
    print(f"Índice listo: {m['documentos']} documentos, {m['fragmentos']} fragmentos ({m['embeddings']}).")
    return 0


def _comando_buscar(args: argparse.Namespace) -> int:
    from .rag.indice import cargar_indice

    config_rag, directorio, proveedor = _rag(args)
    indice = cargar_indice(config_rag, directorio, proveedor)
    resultados = indice.buscar(args.consulta, k=args.k, candidatos=int(config_rag["busqueda"]["candidatos"]),
                               arquitecturas=args.arquitectura, criterios=args.criterio, anio_minimo=args.desde,
                               solo_citadas=args.solo_citadas)
    if not resultados:
        print("Sin resultados con esos filtros.")
    for n, ev in enumerate(resultados, 1):
        f = ev.fragmento
        print(f"[{n}] {f.cita}, {f.paginas}  (similitud {ev.similitud:.3f}; {f.archivo})")
        print(f"    {f.texto[:args.largo]}{'...' if len(f.texto) > args.largo else ''}\n")
    return 0


def _comando_evidencia_matriz(args: argparse.Namespace) -> int:
    import csv

    from .rag.indice import cargar_indice, evidencia_matriz

    config_rag, directorio, proveedor = _rag(args)
    config = cargar_configuracion(directorio)
    indice = cargar_indice(config_rag, directorio, proveedor)
    filas = evidencia_matriz(indice, config_rag, config.alternativas, config.criterios, args.por_celda)
    for fila in filas:
        celda = config.celdas[(fila["alternativa"], fila["criterio"])]
        fila["valor_actual"] = celda["valor"]
        fila["fuentes_actuales"] = celda["fuentes_candidatas"]
    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    columnas = ["alternativa", "criterio", "valor_actual", "fuentes_actuales", "posicion", "cita", "paginas",
                "similitud", "fragmento", "archivo", "consulta"]
    # utf-8-sig para que Excel abra correctamente las tildes.
    with open(salida, "w", encoding="utf-8-sig", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)
    print(f"{len(filas)} evidencias candidatas guardadas en {salida}. Revíselas antes de citarlas.")
    return 0


def _cargar_indice_opcional(config_rag: dict, directorio: Path, proveedor):
    from .rag.indice import cargar_indice

    try:
        return cargar_indice(config_rag, directorio, proveedor)
    except FileNotFoundError:
        print("Aviso: no hay índice RAG; la explicación no tendrá evidencia documental. Ejecute 'indexar'.", file=sys.stderr)
        return None


def _pedir_datos(pausa: dict) -> dict:
    """Pide en consola los campos que el grafo no pudo determinar, mostrando las opciones válidas."""
    print("\nLa descripción no permite determinar algunas variables. Complételas:")
    respuestas: dict = {}
    for campo in pausa["faltantes"]:
        opciones = pausa["opciones"][campo]
        if isinstance(opciones, list):
            print(f"  {campo}: " + ", ".join(f"{i}) {o}" for i, o in enumerate(opciones, 1)))
            valor = input("    elija número u opción: ").strip()
            respuestas[campo] = opciones[int(valor) - 1] if valor.isdigit() and 1 <= int(valor) <= len(opciones) else valor
        else:
            valor = input(f"  {campo} ({opciones}): ").strip()
            respuestas[campo] = int(valor) if valor.lstrip("-").isdigit() else valor
    return respuestas


def _comando_recomendar(args: argparse.Namespace) -> int:
    import uuid

    import yaml
    from langgraph.types import Command

    from .agente.grafo import construir_grafo
    from .agente.llm import crear_llm
    from .agente.reporte import generar_markdown

    config_rag, directorio, proveedor = _rag(args)
    config = cargar_configuracion(directorio)
    llm = crear_llm()
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    app = construir_grafo(config, _cargar_indice_opcional(config_rag, directorio, proveedor), config_rag, llm,
                          verificar_fidelidad=not args.sin_fidelidad, max_reintentos=args.reintentos)
    hilo = {"configurable": {"thread_id": args.sesion or f"recomendacion-{uuid.uuid4().hex[:8]}"}}

    if args.ficha:
        estado = app.invoke({"ficha": cargar_ficha(args.ficha)}, hilo)
    else:
        descripcion = Path(args.texto[1:]).read_text(encoding="utf-8") if args.texto.startswith("@") else args.texto
        estado = app.invoke({"descripcion": descripcion, "id_caso": args.id, "nombre_caso": args.nombre or args.id}, hilo)
        while "__interrupt__" in estado:
            pausa = estado["__interrupt__"][0].value
            if args.no_interactivo:
                borrador = salida / f"{args.id}_borrador.yaml"
                datos = {"id": args.id, "nombre": args.nombre or args.id, "descripcion": descripcion, "origen": "sintetico",
                         **pausa["valores"], **{c: None for c in pausa["faltantes"]}}
                borrador.write_text(yaml.safe_dump(datos, allow_unicode=True, sort_keys=False), encoding="utf-8")
                print(f"La descripción no permite determinar: {', '.join(pausa['faltantes'])}.\n"
                      f"Complete el borrador {borrador} y ejecute: recomendar --ficha {borrador}")
                return 2
            estado = app.invoke(Command(resume=_pedir_datos(pausa)), hilo)

    informe = estado["informe"]
    ficha = estado["ficha"]
    markdown = generar_markdown(informe, config)
    print(markdown)
    (salida / f"{ficha.id}_recomendacion.md").write_text(markdown, encoding="utf-8")
    registro = {"marca_tiempo": datetime.now(timezone.utc).isoformat(), "version_motor": __version__,
                "id_sesion": hilo["configurable"]["thread_id"], **informe.a_dict()}
    (salida / f"{ficha.id}_recomendacion.json").write_text(json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(salida / "bitacora.jsonl", "a", encoding="utf-8") as b:
        b.write(json.dumps({"tipo": "recomendacion", **registro}, ensure_ascii=False) + "\n")
    return 0


def _comando_grafo(args: argparse.Namespace) -> int:
    from .agente.grafo import construir_grafo

    destino = Path(args.salida)
    destino.mkdir(parents=True, exist_ok=True)
    grafo = construir_grafo(cargar_configuracion(args.config)).get_graph()
    mermaid = grafo.draw_mermaid()
    (destino / "grafo_recomendacion.mmd").write_text(mermaid, encoding="utf-8")
    print(f"Diagrama Mermaid: {destino / 'grafo_recomendacion.mmd'} (puede verse en https://mermaid.live)")
    if args.png:
        try:
            # Usa el servicio público mermaid.ink: solo se envía la estructura del grafo, no datos del caso.
            (destino / "grafo_recomendacion.png").write_bytes(grafo.draw_mermaid_png())
            print(f"Imagen PNG: {destino / 'grafo_recomendacion.png'}")
        except Exception as e:
            print(f"No se pudo generar el PNG ({e}); use el archivo .mmd.")
    return 0


def _imprimir_respuesta(r, verbose: bool) -> None:
    print(r.respuesta)
    if r.fuentes:
        print("\nFuentes: " + "; ".join(f"{f['cita']}, {f['paginas']}" for f in r.fuentes))
    if verbose:
        for h in r.herramientas:
            args = json.dumps(h["argumentos"], ensure_ascii=False)
            print(f"  [herramienta] {h['herramienta']}({args}) -> {str(h['resultado'])[:160]}...")
    v = r.verificacion
    if v.get("limite_alcanzado"):
        return
    alertas = []
    if v["fuentes_no_recuperadas"]:
        alertas.append("fuentes no recuperadas por la búsqueda: " + "; ".join(v["fuentes_no_recuperadas"]))
    if v["numeros_no_verificados"]:
        alertas.append("cifras no verificables: " + ", ".join(v["numeros_no_verificados"]))
    fid = v.get("fidelidad")
    if fid and fid["juicios"]:
        alertas += [f"cita {j['veredicto'].replace('_', ' ')} ({j['fuente']}): {j['motivo']}"
                    for j in fid["juicios"] if j["veredicto"] != "respaldada"]
    print(f"\n[verificación] herramientas usadas: {v['llamadas_herramientas']}; tiempo: {r.tiempo_s:.1f} s"
          + (f"; citas respaldadas: {fid['respaldada']}/{len(fid['juicios'])}" if fid and fid["juicios"] else "")
          + ("; ALERTAS:\n  - " + "\n  - ".join(alertas) if alertas else "; sin alertas"))


def _comando_conversar(args: argparse.Namespace) -> int:
    from .agente.conversacional import SesionAgente
    from .agente.llm import crear_llm, nombre_modelo

    config_rag, directorio, proveedor = _rag(args)
    llm = crear_llm()
    ficha = cargar_ficha(args.ficha)
    sesion = SesionAgente(ficha, cargar_configuracion(directorio),
                          _cargar_indice_opcional(config_rag, directorio, proveedor), llm, args.limite,
                          verificar_fidelidad=not args.sin_fidelidad, id_sesion=args.sesion)
    print(f"{os.getenv('AGENT_NAME', 'ArquiDatos')} | Sesión {sesion.id_sesion} | memoria: {sesion.tipo_memoria}"
          + (f" ({sesion.turnos_memoria} turnos)" if sesion.tipo_memoria == "window" else ""))
    bitacora = None
    if args.salida:
        Path(args.salida).mkdir(parents=True, exist_ok=True)
        bitacora = Path(args.salida) / "bitacora.jsonl"

    def atender(pregunta: str) -> None:
        r = sesion.preguntar(pregunta)
        _imprimir_respuesta(r, args.verbose)
        if bitacora:
            registro = {"tipo": "conversacion", "marca_tiempo": datetime.now(timezone.utc).isoformat(),
                        "version_motor": __version__, "caso": ficha.id, "modelo": nombre_modelo(llm), **r.a_dict()}
            with open(bitacora, "a", encoding="utf-8") as b:
                b.write(json.dumps(registro, ensure_ascii=False) + "\n")

    if args.pregunta:
        for p in args.pregunta:
            print(f"\n> {p}")
            atender(p)
        return 0
    print("Escriba su pregunta. Comandos: /memoria, /historial, /limpiar; vacío para salir.")
    while (p := input("\n> ").strip()):
        if p == "/limpiar":
            sesion.reiniciar()
            print("Historial borrado.")
        elif p == "/historial":
            for m in sesion.historial[::2]:
                print(f"  - {m.content[:80]}")
        elif p == "/memoria":
            from .agente.conversacional import ventana_de_memoria

            enviados = ventana_de_memoria(sesion.historial, sesion.tipo_memoria, sesion.turnos_memoria)
            print(f"  Memoria {sesion.tipo_memoria}: se envían {len(enviados)} de {len(sesion.historial)} mensajes al LLM.")
        else:
            atender(p)
    return 0


def _escribir_csv(ruta: Path, filas: list[dict]) -> None:
    import csv

    ruta.parent.mkdir(parents=True, exist_ok=True)
    columnas = list(dict.fromkeys(k for f in filas for k in f))
    with open(ruta, "w", encoding="utf-8-sig", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def _comando_verificar_catalogo(args: argparse.Namespace) -> int:
    from .bibliografia import verificar_catalogo
    from .rag.indice import cargar_config_rag
    from .rag.ingesta import cargar_catalogo

    _, directorio = cargar_config_rag(args.config)
    filas = verificar_catalogo(cargar_catalogo(directorio / "corpus.csv"))
    _escribir_csv(Path(args.salida), filas)
    conteo = {r: sum(f["resultado"] == r for f in filas) for r in {f["resultado"] for f in filas}}
    con_discrepancias = [f for f in filas if f.get("discrepancias")]
    print(f"\nResultado: {conteo}. Con discrepancias: {len(con_discrepancias)}. Detalle en {args.salida}")
    for f in con_discrepancias:
        print(f"  - {f['cita_actual']}: {f['discrepancias']} (propuesta: {f['cita_propuesta']}; DOI {f['doi']})")
    print("El catálogo no se modifica automáticamente: revise el CSV y actualice config/corpus.csv.")
    return 0


def _comando_buscar_literatura(args: argparse.Namespace) -> int:
    from .bibliografia import buscar_literatura
    from .rag.indice import cargar_config_rag
    from .rag.ingesta import cargar_catalogo

    _, directorio = cargar_config_rag(args.config)
    resultados = buscar_literatura(args.consulta, cargar_catalogo(directorio / "corpus.csv"), args.n, args.desde, args.por_citas)
    for n, r in enumerate(resultados, 1):
        marca = " [YA EN EL CORPUS]" if r["en_corpus"] else ""
        print(f"[{n}] {r['cita_propuesta']} {r['titulo']}{marca}\n    {r['revista'] or r['tipo']}; citas: {r['citas']}; "
              f"DOI: {r['doi'] or '—'}; acceso abierto: {r['acceso_abierto'] or 'no'} ({r['fuente_api']})")
    if args.salida:
        _escribir_csv(Path(args.salida), [{**r, "apellidos": "; ".join(r["apellidos"])} for r in resultados])
        print(f"\nGuardado en {args.salida}")
    return 0


def main(argv: list[str] | None = None) -> int:
    # En consolas de Windows (cp1252) las respuestas con citas "【...】" no se imprimen sin esto.
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(errors="replace", encoding="utf-8")
    parser = argparse.ArgumentParser(prog="agente_arquitecturas", description="Motor AHP-TOPSIS y RAG para recomendar arquitecturas de datos.")
    sub = parser.add_subparsers(dest="comando", required=True)
    p = sub.add_parser("evaluar", help="Evalúa una ficha YAML o todas las fichas de un directorio.")
    p.add_argument("ficha", help="Ruta a una ficha .yaml o a un directorio de fichas.")
    p.add_argument("--config", help="Directorio de configuración (por defecto ./config).")
    p.add_argument("--alfa", type=float, help="Peso del perfil del caso frente a los expertos (0-1).")
    p.add_argument("--salida", help="Directorio donde guardar los JSON y la bitácora JSONL.")
    p.set_defaults(func=_comando_evaluar)

    p = sub.add_parser("indexar", help="Construye o actualiza el índice RAG del corpus de artículos.")
    p.add_argument("--config", help="Directorio de configuración (por defecto ./config).")
    p.set_defaults(func=_comando_indexar)

    p = sub.add_parser("buscar", help="Busca evidencia en el corpus (recuperación híbrida).")
    p.add_argument("consulta")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--arquitectura", nargs="*", help="Filtrar por etiqueta: DW LH DM DF DL")
    p.add_argument("--criterio", nargs="*", help="Filtrar por etiqueta de criterio: C1 ... C10")
    p.add_argument("--desde", type=int, help="Año mínimo de publicación")
    p.add_argument("--solo-citadas", action="store_true", help="Solo fuentes ya citadas en el documento")
    p.add_argument("--largo", type=int, default=400, help="Caracteres a mostrar por fragmento")
    p.add_argument("--config", help="Directorio de configuración (por defecto ./config).")
    p.set_defaults(func=_comando_buscar)

    p = sub.add_parser("evidencia-matriz", help="Busca fragmentos candidatos para cada celda de la matriz de capacidades.")
    p.add_argument("--salida", default="evaluacion/evidencia_matriz.csv")
    p.add_argument("--por-celda", type=int, default=3)
    p.add_argument("--config", help="Directorio de configuración (por defecto ./config).")
    p.set_defaults(func=_comando_evidencia_matriz)

    p = sub.add_parser("recomendar", help="Recomendación explicada con LLM, evidencia RAG y verificación.")
    origen = p.add_mutually_exclusive_group(required=True)
    origen.add_argument("--ficha", help="Ficha YAML completa.")
    origen.add_argument("--texto", help="Descripción libre del caso (o @archivo.txt); el LLM extrae la ficha.")
    p.add_argument("--id", default="caso_texto", help="Identificador del caso cuando se usa --texto.")
    p.add_argument("--nombre", help="Nombre del caso cuando se usa --texto.")
    p.add_argument("--salida", default="evaluacion/resultados")
    p.add_argument("--sin-fidelidad", action="store_true", help="Omite la verificación de fidelidad de las citas (LLM evaluador).")
    p.add_argument("--reintentos", type=int, default=1, help="Reescrituras máximas si el verificador encuentra problemas.")
    p.add_argument("--no-interactivo", action="store_true", help="Si faltan datos, genera un borrador YAML en vez de preguntar.")
    p.add_argument("--sesion", help="Identificador (thread_id) de la ejecución para la bitácora.")
    p.add_argument("--config", help="Directorio de configuración (por defecto ./config).")
    p.set_defaults(func=_comando_recomendar)

    p = sub.add_parser("grafo", help="Exporta el diagrama del grafo de recomendación (Mermaid y opcionalmente PNG).")
    p.add_argument("--salida", default="docs")
    p.add_argument("--png", action="store_true", help="Genera también PNG mediante el servicio mermaid.ink.")
    p.add_argument("--config", help="Directorio de configuración (por defecto ./config).")
    p.set_defaults(func=_comando_grafo)

    p = sub.add_parser("conversar", help="Preguntas de seguimiento sobre un caso, con herramientas.")
    p.add_argument("ficha", nargs="?", default=FICHA_CONVERSAR_POR_DEFECTO,
                   help=f"Ficha YAML del caso (por defecto {FICHA_CONVERSAR_POR_DEFECTO}).")
    p.add_argument("--pregunta", action="append", help="Pregunta no interactiva (se puede repetir).")
    p.add_argument("--verbose", action="store_true", help="Muestra las herramientas que usó el agente.")
    p.add_argument("--limite", type=int, help="Límite de pasos del agente (por defecto AGENT_RECURSION_LIMIT o 12).")
    p.add_argument("--salida", help="Directorio donde registrar la conversación en bitacora.jsonl.")
    p.add_argument("--sin-fidelidad", action="store_true", help="Omite la verificación de fidelidad de las citas (LLM evaluador).")
    p.add_argument("--sesion", help="Identificador de la conversación para la bitácora (p. ej. experto1-escenarioE).")
    p.add_argument("--config", help="Directorio de configuración (por defecto ./config).")
    p.set_defaults(func=_comando_conversar)

    p = sub.add_parser("verificar-catalogo", help="Contrasta config/corpus.csv con Crossref (DOI, autores, año, revista).")
    p.add_argument("--salida", default="evaluacion/verificacion_catalogo.csv")
    p.add_argument("--config", help="Directorio de configuración (por defecto ./config).")
    p.set_defaults(func=_comando_verificar_catalogo)

    p = sub.add_parser("buscar-literatura", help="Busca literatura candidata en OpenAlex (o Crossref) para ampliar el corpus.")
    p.add_argument("consulta")
    p.add_argument("-n", type=int, default=10)
    p.add_argument("--desde", type=int, default=2019, help="Año mínimo de publicación")
    p.add_argument("--por-citas", action="store_true", help="Reordena por número de citas los resultados relevantes")
    p.add_argument("--salida", help="CSV donde guardar los resultados")
    p.add_argument("--config", help="Directorio de configuración (por defecto ./config).")
    p.set_defaults(func=_comando_buscar_literatura)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
