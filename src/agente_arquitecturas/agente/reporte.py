"""Reporte descargable en Markdown con la recomendación, el cálculo y las fuentes."""

from __future__ import annotations

import re

from ..config import Configuracion
from .flujo import Informe


def _resolver_citas(texto: str, referencias: dict[str, str]) -> str:
    return re.sub(r"\[?\b(E\d+)\b\]?", lambda m: f"({referencias[m.group(1)]})" if m.group(1) in referencias else m.group(0), texto)


def generar_markdown(informe: Informe, config: Configuracion) -> str:
    r, ex, v = informe.resultado, informe.explicacion, informe.verificacion
    nombre = config.nombres_alternativas
    criterio = {c: config.info_criterios[c]["nombre"] for c in config.criterios}
    referencias = {e.id: e.referencia for e in informe.evidencias}
    l: list[str] = [f"# Recomendación de arquitectura de datos: {r.ficha.nombre}", ""]
    if r.ficha.descripcion:
        l += [f"> {r.ficha.descripcion}", ""]

    if ex:
        l += ["## Resumen ejecutivo", "", _resolver_citas(ex.resumen_ejecutivo, referencias), ""]
    l += [f"**Recomendación principal:** {nombre.get(r.recomendacion, '—')}  ",
          f"**Alternativa secundaria:** {nombre.get(r.alternativa_secundaria, '—') if r.alternativa_secundaria else '—'}", ""]

    l += ["## Ranking AHP-TOPSIS", "", "| # | Alternativa | Cercanía (vector) | Cercanía (min-max) |", "|---|---|---|---|"]
    l += [f"| {i} | {nombre[a]} | {r.cercania_vector[a]:.3f} | {r.cercania_minmax[a]:.3f} |" for i, a in enumerate(r.ranking, 1)]
    l.append("")
    if r.excluidas:
        l += ["**Alternativas excluidas**", ""] + [f"- {nombre[a]}: {' | '.join(m)}" for a, m in r.excluidas.items()] + [""]
    if r.sensibilidad:
        l += [f"Estabilidad del primer lugar (Monte Carlo): {r.sensibilidad['estabilidad_montecarlo']:.1%}. "
              f"Cambios del primer lugar en análisis uno a la vez: {len(r.sensibilidad['cambios_top1_oat'])} de {r.sensibilidad['escenarios_oat']}.", ""]

    l += ["## Perfil de requerimientos y pesos", "", "| Criterio | Nivel requerido (1-5) | Peso |", "|---|---|---|"]
    l += [f"| {c} {criterio[c]} | {r.perfil.niveles[c]:g} | {r.pesos_globales[c]:.3f} |" for c in config.criterios]
    l.append("")

    if ex:
        etiquetas = {"hecho_calculado": "Cálculo", "evidencia_documental": "Literatura", "inferencia": "Inferencia"}
        l += ["## Justificación", ""]
        for a in ex.justificacion:
            fuentes = "; ".join(referencias.get(f, f"{f} (no válida)") for f in a.fuentes)
            l.append(f"- **[{etiquetas[a.tipo]}]** {_resolver_citas(a.texto, referencias)}" + (f" _({fuentes})_" if fuentes else ""))
        for titulo, items in (("Condiciones de adopción", ex.condiciones_adopcion), ("Riesgos", ex.riesgos),
                              ("Supuestos y limitaciones", ex.supuestos_y_limitaciones)):
            l += ["", f"## {titulo}", ""] + [f"- {_resolver_citas(x, referencias)}" for x in items]
        l.append("")

    if r.advertencias:
        l += ["## Advertencias del motor", ""] + [f"- {a}" for a in r.advertencias] + [""]
    if v:
        traz = v["trazabilidad_documental"]
        l += ["## Verificación automática", "",
              f"- Recomendación del LLM coincide con el motor: {'sí' if v['recomendacion_coincide'] else 'NO (se restituyó la del motor)'}",
              f"- Citas a evidencia inexistente: {', '.join(v['ids_citados_invalidos']) or 'ninguna'}",
              f"- Afirmaciones documentales con 1 a 3 fuentes válidas: {'n/a' if traz is None else f'{traz:.0%}'}",
              f"- Afirmaciones con más de 3 fuentes: {v['afirmaciones_con_exceso_de_fuentes']}",
              f"- Cifras no verificables contra el cálculo: {', '.join(v['numeros_no_verificados']) or 'ninguna'}",
              f"- Listas vacías, repetidas o con elementos sin contenido: {', '.join(v['listas_deficientes']) or 'ninguna'}", ""]
        fid = v.get("fidelidad")
        if fid and fid["juicios"]:
            l += [f"**Fidelidad de las citas (evaluador LLM, prerrevisión):** {fid['respaldada']} respaldadas, "
                  f"{fid['parcial']} parciales y {fid['no_respaldada']} no respaldadas de {len(fid['juicios'])}.", ""]
            l += [f"- {j['veredicto'].replace('_', ' ').upper()}: \"{j['afirmacion']}\" ({referencias.get(j['fuente'], j['fuente'])}). {j['motivo']}"
                  for j in fid["juicios"] if j["veredicto"] != "respaldada"]
            l.append("")
        historial = informe.metadatos.get("autocorreccion") or []
        if len(historial) > 1:
            l += [f"**Autocorrección:** {len(historial)} redacciones. " + "; ".join(
                f"versión {h['intento']}: {h['no_respaldadas'] or 0} no respaldadas, {h['parciales'] or 0} parciales, "
                f"{len(h['numeros_no_verificados'] or [])} cifras no verificables" for h in historial) + ".", ""]
    if informe.evidencias:
        l += ["## Evidencia recuperada", ""]
        l += [f"- **{e.id}** {e.referencia}: \"{e.evidencia.fragmento.texto[:300]}...\"" for e in informe.evidencias]
        l.append("")
    m = informe.metadatos
    l += ["---", f"_Configuración {r.version_config}; α = {r.alfa}; modelo: {m.get('modelo', 'sin LLM')}. "
          "Sistema de apoyo a la decisión: no sustituye el juicio de especialistas._"]
    return "\n".join(l)
