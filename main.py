"""
Copiloto Agéntico de Confiabilidad y Abastecimiento Crítico — Prototipo TAF DTEI (Grupo 3)

Patrón del curso: Modelo -> API (FastAPI) -> Agente (Copilot Studio en Teams).
El agente de Copilot Studio actúa como ORQUESTADOR y llama a tres herramientas:
  1. /predecir_falla     -> Modelo ML predictivo (probabilidad de falla y vida remanente)
  2. /buscar_reparacion  -> Base de conocimiento de manuales OEM (simula el RAG)
  3. /generar_solped     -> Borrador de OT/SOLPED con firma humana obligatoria (HITL)
Además, /diagnostico_completo ejecuta los tres pasos en una sola llamada (plan B).

Todos los datos son SIMULADOS (caso académico). El servicio NO escribe en SAP:
solo genera borradores que un ingeniero debe revisar y firmar.
"""

from contextlib import asynccontextmanager
from datetime import date, timedelta
import hashlib

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

# ---------------------------------------------------------------------------
# 1. DATOS SIMULADOS: equipos críticos y última lectura de sensores (PI System)
# ---------------------------------------------------------------------------
# vibracion: mm/s RMS (ISO 10816: <2.8 bueno, 2.8-7.1 alerta, >7.1 peligro)
# amperaje: % de la corriente nominal del motor
# temperatura: °C en rodamientos
# horas: horas de operación desde el último mantenimiento mayor
EQUIPOS = {
    "MOL-01": {"nombre": "Molino de bolas N°1", "tipo": "molino", "linea": "Línea 1",
               "lectura": {"vibracion": 3.1, "amperaje": 92, "temperatura": 64, "horas": 2100}},
    "MOL-02": {"nombre": "Molino de bolas N°2", "tipo": "molino", "linea": "Línea 2",
               "lectura": {"vibracion": 5.6, "amperaje": 101, "temperatura": 72, "horas": 4600}},
    "SEP-01": {"nombre": "Separador magnético N°1", "tipo": "separador", "linea": "Línea 1",
               "lectura": {"vibracion": 2.2, "amperaje": 85, "temperatura": 55, "horas": 1500}},
    "SEP-02": {"nombre": "Separador magnético N°2", "tipo": "separador", "linea": "Línea 2",
               "lectura": {"vibracion": 3.3, "amperaje": 94, "temperatura": 75, "horas": 3200}},
    "BOM-01": {"nombre": "Bomba de pulpa N°1", "tipo": "bomba", "linea": "Línea 1",
               "lectura": {"vibracion": 6.6, "amperaje": 99, "temperatura": 70, "horas": 4200}},
    "BOM-02": {"nombre": "Bomba de pulpa N°2", "tipo": "bomba", "linea": "Línea 2",
               "lectura": {"vibracion": 2.6, "amperaje": 88, "temperatura": 58, "horas": 900}},
    "FAJ-01": {"nombre": "Faja transportadora principal", "tipo": "faja", "linea": "Línea 1",
               "lectura": {"vibracion": 2.9, "amperaje": 107, "temperatura": 62, "horas": 3600}},
    "HID-01": {"nombre": "Batería de hidrociclones", "tipo": "hidrociclon", "linea": "Línea 2",
               "lectura": {"vibracion": 1.9, "amperaje": 80, "temperatura": 50, "horas": 1200}},
}

# ---------------------------------------------------------------------------
# 2. BASE DE CONOCIMIENTO (simula el RAG sobre manuales OEM y el catálogo SAP MM)
#    modo de falla según la variable que más se aleja de lo normal
# ---------------------------------------------------------------------------
REPARACIONES = {
    ("molino", "vibracion"): {
        "modo_falla": "Desgaste de rodamiento del piñón",
        "procedimiento": ["Bloqueo y etiquetado (LOTO) del molino",
                          "Inspección de holgura y alineamiento piñón-corona",
                          "Reemplazo del rodamiento del piñón",
                          "Verificación de vibración post-arranque (< 2.8 mm/s)"],
        "material": "MAT-400125", "descripcion": "Rodamiento esférico 23152 CC/W33 (piñón)",
        "precio_usd": 6800, "stock": 0, "lead_time_dias": 14,
        "fuente": "Manual OEM molino de bolas (simulado), Sec. 7.3 Transmisión, pág. 214"},
    ("molino", "amperaje"): {
        "modo_falla": "Desgaste de revestimientos (liners) y sobrecarga",
        "procedimiento": ["Medir espesor de liners con ultrasonido",
                          "Ajustar carga de bolas y % de sólidos",
                          "Programar cambio de liners en la próxima parada"],
        "material": "MAT-400310", "descripcion": "Juego de liners de cilindro (sección 4)",
        "precio_usd": 48000, "stock": 0, "lead_time_dias": 45,
        "fuente": "Manual OEM molino de bolas (simulado), Sec. 5.1 Revestimientos, pág. 133"},
    ("molino", "temperatura"): {
        "modo_falla": "Falla de lubricación en descansos",
        "procedimiento": ["Revisar presión y caudal del sistema de lubricación",
                          "Cambiar filtros y analizar aceite",
                          "Verificar intercambiador de calor"],
        "material": "MAT-400077", "descripcion": "Kit de filtros del sistema de lubricación",
        "precio_usd": 950, "stock": 6, "lead_time_dias": 7,
        "fuente": "Manual OEM molino de bolas (simulado), Sec. 8.2 Lubricación, pág. 251"},
    ("separador", "vibracion"): {
        "modo_falla": "Desbalance del tambor magnético",
        "procedimiento": ["Inspección del tambor y carcasa",
                          "Balanceo dinámico del tambor",
                          "Revisión de rodamientos del eje"],
        "material": "MAT-410044", "descripcion": "Rodamiento de eje de tambor 22228",
        "precio_usd": 2100, "stock": 2, "lead_time_dias": 14,
        "fuente": "Manual OEM separador magnético (simulado), Sec. 4.4, pág. 88"},
    ("separador", "amperaje"): {
        "modo_falla": "Sobrecarga del motorreductor",
        "procedimiento": ["Verificar alimentación de pulpa",
                          "Inspeccionar reductor y acoplamiento"],
        "material": "MAT-410102", "descripcion": "Acoplamiento elástico del motorreductor",
        "precio_usd": 1300, "stock": 3, "lead_time_dias": 10,
        "fuente": "Manual OEM separador magnético (simulado), Sec. 6.1, pág. 121"},
    ("separador", "temperatura"): {
        "modo_falla": "Degradación de rodamientos por temperatura",
        "procedimiento": ["Relubricar rodamientos del tambor",
                          "Revisar sellos y ingreso de pulpa",
                          "Termografía de seguimiento a las 48 h"],
        "material": "MAT-410051", "descripcion": "Juego de sellos laberinto del tambor",
        "precio_usd": 780, "stock": 4, "lead_time_dias": 12,
        "fuente": "Manual OEM separador magnético (simulado), Sec. 4.6, pág. 95"},
    ("bomba", "vibracion"): {
        "modo_falla": "Desgaste del impulsor y cavitación",
        "procedimiento": ["Verificar nivel del cajón y NPSH disponible",
                          "Desmontar e inspeccionar impulsor y revestimientos",
                          "Reemplazar impulsor y ajustar luz frontal"],
        "material": "MAT-420019", "descripcion": "Impulsor de alto cromo para bomba de pulpa 12/10",
        "precio_usd": 9400, "stock": 1, "lead_time_dias": 30,
        "fuente": "Manual OEM bomba de pulpa (simulado), Sec. 9.2 Impulsor, pág. 67"},
    ("bomba", "amperaje"): {
        "modo_falla": "Aumento de densidad de pulpa / obstrucción",
        "procedimiento": ["Revisar densidad y granulometría",
                          "Inspeccionar tubería de descarga"],
        "material": "MAT-420088", "descripcion": "Revestimiento de garganta (throatbush)",
        "precio_usd": 3600, "stock": 2, "lead_time_dias": 20,
        "fuente": "Manual OEM bomba de pulpa (simulado), Sec. 9.4, pág. 73"},
    ("bomba", "temperatura"): {
        "modo_falla": "Falla de sello mecánico / prensaestopas",
        "procedimiento": ["Verificar agua de sello", "Reemplazar empaquetadura"],
        "material": "MAT-420120", "descripcion": "Kit de sello del eje",
        "precio_usd": 1500, "stock": 5, "lead_time_dias": 7,
        "fuente": "Manual OEM bomba de pulpa (simulado), Sec. 10.1, pág. 81"},
    ("faja", "vibracion"): {
        "modo_falla": "Polines dañados / desalineamiento",
        "procedimiento": ["Inspección de polines y alineamiento de faja",
                          "Reemplazo de polines con ruido"],
        "material": "MAT-430015", "descripcion": "Polín de carga 6\" (lote de 10)",
        "precio_usd": 1800, "stock": 8, "lead_time_dias": 10,
        "fuente": "Manual OEM faja transportadora (simulado), Sec. 3.2, pág. 41"},
    ("faja", "amperaje"): {
        "modo_falla": "Sobrecarga del accionamiento / desgaste de la banda",
        "procedimiento": ["Verificar tonelaje y derrames",
                          "Inspeccionar espesor de cubierta de la banda",
                          "Revisar reductor y polea motriz"],
        "material": "MAT-430090", "descripcion": "Revestimiento cerámico de polea motriz",
        "precio_usd": 5200, "stock": 0, "lead_time_dias": 25,
        "fuente": "Manual OEM faja transportadora (simulado), Sec. 5.3, pág. 77"},
    ("faja", "temperatura"): {
        "modo_falla": "Sobrecalentamiento del reductor",
        "procedimiento": ["Análisis de aceite del reductor", "Cambio de aceite y respiradero"],
        "material": "MAT-430033", "descripcion": "Aceite de engranajes ISO VG 320 (tambor 208 L)",
        "precio_usd": 1100, "stock": 3, "lead_time_dias": 5,
        "fuente": "Manual OEM faja transportadora (simulado), Sec. 6.1, pág. 92"},
    ("hidrociclon", "vibracion"): {
        "modo_falla": "Desgaste del apex / vórtice",
        "procedimiento": ["Inspección de apex y vortex finder", "Reemplazo de apex"],
        "material": "MAT-440007", "descripcion": "Apex de poliuretano",
        "precio_usd": 650, "stock": 10, "lead_time_dias": 7,
        "fuente": "Manual OEM hidrociclón (simulado), Sec. 2.4, pág. 19"},
    ("hidrociclon", "amperaje"): {
        "modo_falla": "Variación de presión de alimentación",
        "procedimiento": ["Calibrar transmisor de presión", "Revisar bomba de alimentación"],
        "material": "MAT-440021", "descripcion": "Transmisor de presión de alimentación",
        "precio_usd": 1900, "stock": 1, "lead_time_dias": 15,
        "fuente": "Manual OEM hidrociclón (simulado), Sec. 3.1, pág. 27"},
    ("hidrociclon", "temperatura"): {
        "modo_falla": "Desgaste de revestimientos internos",
        "procedimiento": ["Inspección de revestimientos del cono"],
        "material": "MAT-440030", "descripcion": "Revestimiento de cono inferior",
        "precio_usd": 2400, "stock": 2, "lead_time_dias": 18,
        "fuente": "Manual OEM hidrociclón (simulado), Sec. 2.6, pág. 23"},
}

# ---------------------------------------------------------------------------
# 3. MODELO ML: entrenado al iniciar con historial simulado (SAP PM + PI System)
# ---------------------------------------------------------------------------
FEATURES = ["vibracion", "amperaje", "temperatura", "horas"]
NORMAL = {"vibracion": 2.8, "amperaje": 95, "temperatura": 65, "horas": 3000}
ESCALA = {"vibracion": 4.0, "amperaje": 10, "temperatura": 12, "horas": 2500}


def _historial_simulado(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    vib = rng.gamma(2.2, 1.6, n)
    amp = rng.normal(94, 9, n)
    tem = rng.normal(63, 9, n)
    hrs = rng.uniform(0, 7000, n)
    x = np.column_stack([vib, amp, tem, hrs])
    z = (0.9 * (vib - 2.8) + 0.12 * (amp - 95) + 0.10 * (tem - 65) + 0.0006 * (hrs - 3000) - 1.2)
    p = 1 / (1 + np.exp(-z))
    falla_30d = rng.binomial(1, p)
    rul = np.clip(120 * np.exp(-0.35 * np.maximum(z + 1.2, 0)) + rng.normal(0, 5, n), 2, 180)
    return x, falla_30d, rul


def _entrenar():
    x, y, rul = _historial_simulado()
    x_tr, x_te, y_tr, y_te, r_tr, r_te = train_test_split(x, y, rul, test_size=0.25,
                                                          random_state=7, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=7, n_jobs=-1)
    clf.fit(x_tr, y_tr)
    reg = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=7, n_jobs=-1)
    reg.fit(x_tr, r_tr)
    proba = clf.predict_proba(x_te)[:, 1]
    metricas = {
        "algoritmo": "Random Forest (clasificación de falla a 30 días + regresión de vida remanente)",
        "registros_entrenamiento": int(len(x_tr)),
        "registros_prueba": int(len(x_te)),
        "auc_roc": round(float(roc_auc_score(y_te, proba)), 3),
        "recall_fallas": round(float(recall_score(y_te, (proba >= 0.5).astype(int))), 3),
        "mae_vida_remanente_dias": round(float(mean_absolute_error(r_te, reg.predict(x_te))), 1),
        "variables": FEATURES,
        "importancia_variables": {f: round(float(v), 3) for f, v in zip(FEATURES, clf.feature_importances_)},
        "datos": "Historial simulado de sensores y fallas (caso académico)",
    }
    return clf, reg, metricas


CLF, REG, METRICAS = _entrenar()

# ---------------------------------------------------------------------------
# 4. LÓGICA DE NEGOCIO
# ---------------------------------------------------------------------------

def _equipo(equipo_id: str) -> dict:
    eid = equipo_id.strip().upper()
    if eid not in EQUIPOS:
        raise HTTPException(status_code=404,
                            detail=f"Equipo '{equipo_id}' no existe. Use uno de: {', '.join(EQUIPOS)}")
    return {"id": eid, **EQUIPOS[eid]}


def _prediccion(eq: dict) -> dict:
    lec = eq["lectura"]
    x = np.array([[lec[f] for f in FEATURES]])
    prob = float(CLF.predict_proba(x)[0, 1])
    rul = int(round(float(REG.predict(x)[0])))
    nivel = "ALTO" if prob >= 0.6 else "MEDIO" if prob >= 0.3 else "BAJO"
    # variable que más se aleja de su valor normal -> modo de falla probable
    desvios = {f: (lec[f] - NORMAL[f]) / ESCALA[f] for f in ["vibracion", "amperaje", "temperatura"]}
    variable_critica = max(desvios, key=desvios.get)
    recomendacion = {
        "ALTO": "Programar intervención antes de la fecha estimada y generar la SOLPED del repuesto.",
        "MEDIO": "Aumentar la frecuencia de monitoreo y verificar disponibilidad del repuesto.",
        "BAJO": "Operación normal. Mantener el plan de mantenimiento preventivo.",
    }[nivel]
    return {
        "equipo_id": eq["id"], "equipo": eq["nombre"], "linea": eq["linea"],
        "lectura_actual": {"vibracion_mm_s": lec["vibracion"], "amperaje_pct_nominal": lec["amperaje"],
                           "temperatura_c": lec["temperatura"], "horas_desde_mantenimiento": lec["horas"]},
        "probabilidad_falla_30d": round(prob, 3),
        "nivel_riesgo": nivel,
        "vida_remanente_dias": rul,
        "fecha_falla_estimada": (date.today() + timedelta(days=rul)).isoformat(),
        "variable_critica": variable_critica,
        "recomendacion": recomendacion,
        "mensaje": (f"{eq['nombre']} ({eq['linea']}): riesgo {nivel} de falla en 30 días "
                    f"({prob:.0%}). Vida remanente estimada: {rul} días. "
                    f"Variable crítica: {variable_critica}. {recomendacion}"),
    }


def _reparacion(eq: dict, variable_critica: str) -> dict:
    rep = REPARACIONES[(eq["tipo"], variable_critica)]
    disponible = rep["stock"] > 0
    return {
        "equipo_id": eq["id"], "equipo": eq["nombre"],
        "modo_falla_probable": rep["modo_falla"],
        "procedimiento": rep["procedimiento"],
        "repuesto": {"codigo_material_sap": rep["material"], "descripcion": rep["descripcion"],
                     "precio_referencial_usd": rep["precio_usd"], "stock_almacen": rep["stock"],
                     "lead_time_dias": rep["lead_time_dias"]},
        "fuente_citada": rep["fuente"],
        "mensaje": (f"Modo de falla probable: {rep['modo_falla']}. Repuesto {rep['material']} "
                    f"({rep['descripcion']}): {'hay ' + str(rep['stock']) + ' en stock' if disponible else 'SIN stock'}, "
                    f"lead time {rep['lead_time_dias']} días. Fuente: {rep['fuente']}."),
    }


def _solped(eq: dict, pred: dict, rep: dict, cantidad: int) -> dict:
    r = rep["repuesto"]
    if pred["nivel_riesgo"] == "ALTO":
        prioridad = "1 - Alta (programada antes de la falla)"
    elif pred["nivel_riesgo"] == "MEDIO":
        prioridad = "2 - Media"
    else:
        prioridad = "3 - Normal"
    a_comprar = max(cantidad - r["stock_almacen"], 0) if pred["nivel_riesgo"] != "BAJO" else 0
    margen = max(pred["vida_remanente_dias"] - 5, 1)
    fecha_req = date.today() + timedelta(days=min(margen, max(r["lead_time_dias"], 3)))
    alerta_plazo = r["lead_time_dias"] > pred["vida_remanente_dias"]
    folio = hashlib.md5(f"{eq['id']}{date.today()}".encode()).hexdigest()[:6].upper()
    return {
        "numero_borrador": f"BORR-SOLPED-{date.today():%Y%m%d}-{folio}",
        "estado": "BORRADOR - pendiente de revisión y firma del Ingeniero de Confiabilidad (HITL)",
        "tipo_documento": "Solicitud de pedido (SOLPED) + Orden de trabajo (OT) preventiva",
        "centro": "PLANTA-CONCENTRADORA", "equipo_id": eq["id"], "equipo": eq["nombre"],
        "codigo_material_sap": r["codigo_material_sap"], "descripcion": r["descripcion"],
        "cantidad_requerida": cantidad, "stock_disponible": r["stock_almacen"],
        "cantidad_a_comprar": a_comprar,
        "costo_estimado_usd": a_comprar * r["precio_referencial_usd"],
        "prioridad": prioridad, "fecha_requerida": fecha_req.isoformat(),
        "alerta_plazo": ("El lead time supera la vida remanente: evaluar compra urgente o repuesto alternativo."
                         if alerta_plazo else "El repuesto llega antes de la fecha estimada de falla."),
        "justificacion": f"{pred['mensaje']} Modo de falla: {rep['modo_falla_probable']}. Fuente: {rep['fuente_citada']}.",
        "nota_control": "Este servicio NO registra nada en SAP. El borrador solo se libera con firma humana.",
        "mensaje": _mensaje_solped(eq, pred, r, a_comprar, prioridad, fecha_req),
    }


def _mensaje_solped(eq, pred, r, a_comprar, prioridad, fecha_req):
    if pred["nivel_riesgo"] == "BAJO":
        return (f"{eq['nombre']} tiene riesgo BAJO: no se recomienda generar SOLPED. "
                f"Se mantiene el plan preventivo.")
    if a_comprar:
        accion = (f"Borrador de SOLPED por {a_comprar} unidad(es) de {r['codigo_material_sap']} "
                  f"({r['descripcion']}), costo estimado US$ {a_comprar * r['precio_referencial_usd']:,}")
    else:
        accion = (f"Borrador de OT con reserva de {r['codigo_material_sap']} del almacén "
                  f"(hay stock, no requiere compra)")
    return (f"{accion} para {eq['nombre']}. Prioridad {prioridad}; fecha requerida {fecha_req.isoformat()}. "
            f"Estado: pendiente de revisión y firma del ingeniero (no se registró nada en SAP).")


# ---------------------------------------------------------------------------
# 5. API (FastAPI)
# ---------------------------------------------------------------------------
# ---- Servidor MCP (para conectar el agente de Copilot Studio como herramienta MCP)
mcp = FastMCP(
    "Copiloto Confiabilidad",
    instructions=("Herramientas de mantenimiento predictivo y abastecimiento de la Planta Concentradora. "
                  "Orden recomendado: predecir_falla -> buscar_reparacion -> generar_solped. Datos simulados."),
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


def _seguro(fn, *args):
    try:
        return fn(*args)
    except HTTPException as e:
        return {"error": e.detail}


@mcp.tool()
def listar_equipos() -> dict:
    """Lista los equipos críticos monitoreados de la Planta Concentradora con su código (ej. MOL-02 = Molino de bolas N°2). Úsala si el usuario no da el código del equipo."""
    return listar_equipos_api()


@mcp.tool()
def predecir_falla(equipo_id: str) -> dict:
    """PASO 1. Ejecuta el modelo de machine learning con la última lectura de sensores del equipo (vibración, amperaje, temperatura) y devuelve la probabilidad de falla a 30 días, el nivel de riesgo y los días de vida remanente. equipo_id: código como MOL-02."""
    return _seguro(lambda e: _prediccion(_equipo(e)), equipo_id)


@mcp.tool()
def buscar_reparacion(equipo_id: str) -> dict:
    """PASO 2. Devuelve el modo de falla probable, el procedimiento de reparación, el repuesto (código SAP, stock, lead time) y la cita del manual OEM. Úsala si el riesgo es MEDIO o ALTO."""
    def f(e):
        eq = _equipo(e)
        return _reparacion(eq, _prediccion(eq)["variable_critica"])
    return _seguro(f, equipo_id)


@mcp.tool()
def generar_solped(equipo_id: str, cantidad: int = 1) -> dict:
    """PASO 3. Genera un BORRADOR de SOLPED/OT pendiente de firma del ingeniero. No registra nada en SAP. Úsala si el riesgo es ALTO o el usuario lo pide."""
    def f(e):
        eq = _equipo(e)
        pred = _prediccion(eq)
        return _solped(eq, pred, _reparacion(eq, pred["variable_critica"]), max(1, min(int(cantidad), 20)))
    return _seguro(f, equipo_id)


@mcp.tool()
def diagnostico_completo(equipo_id: str) -> dict:
    """Ejecuta los pasos 1, 2 y 3 en una sola llamada: predicción de falla, reparación y borrador de SOLPED."""
    return _seguro(lambda e: diagnostico_completo_api(e), equipo_id)


mcp_app = mcp.streamable_http_app()


@asynccontextmanager
async def lifespan(_app):
    async with mcp.session_manager.run():
        yield


app = FastAPI(
    title="Copiloto de Confiabilidad y Abastecimiento - API",
    description="Prototipo TAF DTEI Grupo 3: Modelo ML -> API -> Agente (Copilot Studio). Datos simulados. MCP en /mcp",
    version="1.1.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/", summary="Estado del servicio")
def inicio():
    return {"servicio": "Copiloto de Confiabilidad y Abastecimiento", "estado": "activo",
            "mcp": "/mcp", "endpoints": ["/equipos", "/predecir_falla", "/buscar_reparacion", "/generar_solped",
                          "/diagnostico_completo", "/modelo", "/docs"]}


@app.get("/equipos", summary="Lista de equipos críticos monitoreados")
def listar_equipos_api():
    """Devuelve los equipos críticos de la Planta Concentradora con su código."""
    lista = [{"equipo_id": k, "equipo": v["nombre"], "tipo": v["tipo"], "linea": v["linea"]}
             for k, v in EQUIPOS.items()]
    return {"total": len(lista), "equipos": lista,
            "mensaje": "Equipos monitoreados: " + "; ".join(f"{e['equipo_id']} = {e['equipo']} ({e['linea']})" for e in lista)}


@app.get("/predecir_falla", summary="Paso 1: predice la falla de un equipo (modelo ML)")
def predecir_falla(equipo_id: str = Query(..., description="Código del equipo, ej. MOL-02")):
    """Lee la última lectura de sensores del equipo y estima la probabilidad de falla
    en 30 días, el nivel de riesgo y los días de vida remanente."""
    return _prediccion(_equipo(equipo_id))


@app.get("/buscar_reparacion", summary="Paso 2: busca el procedimiento y el repuesto (manual OEM)")
def buscar_reparacion(equipo_id: str = Query(..., description="Código del equipo, ej. MOL-02")):
    """Identifica el modo de falla probable y devuelve el procedimiento de reparación,
    el repuesto (código SAP, stock, lead time) y la cita del manual OEM."""
    eq = _equipo(equipo_id)
    pred = _prediccion(eq)
    return _reparacion(eq, pred["variable_critica"])


@app.get("/generar_solped", summary="Paso 3: genera el borrador de SOLPED/OT (requiere firma humana)")
def generar_solped(equipo_id: str = Query(..., description="Código del equipo, ej. MOL-02"),
                   cantidad: int = Query(1, ge=1, le=20, description="Cantidad de repuestos requerida")):
    """Genera un BORRADOR de solicitud de pedido y orden de trabajo. No escribe en SAP:
    queda pendiente de revisión y firma del ingeniero (humano en el circuito)."""
    eq = _equipo(equipo_id)
    pred = _prediccion(eq)
    rep = _reparacion(eq, pred["variable_critica"])
    return _solped(eq, pred, rep, cantidad)


@app.get("/diagnostico_completo", summary="Pasos 1+2+3 en una sola llamada")
def diagnostico_completo_api(equipo_id: str = Query(..., description="Código del equipo, ej. MOL-02")):
    """Ejecuta el flujo completo: predicción -> reparación -> borrador de SOLPED."""
    eq = _equipo(equipo_id)
    pred = _prediccion(eq)
    rep = _reparacion(eq, pred["variable_critica"])
    sol = _solped(eq, pred, rep, 1)
    return {"paso_1_prediccion": pred, "paso_2_reparacion": rep, "paso_3_solped": sol,
            "mensaje": f"1) {pred['mensaje']}\n2) {rep['mensaje']}\n3) {sol['mensaje']}"}


@app.get("/modelo", summary="Métricas técnicas del modelo")
def info_modelo():
    """Devuelve las métricas del modelo en el conjunto de prueba (para la Fase V del CPMAI)."""
    return METRICAS


# El servidor MCP queda en /mcp (se monta al final para no tapar las rutas REST)
app.mount("/", mcp_app)
