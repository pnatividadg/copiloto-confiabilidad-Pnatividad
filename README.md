# Copiloto de Confiabilidad y Abastecimiento: prototipo (TAF DTEI · Grupo 3)

Patrón del curso: **Modelo → API → Agente**.

```
Usuario (Teams) → Agente Copilot Studio (ORQUESTADOR)
                    ├─ 1. /predecir_falla      → Modelo ML (Random Forest): riesgo y vida remanente
                    ├─ 2. /buscar_reparacion   → Manual OEM + catálogo SAP MM (simula el RAG)
                    └─ 3. /generar_solped      → Borrador SOLPED/OT con firma humana (HITL)
                  (plan B: /diagnostico_completo hace los 3 pasos en una sola llamada)
```

**Variación del equipo frente a Walker y Wilson:** en lugar de optimizar un portafolio, el
backend entrena un modelo de machine learning de mantenimiento predictivo y expone 3 herramientas
que el agente orquesta (predicción → reparación → orden de compra). Todos los datos son simulados.

---

## 1. Probar en local (opcional)

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```
Abrir http://127.0.0.1:8000/docs

## 2. Subir a GitHub

1. Crear un repositorio nuevo, por ejemplo `copiloto-confiabilidad-APELLIDO`.
2. Subir estos archivos: `main.py`, `requirements.txt`, `Procfile`, `.python-version`, `README.md` y `openapi-copilot.yaml`.

## 3. Desplegar en Railway

1. **New Project → Deploy from GitHub repo** → elegir el repositorio.
2. Nombre del servicio con el apellido (convención del curso), por ejemplo `copiloto-apellido`.
3. Railway detecta Python y usa el `Procfile`. Si pide un comando de inicio:
   `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. **Settings → Networking → Generate Domain**.
5. Probar en el navegador:
   - `https://TU-DOMINIO/equipos`
   - `https://TU-DOMINIO/predecir_falla?equipo_id=MOL-02`
   - `https://TU-DOMINIO/diagnostico_completo?equipo_id=MOL-02`
   - `https://TU-DOMINIO/docs` (documentación automática para la lámina 11)

## 4. Conectar en Copilot Studio

Hacerlo igual que en clase con Walker y Wilson (herramienta REST API o conector personalizado).
Si piden un archivo OpenAPI, usar `openapi-copilot.yaml` después de cambiar la línea `host:` por el dominio de Railway.

**Nombre del agente:** `Copiloto Confiabilidad APELLIDO`

**Instrucciones del agente (pegar en "Instrucciones"):**

> Eres el Copiloto de Confiabilidad y Abastecimiento de la Planta Concentradora de una empresa minera de hierro. Ayudas a ingenieros de confiabilidad, planificadores y compradores técnicos.
> Cuando el usuario pregunte por el estado o el riesgo de un equipo, sigue SIEMPRE este orden:
> 1) Usa PredecirFalla para obtener el riesgo y la vida remanente.
> 2) Si el riesgo es MEDIO o ALTO, usa BuscarReparacion para obtener el modo de falla, el procedimiento, el repuesto y la cita del manual.
> 3) Si el riesgo es ALTO o el usuario lo pide, usa GenerarSolped para crear el borrador.
> Si el usuario no da el código del equipo, usa ListarEquipos.
> Responde en español, de forma breve y ordenada en tres partes: Diagnóstico, Reparación y Borrador de SOLPED. Cita siempre la fuente del manual.
> Aclara siempre que la SOLPED es un BORRADOR que requiere la firma del ingeniero y que no se registró nada en SAP. Nunca digas que una compra fue aprobada.
> Los datos son simulados con fines académicos.

**Herramientas (si se crean por separado, pegar estas descripciones):**

| Herramienta | Endpoint | Descripción para el agente |
|---|---|---|
| ListarEquipos | GET /equipos | Lista los equipos críticos y sus códigos. Úsala si el usuario no sabe el código. |
| PredecirFalla | GET /predecir_falla?equipo_id= | Paso 1. Modelo ML: probabilidad de falla a 30 días, nivel de riesgo y días de vida remanente de un equipo. |
| BuscarReparacion | GET /buscar_reparacion?equipo_id= | Paso 2. Modo de falla probable, procedimiento, repuesto (código SAP, stock, lead time) y cita del manual OEM. |
| GenerarSolped | GET /generar_solped?equipo_id=&cantidad= | Paso 3. Borrador de SOLPED/OT pendiente de firma humana. No escribe en SAP. |
| DiagnosticoCompleto | GET /diagnostico_completo?equipo_id= | Plan B: hace los pasos 1, 2 y 3 en una sola llamada. |

## 5. Guion de la demo (2 minutos)

1. *"¿Qué equipos monitoreas?"* → lista de 8 equipos.
2. *"¿Cómo está el molino de bolas 2?"* → **ALTO**, 97% de probabilidad de falla, unos 25 días de vida remanente; rodamiento del piñón **sin stock**; borrador de SOLPED por US$ 6,800 que llega en 14 días, antes de la falla.
3. *"¿Y el hidrociclón HID-01?"* → riesgo **BAJO**: no genera SOLPED, se mantiene el plan preventivo.
4. Cerrar con: *"El agente propone, el ingeniero firma"* (HITL).

Otros casos útiles: `BOM-01` (riesgo alto, con stock → OT sin compra), `SEP-02` y `FAJ-01` (riesgo medio).

## 6. Métricas del modelo (para la Fase V y la lámina 9)

`GET /modelo` → Random Forest entrenado con 4,500 registros simulados y probado con 1,500:
AUC-ROC ≈ 0.90 · recall de fallas ≈ 0.74 · MAE de la vida remanente ≈ 6 días.
