import base64
import subprocess
import sys
from html import escape
from pathlib import Path

from streamlit.runtime import exists


if __name__ == "__main__" and not exists():
    archivo = Path(__file__).resolve()
    try:
        resultado = subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(archivo)],
            cwd=archivo.parent,
        )
    except KeyboardInterrupt:
        resultado = 130
    raise SystemExit(resultado)

import joblib
import pandas as pd
import sklearn
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


RUTA = Path(__file__).resolve().parent / "Resultados" / "datos_app_telco.joblib"
ETIQUETAS = {
    "Contract": "Tipo de contrato",
    "tenure": "Antigüedad (meses)",
    "MonthlyCharges": "Cargo mensual",
    "TotalCharges": "Cargos acumulados",
    "InternetService": "Tipo de internet",
    "PhoneService": "Telefonía",
    "TechSupport": "Soporte técnico",
    "OnlineSecurity": "Seguridad en línea",
    "gender": "Género",
    "SeniorCitizen": "Persona mayor",
    "Partner": "Pareja",
    "Dependents": "Personas a cargo",
    "MultipleLines": "Líneas múltiples",
    "OnlineBackup": "Respaldo en línea",
    "DeviceProtection": "Protección de dispositivos",
    "StreamingTV": "Streaming de TV",
    "StreamingMovies": "Streaming de películas",
    "PaperlessBilling": "Facturación electrónica",
    "PaymentMethod": "Método de pago",
}
CONTROLES = (
    "Contract", "tenure", "MonthlyCharges", "TotalCharges", "InternetService",
    "PhoneService", "TechSupport", "OnlineSecurity",
)
VARIABLES_COMPARABLES = {
    "Contract": ":material/description: Contrato",
    "tenure": ":material/schedule: Antigüedad",
    "MonthlyCharges": ":material/receipt_long: Cargo mensual",
    "TotalCharges": ":material/payments: Cargos acumulados",
}
OPCIONES = {
    "Month-to-month": "Mensual",
    "One year": "Un año",
    "Two year": "Dos años",
    "Yes": "Sí",
    "No internet service": "Sin servicio de internet",
    "No phone service": "Sin servicio telefónico",
    "Male": "Masculino",
    "Female": "Femenino",
    "Fiber optic": "Fibra óptica",
    "Electronic check": "Cheque electrónico",
    "Mailed check": "Cheque por correo",
    "Bank transfer (automatic)": "Transferencia bancaria automática",
    "Credit card (automatic)": "Tarjeta de crédito automática",
}
RESUMEN_MODELOS = {
    "Regresión logística": "Combina los datos del cliente mediante coeficientes y convierte el resultado en un puntaje de abandono entre 0 y 100 %. Sirve como referencia para comparar los demás modelos.",
    "Random Forest": "Combina varios árboles de decisión. Cada árbol aplica reglas a los datos del cliente y el modelo promedia sus estimaciones. Puede captar interacciones entre variables como el contrato y la antigüedad.",
    "Red neuronal MLP": "Procesa los datos a través de capas de neuronas. Durante el entrenamiento ajusta sus pesos para aprender relaciones no lineales y produce un puntaje de abandono.",
}

ESTILOS = """
<style>
.hero {display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 1.5rem;
  padding: 2rem 2.2rem; border-radius: 22px; color: #fff;
  background: radial-gradient(circle at 88% 15%, rgba(82,224,208,.45), transparent 42%),
              linear-gradient(125deg, #0f172a 0%, #1e1b4b 55%, #134e4a 100%);}
.hero > div {flex: 1 1 320px;}
.hero img {flex: 0 1 300px; width: 100%; max-width: 300px; margin: 0 auto;}
.hero .etiqueta {font-size: .75rem; letter-spacing: .14em; text-transform: uppercase; color: #7ff0e2; font-weight: 700;}
.hero .titulo {font-size: clamp(1.6rem, 3.2vw, 2.4rem); font-weight: 800; line-height: 1.15; margin: .5rem 0 .7rem; max-width: 24ch;}
.hero .texto {color: #cbd5e1; max-width: 62ch; margin: 0;}
.rejilla {display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));}
.tarjeta {border: 1px solid rgba(128,140,160,.28); border-radius: 18px; padding: 1.2rem;
  background: rgba(128,140,160,.07); transition: transform .2s, border-color .2s;}
.tarjeta:hover {transform: translateY(-4px); border-color: #14b8a6;}
.tarjeta .valor {font-size: 2rem; font-weight: 800; line-height: 1.1;}
.tarjeta .nombre {font-weight: 700; margin-bottom: .35rem;}
.tarjeta .detalle {font-size: .9rem; opacity: .75; line-height: 1.5;}
.paso {display: inline-flex; width: 2.2rem; height: 2.2rem; border-radius: 12px; align-items: center;
  justify-content: center; font-weight: 800; color: #062a27; margin-bottom: .8rem;
  background: linear-gradient(135deg, #52e0d0, #a5b4fc);}
.insignia {display: inline-block; font-size: .72rem; font-weight: 700; padding: .15rem .6rem; border-radius: 99px;
  background: #14b8a6; color: #fff; margin-bottom: .6rem;}
.elegida {border: 2px solid #14b8a6;}
.barra {display: flex; height: 18px; border-radius: 99px; overflow: hidden; background: #fb7185;}
.barra span {background: #14b8a6;}
.leyenda {display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-top: .7rem; font-size: .9rem;}
[data-testid="stMetric"] {border-radius: 16px;}
@media (prefers-reduced-motion: reduce) {.tarjeta {transition: none;} .tarjeta:hover {transform: none;}}
</style>
"""
PASOS = (
    ("Preparar", "Se separan entrenamiento y prueba. Cada modelo imputa faltantes, codifica categorías y escala los números."),
    ("Entrenar", "Se comparan los modelos por precisión promedio (AP) en validación cruzada y se selecciona uno."),
    ("Simular", "Ingresas el perfil de un cliente y cada modelo calcula su puntaje de abandono."),
    ("Priorizar", "Eliges un umbral y ves a quién contactar, cuántos abandonos detectas y cuántas falsas alarmas hay."),
)


def _barra(x, alto, color):
    return f'<rect x="{x}" y="{170 - alto}" width="30" height="{alto}" rx="7" fill="{color}"/>'


def _persona(x, y, color):
    return (f'<circle cx="{x}" cy="{y}" r="17" fill="{color}"/>'
            f'<path d="M{x - 28} {y + 58}a28 34 0 0 1 56 0z" fill="{color}"/>')


DIBUJOS = {
    # Resumen: grupo de clientes, uno en riesgo
    "Resumen": _persona(70, 70, "#52e0d0") + _persona(150, 55, "#a5b4fc") + _persona(230, 70, "#fb7185")
    + '<path d="M40 165h220" stroke="#475569" stroke-width="4" stroke-linecap="round"/>'
    + '<circle cx="258" cy="42" r="15" fill="#fbbf24"/><path d="M258 34v10M258 50v1" stroke="#0f172a" stroke-width="4" stroke-linecap="round"/>',
    # Evaluación: barras y lupa
    "Evaluación de modelos": _barra(40, 60, "#a5b4fc") + _barra(85, 100, "#52e0d0") + _barra(130, 80, "#fb7185")
    + '<circle cx="210" cy="80" r="42" fill="none" stroke="#fff" stroke-width="10"/>'
    + '<path d="M240 112l30 34" stroke="#fff" stroke-width="12" stroke-linecap="round"/>'
    + '<path d="M190 82l14 14 26-30" fill="none" stroke="#52e0d0" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>',
    # Simular: ficha de cliente con medidor
    "Simular un cliente": '<rect x="30" y="30" width="130" height="140" rx="16" fill="#1e293b" stroke="#64748b" stroke-width="3"/>'
    + _persona(95, 68, "#52e0d0")
    + '<path d="M52 145h86M52 158h55" stroke="#94a3b8" stroke-width="6" stroke-linecap="round"/>'
    + '<path d="M180 130a50 50 0 0 1 100 0" fill="none" stroke="#475569" stroke-width="14" stroke-linecap="round"/>'
    + '<path d="M180 130a50 50 0 0 1 75-43" fill="none" stroke="#fbbf24" stroke-width="14" stroke-linecap="round"/>'
    + '<path d="M230 130l22-32" stroke="#fff" stroke-width="7" stroke-linecap="round"/><circle cx="230" cy="130" r="9" fill="#fff"/>',
    # Comparar: dos perfiles
    "Comparar escenarios": '<rect x="28" y="35" width="100" height="135" rx="16" fill="#1e293b" stroke="#a5b4fc" stroke-width="4"/>'
    + '<rect x="172" y="35" width="100" height="135" rx="16" fill="#1e293b" stroke="#52e0d0" stroke-width="4"/>'
    + _persona(78, 82, "#a5b4fc") + _persona(222, 82, "#52e0d0")
    + '<path d="M136 90h28l-9-9M164 116h-28l9 9" fill="none" stroke="#fff" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>',
    # Umbral: control deslizante y alerta
    "Ajustar umbral": '<path d="M35 60h230M35 110h230M35 160h230" stroke="#475569" stroke-width="10" stroke-linecap="round"/>'
    + '<path d="M35 60h150" stroke="#52e0d0" stroke-width="10" stroke-linecap="round"/>'
    + '<path d="M35 110h80" stroke="#a5b4fc" stroke-width="10" stroke-linecap="round"/>'
    + '<path d="M35 160h185" stroke="#fb7185" stroke-width="10" stroke-linecap="round"/>'
    + '<g fill="#fff"><circle cx="185" cy="60" r="17"/><circle cx="115" cy="110" r="17"/><circle cx="220" cy="160" r="17"/></g>',
}
ENCABEZADOS = {
    "Resumen": ("Descubre qué clientes podrían irse, antes de que se vayan",
                "Explora cómo tres modelos estiman el abandono y cómo cambia la priorización de clientes para retención."),
    "Evaluación de modelos": ("¿Qué tan bien aciertan los modelos?",
                              "Compara su desempeño en el conjunto de prueba y revisa sus aciertos y errores."),
    "Simular un cliente": ("Simula el riesgo de un cliente",
                           "Completa su perfil y obtén el puntaje de abandono de cada modelo."),
    "Comparar escenarios": ("¿Qué pasa si algo cambia?",
                            "Modifica una variable y observa cómo responde cada modelo."),
    "Ajustar umbral": ("Decide a quién contactar primero",
                       "Mueve el umbral y equilibra abandonos detectados con falsas alarmas."),
}


def html_encabezado(vista):
    titulo, texto = ENCABEZADOS[vista]
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 200">{DIBUJOS[vista]}</svg>'
    imagen = base64.b64encode(svg.encode()).decode()
    return f"""<div class="hero">
<div><div class="etiqueta">Retención de clientes Telco · {vista}</div>
<div class="titulo">{titulo}</div>
<p class="texto">{texto}</p></div>
<img src="data:image/svg+xml;base64,{imagen}" alt="">
</div>"""


def explicar_metricas(modelo, ap, auc, precision, recall, f1, tasa, umbral):
    return f"""
Ejemplo con **{modelo}** y un umbral de {umbral} %:

- **AP ({ap:.3f}):** resume qué tan buena es la precisión a medida que se detectan más abandonos. Va de 0 a 1. Ordenar clientes al azar daría cerca de {tasa:.3f}.
- **ROC AUC ({auc:.3f}):** si tomas al azar un cliente que se fue y uno que se quedó, el modelo da mayor puntaje al que se fue en cerca del {auc:.0%} de los casos. 0.5 equivale a adivinar.
- **Precisión ({precision:.3f}):** de cada 100 clientes marcados en alerta, cerca de {100 * precision:.0f} sí abandonaron.
- **Recall ({recall:.3f}):** de cada 100 clientes que abandonaron, el modelo detecta cerca de {100 * recall:.0f}.
- **F1 ({f1:.3f}):** un solo número que equilibra precisión y recall. Cuanto más cerca de 1, mejor.

**Curva:** cada punto corresponde a un umbral distinto. Hacia la derecha se detectan más abandonos, pero normalmente baja la precisión. Cuanto más arriba esté la línea, mejor.
"""


def explicar_matriz(detectados, omitidos, falsas, acertadas):
    total = detectados + omitidos + falsas + acertadas
    return f"""
La matriz cruza lo que **pasó** con lo que el modelo **predijo** para {total:,} clientes:

- **Abandonos detectados ({detectados}):** se fueron y el modelo lo advirtió. Es un acierto.
- **Abandonos omitidos ({omitidos}):** se fueron, pero el modelo no los marcó. Es una oportunidad perdida.
- **Falsas alarmas ({falsas}):** se quedaron, pero el modelo los marcó. Es un contacto que quizá no hacía falta.
- **Permanencias acertadas ({acertadas}):** se quedaron y el modelo no los marcó. Es un acierto.
"""


def explicar_umbral(umbral, contactar, detectados, falsas, omitidos):
    return f"""
El **umbral** es el puntaje mínimo para generar una alerta. Con {umbral} %, se marca a todo cliente con un puntaje de {umbral} % o más.

- **Clientes a contactar ({contactar}):** total de alertas. Es la suma de {detectados} abandonos detectados y {falsas} falsas alarmas.
- **Abandonos detectados ({detectados}):** clientes marcados que sí se fueron.
- **Falsas alarmas ({falsas}):** clientes marcados que se quedaron.
- **Abandonos omitidos ({omitidos}):** clientes que se fueron sin ser marcados.

**Gráfica:** el eje horizontal es el umbral y el vertical la cantidad de clientes. Si **bajas** el umbral, detectas más abandonos, pero contactas más gente y aumentan las falsas alarmas. Si lo **subes**, ocurre lo contrario.
"""


def explicar_comparacion(comparacion):
    lineas = []
    for modelo, (a, b, cambio) in comparacion.iterrows():
        if round(cambio, 2) == 0:
            efecto = "no cambia"
        else:
            efecto = f"{'sube' if cambio > 0 else 'baja'} {abs(cambio):.2f} puntos"
        lineas.append(f"- **{modelo}:** el puntaje pasa de {a:.2f} % (A) a {b:.2f} % (B): {efecto}.")
    return """
- **Escenario A:** puntaje de abandono del perfil original.
- **Escenario B:** puntaje del mismo perfil con la variable que cambiaste.
- **Cambio:** B menos A, en puntos porcentuales. Un valor negativo significa que el puntaje baja.

""" + "\n".join(lineas)


def html_resumen(total_modelos, total_variables, total_prueba, tasa_abandono, seleccionado, nombres):
    cifras = "".join(
        f'<div class="tarjeta"><div class="valor">{valor}</div><div class="detalle">{texto}</div></div>'
        for valor, texto in (
            (total_modelos, "Modelos comparados"),
            (total_variables, "Variables de entrada"),
            (f"{total_prueba:,}", "Clientes de prueba"),
            (f"{tasa_abandono:.1%}", "Abandono en prueba"),
        )
    )
    pasos = "".join(
        f'<div class="tarjeta"><div class="paso">{numero}</div><div class="nombre">{titulo}</div>'
        f'<div class="detalle">{texto}</div></div>'
        for numero, (titulo, texto) in enumerate(PASOS, start=1)
    )
    modelos = "".join(
        f'<div class="tarjeta{" elegida" if nombre == seleccionado else ""}">'
        + ('<div class="insignia">Seleccionado</div>' if nombre == seleccionado else "")
        + f'<div class="nombre">{escape(nombre)}</div>'
        f'<div class="detalle">{escape(RESUMEN_MODELOS.get(nombre, ""))}</div></div>'
        for nombre in nombres
    )
    permanece = 100 * (1 - tasa_abandono)
    return f"""{ESTILOS}
{html_encabezado("Resumen")}
<div class="rejilla" style="margin-top:14px">{cifras}</div>
<h3>Cómo funciona</h3>
<div class="rejilla">{pasos}</div>
<h3>Cómo aprende cada modelo</h3>
<div class="rejilla">{modelos}</div>
<h3>Clientes del conjunto de prueba</h3>
<div class="barra" role="img" aria-label="{permanece:.1f} % permanecieron, {100 - permanece:.1f} % abandonaron">
<span style="width:{permanece:.2f}%"></span></div>
<div class="leyenda"><div>🟢 Permanecieron: <b>{permanece:.1f} %</b></div><div>🔴 Abandonaron: <b>{100 - permanece:.1f} %</b></div></div>
"""


@st.cache_resource
def cargar_datos(ruta, fecha_modificacion):
    return joblib.load(ruta)


def editar_variable(campo, valor, categorias, clave):
    etiqueta = ETIQUETAS[campo]
    if campo == "SeniorCitizen":
        return st.selectbox(
            etiqueta, [0, 1], index=int(valor),
            format_func=lambda opcion: "Sí" if opcion else "No", key=clave,
        )
    if campo in categorias:
        opciones = categorias[campo]
        return st.selectbox(
            etiqueta, opciones, index=opciones.index(valor),
            format_func=lambda opcion: OPCIONES.get(opcion, opcion), key=clave,
        )
    if campo == "tenure":
        return st.number_input(etiqueta, min_value=0, value=int(valor), step=1, key=clave)
    return st.number_input(
        etiqueta, min_value=0.0, value=float(valor), step=1.0, format="%.2f", key=clave,
    )


def ajustar_servicios(perfil):
    perfil = perfil.copy()
    adicionales = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies",
    ]
    for servicio in adicionales:
        if perfil["InternetService"] == "No":
            perfil[servicio] = "No internet service"
        elif perfil[servicio] == "No internet service":
            perfil[servicio] = "No"
    if perfil["PhoneService"] == "No":
        perfil["MultipleLines"] = "No phone service"
    elif perfil["MultipleLines"] == "No phone service":
        perfil["MultipleLines"] = "No"
    return perfil


def estimar(perfil, datos):
    fila = pd.DataFrame([perfil], columns=datos["columnas"])
    return pd.Series({
        nombre: 100 * modelo.predict_proba(fila)[0, 1]
        for nombre, modelo in datos["modelos"].items()
    })


def valor_visible(campo, valor):
    if campo == "SeniorCitizen":
        return "Sí" if valor else "No"
    if campo in ("MonthlyCharges", "TotalCharges"):
        return f"{valor:,.2f}"
    if campo == "tenure":
        return f"{valor} meses"
    return str(OPCIONES.get(valor, valor))


def detalle_perfil(perfil):
    return pd.DataFrame([
        {"Campo": ETIQUETAS[campo], "Valor": valor_visible(campo, valor)}
        for campo, valor in perfil.items()
    ])


st.set_page_config(page_title="Retención de clientes · Telco", layout="wide")

if not RUTA.is_file():
    st.error("Falta resultados/datos_app_telco.joblib. Genera el archivo en Colab con la celda del README.")
    st.stop()

try:
    datos = cargar_datos(RUTA, RUTA.stat().st_mtime_ns)
except Exception as error:
    st.error(f"No se pudieron cargar los modelos. Revisa las versiones indicadas en requirements.txt. {error}")
    st.stop()

if datos["version_sklearn"] != sklearn.__version__:
    st.error(f"Instala scikit-learn=={datos['version_sklearn']}, la versión que entrenó los modelos.")
    st.stop()

with st.sidebar:
    st.header("Telco · ACA 1 - Retención de clientes-Grupo-6")
    vista = st.radio(
        "Explorar",
        ["Resumen", "Evaluación de modelos", "Simular un cliente",
         "Comparar escenarios", "Ajustar umbral"],
    )
    st.caption("IBM Telco Customer Churn")

st.html(ESTILOS)
if vista != "Resumen":
    st.html(html_encabezado(vista))

categorias = datos["categorias"]
prueba = datos["prueba"]

if vista == "Resumen":
    st.html(html_resumen(
        len(datos["modelos"]), len(datos["columnas"]), len(prueba),
        prueba["abandono"].mean(), datos["modelo_seleccionado"], list(datos["modelos"]),
    ))
    with st.expander("¿Qué significa cada dato?"):
        st.markdown(
            "- **Modelos comparados:** métodos distintos que estiman el abandono.\n"
            "- **Variables de entrada:** datos de cada cliente que usan los modelos, como contrato o antigüedad.\n"
            "- **Clientes de prueba:** clientes apartados del entrenamiento para evaluar los modelos.\n"
            "- **Abandono en prueba:** porcentaje de esos clientes que dejó el servicio."
        )

elif vista == "Evaluación de modelos":
    etiquetas_reales = prueba["abandono"]
    umbral_evaluacion = st.slider("Umbral para las métricas de clasificación (%)", 0, 100, 50)
    resultados = []
    curvas = {}
    matrices = {}
    for nombre in datos["modelos"]:
        puntajes = prueba[nombre]
        predicciones = puntajes.ge(umbral_evaluacion / 100)
        matrices[nombre] = confusion_matrix(etiquetas_reales, predicciones, labels=[0, 1])
        resultados.append({
            "Modelo": nombre,
            "AP": average_precision_score(etiquetas_reales, puntajes),
            "ROC AUC": roc_auc_score(etiquetas_reales, puntajes),
            "Precisión": precision_score(etiquetas_reales, predicciones, zero_division=0),
            "Recall": recall_score(etiquetas_reales, predicciones, zero_division=0),
            "F1": f1_score(etiquetas_reales, predicciones, zero_division=0),
        })
        precision, recall, _ = precision_recall_curve(etiquetas_reales, puntajes)
        curvas[nombre] = pd.DataFrame({"Recall": recall, "Precisión": precision, "Modelo": nombre})
    tabla = pd.DataFrame(resultados).set_index("Modelo")
    valores, grafico = st.columns([2, 3])
    with valores, st.container(border=True):
        st.markdown("**Métricas por modelo**")
        st.dataframe(tabla.round(3))
        st.caption("Precisión, recall y F1 usan el umbral seleccionado. F1 combina precisión y recall. AP y ROC AUC resumen el desempeño a través de distintos umbrales.")
    with grafico, st.container(border=True):
        st.markdown("**Curva de precisión y recall**")
        st.line_chart(pd.concat(curvas.values(), ignore_index=True), x="Recall", y="Precisión", color="Modelo", height=300)
        st.caption("Recall indica qué proporción de abandonos se detecta. Precisión indica qué proporción de las alertas corresponde a abandonos reales.")
    with st.expander("¿Qué significa cada métrica?", expanded=True):
        modelo_explicado = st.selectbox(
            "Modelo a explicar", list(tabla.index),
            index=list(tabla.index).index(datos["modelo_seleccionado"]),
        )
        fila = tabla.loc[modelo_explicado]
        st.markdown(explicar_metricas(
            modelo_explicado, fila["AP"], fila["ROC AUC"], fila["Precisión"], fila["Recall"],
            fila["F1"], etiquetas_reales.mean(), umbral_evaluacion,
        ))
    with st.container(border=True):
        st.subheader("Matriz de confusión")
        modelo_matriz = st.selectbox("Modelo para la matriz", list(matrices))
        verdaderos_negativos, falsas_alarmas, omitidos, detectados = matrices[modelo_matriz].ravel()
        for columna, (etiqueta, cantidad) in zip(st.columns(4), [
            ("Abandonos detectados", detectados),
            ("Abandonos omitidos", omitidos),
            ("Falsas alarmas", falsas_alarmas),
            ("Permanencias acertadas", verdaderos_negativos),
        ]):
            columna.metric(etiqueta, int(cantidad), border=True)
        matriz = pd.DataFrame(
            matrices[modelo_matriz],
            index=["Permaneció", "Abandonó"],
            columns=["Predice permanencia", "Predice abandono"],
        ).rename_axis("Resultado real")
        st.dataframe(matriz)
        st.markdown(explicar_matriz(int(detectados), int(omitidos), int(falsas_alarmas), int(verdaderos_negativos)))

elif vista == "Simular un cliente":
    with st.form("simular"):
        perfil = st.session_state.get("perfil_simulado", datos["perfil_base"]).copy()
        izquierda, derecha = st.columns(2)
        for indice, campo in enumerate(CONTROLES):
            with (izquierda if indice % 2 == 0 else derecha):
                perfil[campo] = editar_variable(campo, perfil[campo], categorias, f"sim_{campo}")
        with st.expander("Editar el resto del perfil"):
            columnas_extra = st.columns(2)
            campos_extra = [campo for campo in datos["columnas"] if campo not in CONTROLES]
            for indice, campo in enumerate(campos_extra):
                with columnas_extra[indice % 2]:
                    perfil[campo] = editar_variable(campo, perfil[campo], categorias, f"sim_{campo}")
        calcular = st.form_submit_button("Estimar riesgo", type="primary")
    st.caption("La app ajusta los servicios adicionales según la disponibilidad de internet y telefonía.")
    if calcular:
        st.session_state["perfil_simulado"] = ajustar_servicios(perfil)
    if "perfil_simulado" in st.session_state:
        perfil_simulado = st.session_state["perfil_simulado"]
        puntajes = estimar(perfil_simulado, datos)
        st.subheader("Puntaje estimado de abandono")
        for columna, (nombre, puntaje) in zip(st.columns(len(puntajes)), puntajes.items()):
            with columna, st.container(border=True):
                st.metric(nombre, f"{puntaje:.1f} %")
                st.progress(float(puntaje) / 100)
        st.info(
            "Cada **puntaje** va de 0 a 100 %: cuanto más alto, más se parece el perfil a los clientes "
            "que abandonaron, según ese modelo. No es una certeza de que el cliente se irá, y los "
            "modelos pueden dar valores distintos porque aprenden de formas diferentes."
        )
        with st.expander("Perfil utilizado por los modelos"):
            st.dataframe(detalle_perfil(perfil_simulado), hide_index=True)

elif vista == "Comparar escenarios":
    original = st.session_state.get("perfil_simulado", datos["perfil_base"])
    panel_a, panel_b = st.columns(2)
    with panel_a, st.container(border=True):
        st.markdown("### :material/person: Perfil A")
        origen = "Último perfil simulado" if "perfil_simulado" in st.session_state else "Perfil de ejemplo"
        st.caption(origen)
        principales = ("Contract", "tenure", "MonthlyCharges", "TotalCharges", "InternetService", "PhoneService")
        st.dataframe(detalle_perfil({campo: original[campo] for campo in principales}), hide_index=True)
        with st.expander("Ver el perfil A completo"):
            st.dataframe(detalle_perfil(original), hide_index=True)
    with panel_b, st.container(border=True):
        st.markdown("### :material/tune: Escenario B")
        campo = st.segmented_control(
            "Variable que quieres cambiar",
            list(VARIABLES_COMPARABLES),
            default="Contract",
            selection_mode="single",
            format_func=VARIABLES_COMPARABLES.__getitem__,
        ) or "Contract"
        st.caption(f"Valor en A · {valor_visible(campo, original[campo])}")
        nuevo_valor = editar_variable(campo, original[campo], categorias, f"comparar_{campo}")
        if nuevo_valor == original[campo]:
            st.info("Cambia el valor en B para ver la diferencia entre ambos perfiles.")
    alternativo = {**original, campo: nuevo_valor}
    comparacion = pd.DataFrame({
        "Escenario A (%)": estimar(original, datos),
        "Escenario B (%)": estimar(alternativo, datos),
    })
    comparacion["Cambio (puntos porcentuales)"] = (
        comparacion["Escenario B (%)"] - comparacion["Escenario A (%)"]
    )
    st.subheader("Puntajes de abandono por escenario")
    st.bar_chart(
        comparacion[["Escenario A (%)", "Escenario B (%)"]],
        horizontal=True, stack=False, x_label="Puntaje de abandono (%)", height=235,
    )
    st.dataframe(comparacion.round(2))
    with st.expander("¿Qué significa cada dato?", expanded=True):
        st.markdown(explicar_comparacion(comparacion))
    st.caption("La diferencia muestra cómo responde el modelo al cambio ingresado. Medir el efecto real sobre la retención requiere evaluar la intervención.")

else:
    opciones_modelo = list(datos["modelos"])
    modelo = st.selectbox(
        "Modelo", opciones_modelo, index=opciones_modelo.index(datos["modelo_seleccionado"]),
    )
    umbral = st.slider("Umbral de alerta (%)", 0, 100, 50)
    abandono = prueba["abandono"].eq(1)
    alerta = prueba[modelo].ge(umbral / 100)
    detectados = int((alerta & abandono).sum())
    falsas_alarmas = int((alerta & ~abandono).sum())
    omitidos = int((~alerta & abandono).sum())

    columnas = st.columns(4)
    columnas[0].metric("Clientes a contactar", int(alerta.sum()), border=True)
    columnas[1].metric("Abandonos detectados", detectados, border=True)
    columnas[2].metric("Falsas alarmas", falsas_alarmas, border=True)
    columnas[3].metric("Abandonos omitidos", omitidos, border=True)
    with st.expander("¿Qué significa cada dato?", expanded=True):
        st.markdown(explicar_umbral(umbral, int(alerta.sum()), detectados, falsas_alarmas, omitidos))
    st.markdown("**Resultados según el umbral**")
    historial = []
    for nivel in range(101):
        marcados = prueba[modelo].ge(nivel / 100)
        historial.append({
            "Umbral (%)": nivel,
            "Clientes a contactar": int(marcados.sum()),
            "Abandonos detectados": int((marcados & abandono).sum()),
            "Falsas alarmas": int((marcados & ~abandono).sum()),
        })
    st.line_chart(pd.DataFrame(historial), x="Umbral (%)", y_label="Clientes", height=270)
    st.caption(f"Resultados sobre {len(prueba):,} clientes del conjunto de prueba. El umbral de esta vista sirve para explorar el intercambio entre cobertura y volumen de contactos.")
