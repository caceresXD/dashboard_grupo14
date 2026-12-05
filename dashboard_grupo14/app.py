"""Dashboard Solemne III, Grupo 14: ¿A quién llamar primero? (Bank Marketing, UCI id 222)."""
import json
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import bank_features  # noqa: F401  (el modelo guardado lo importa por nombre al cargarse)
from utilidades import calcular_metricas, curva_ganancia, validar_registros

BASE = Path(__file__).parent
AZUL, GRIS, ROJO = "#1f5f8b", "#9aa5b1", "#c0392b"
PLOTLY_CONFIG = {"displayModeBar": False, "staticPlot": True, "scrollZoom": False, "doubleClick": False}

st.set_page_config(page_title="¿A quién llamar primero? | Grupo 14", page_icon="📞", layout="wide")
st.markdown("<style>.modebar, [data-testid=\"StyledFullScreenButton\"] {display: none !important;}</style>", unsafe_allow_html=True)

# Etiquetas 100 % en español (los valores internos para el modelo se mantienen intactos)
ETIQUETAS = {
    "job": {
        "admin.": "Administrativo",
        "blue-collar": "Obrero / Operario",
        "entrepreneur": "Emprendedor",
        "housemaid": "Trabajo doméstico",
        "management": "Gerencia / Jefatura",
        "retired": "Jubilado/a",
        "self-employed": "Independiente",
        "services": "Servicios",
        "student": "Estudiante",
        "technician": "Técnico",
        "unemployed": "Desempleado/a",
        "unknown": "No informado",
    },
    "marital": {
        "divorced": "Divorciado/a o viudo/a",
        "married": "Casado/a",
        "single": "Soltero/a",
    },
    "education": {
        "primary": "Básica",
        "secondary": "Media / Secundaria",
        "tertiary": "Superior / Universitaria",
        "unknown": "No informada",
    },
    "default": {"no": "No", "yes": "Sí"},
    "housing": {"no": "No", "yes": "Sí"},
    "loan": {"no": "No", "yes": "Sí"},
    "contact": {
        "cellular": "Teléfono móvil",
        "telephone": "Teléfono fijo",
        "unknown": "No informado",
    },
    "month": {
        "jan": "Enero", "feb": "Febrero", "mar": "Marzo", "apr": "Abril",
        "may": "Mayo", "jun": "Junio", "jul": "Julio", "aug": "Agosto",
        "sep": "Septiembre", "oct": "Octubre", "nov": "Noviembre", "dec": "Diciembre",
    },
    "poutcome": {
        "success": "Exitosa (contrató)",
        "failure": "Sin contratación",
        "other": "Otro resultado",
        "unknown": "Sin campaña previa",
    },
}

NOMBRES_VARS = {
    "poutcome": "Resultado campaña previa",
    "contact": "Medio de contacto",
    "month": "Mes de contacto",
    "pdays": "Días desde contacto previo",
    "housing": "Crédito hipotecario",
    "age": "Edad",
    "balance": "Saldo anual promedio",
    "loan": "Crédito de consumo",
    "marital": "Estado civil",
    "education": "Nivel educacional",
    "previous": "Contactos previos",
    "default": "Crédito en mora",
    "job": "Ocupación",
}


def fmt(campo):
    mapa = ETIQUETAS.get(campo, {})
    return lambda v: mapa.get(v, str(v))


def bloquear_grafico(fig):
    """Bloquea zoom, arrastre y doble clic para que los gráficos nunca pierdan su vista."""
    fig.update_layout(dragmode=False)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


@st.cache_resource
def cargar_modelo():
    return joblib.load(BASE / "modelo.joblib")


@st.cache_data
def cargar_metricas():
    return json.loads((BASE / "metricas.json").read_text(encoding="utf-8"))


@st.cache_data
def cargar_datos():
    return pd.read_csv(BASE / "datos_dashboard.csv")


def leer_csv_flexible(archivo):
    """Lee un CSV separado por coma o punto y coma sin fallar ante codificaciones comunes."""
    raw = archivo.getvalue()
    if not raw or not raw.strip():
        raise ValueError("El archivo está vacío.")
    texto = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            texto = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if texto is None:
        raise ValueError("No se pudo decodificar el archivo como texto UTF-8 o Latin-1.")
    primera_linea = texto.splitlines()[0] if texto.splitlines() else ""
    sep = ";" if primera_linea.count(";") > primera_linea.count(",") else ","
    return pd.read_csv(StringIO(texto), sep=sep, dtype=str, keep_default_na=False, na_values=[""])


try:
    modelo = cargar_modelo()
    M = cargar_metricas()
    datos = cargar_datos()
except Exception as e:
    st.error("No se pudieron cargar el modelo o los datos. Verifica que `modelo.joblib`, `metricas.json`, "
             "`datos_dashboard.csv` y `bank_features.py` estén junto a `app.py` y que la versión de "
             "scikit-learn coincida con `requirements.txt`.")
    st.caption(f"Detalle técnico: {type(e).__name__}: {e}")
    st.stop()

COLUMNAS = M["columnas_entrada"]
ESQUEMA = M["esquema_entrada"]
UMBRAL = M["umbral"]
MP = M["metricas_prueba"]


def f3(v):
    return "—" if v is None else f"{v:.3f}".replace(".", ",")


def pct(v):
    return "—" if v is None else f"{v * 100:.1f} %".replace(".", ",")


def matriz_fig(matriz, titulo):
    fig = px.imshow(
        matriz,
        x=["Predicho: no priorizar", "Predicho: llamar"],
        y=["Real: no suscribe", "Real: sí suscribe"],
        text_auto=",d",
       color_continuous_scale=[[0.0, "#93c5fd"], [0.35, "#2563eb"], [1.0, "#1e3a8a"]],
        aspect="auto",
    )
    fig.update_layout(
        title=titulo,
        coloraxis_showscale=False,
        margin=dict(t=55, b=20),
        xaxis_title="Decisión sugerida por el modelo",
        yaxis_title="Resultado real (n° de clientes)",
    )
    return bloquear_grafico(fig)


st.title("📞 ¿A quién llamar primero?")
st.caption(
    "Priorización de clientes para campañas de telemarketing bancario · "
    "Introducción a la Ciencia de Datos, Solemne III · Grupo 14 · Modelo: Random Forest"
)

t1, t2, t3, t4 = st.tabs([
    "1. Contexto y hallazgo",
    "2. Resultados del modelo",
    "3. Explorar clientes",
    "4. Evaluar nuevos clientes",
])

# ---------------------------------------------------------------- 1. Contexto
with t1:
    d = {r["decil (10 % de clientes)"]: r for r in M["deciles"]}
    st.subheader("Contexto del problema y decisión")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "**Organización y proceso.** Un banco minorista portugués ofrece depósitos a plazo mediante llamadas de "
            f"telemarketing. Cada llamada consume tiempo de un ejecutivo y solo el **{pct(M['tasa_base_prueba'])}** "
            "de los clientes contactados contrata el producto.\n\n"
            "**Usuario objetivo.** Jefe(a) de campañas de telemarketing.\n\n"
            "**Decisión que informa.** Definir **a qué clientes llamar primero** cuando la capacidad del call center "
            "no alcanza para contactar a toda la cartera."
        )
    with c2:
        st.markdown(
            "**Fuente de datos.** *Bank Marketing*, Repositorio UCI (id 222, `bank-full.csv`; "
            "Moro, Cortez y Rita). Corresponde a campañas reales realizadas entre 2008 y 2010; la documentación oficial "
            "de UCI no declara registros sintéticos.\n\n"
            f"**Datos evaluados en este panel.** Conjunto de prueba reservado de **{M['n_test']:,} clientes** que el "
            "modelo no vio durante el entrenamiento ni en la selección de parámetros.".replace(",", ".")
        )

    st.subheader("Hallazgo principal")
    h1, h2, h3 = st.columns(3)
    tasa1 = d[1]["tasa real de 'yes' (%)"]
    h1.metric(
        "Conversión en el 10 % mejor puntuado",
        f"{tasa1:.1f} %".replace(".", ","),
        f"{d[1]['lift']:.1f} veces la tasa base".replace(".", ","),
        delta_color="off",
    )
    h2.metric(
        "Suscriptores captados llamando al 20 %",
        f"{d[2]['% de suscriptores captados (acum.)']:.1f} %".replace(".", ","),
    )
    h3.metric(
        "Suscriptores captados llamando al 30 %",
        f"{d[3]['% de suscriptores captados (acum.)']:.1f} %".replace(".", ","),
    )
    st.success(
        "**Implicación para la gestión.** Ordenar la cola de llamadas según la probabilidad estimada permite captar "
        "la mayoría de las contrataciones con una fracción del esfuerzo total. El modelo sirve para **priorizar el "
        "orden de llamada**, no como garantía individual de contratación (ver pestaña 2)."
    )

    st.subheader("Criterio de éxito fijado antes de entrenar")
    df_crit = pd.DataFrame(M["criterio_exito"]).copy()
    df_crit["Criterio (definido en 1.5)"] = (
        df_crit["Criterio (definido en 1.5)"]
        .str.replace("'yes'", "«sí»", regex=False)
    )
    df_crit["Umbral"] = df_crit["Umbral"].map(lambda x: f"{x:.2f}".replace(".", ","))
    df_crit["Valor obtenido (prueba)"] = df_crit["Valor obtenido (prueba)"].map(lambda x: f"{x:.3f}".replace(".", ","))
    st.table(df_crit)
    st.info(
        "**Alcance y límites:** Los registros corresponden a campañas de 2008–2010 sobre clientes ya preseleccionados "
        "por el banco, y la validación es aleatoria (no temporal). Por ello, estas métricas representan un techo optimista."
    )

# ---------------------------------------------------------------- 2. Resultados
with t2:
    st.subheader("Desempeño del Random Forest en el conjunto de prueba")
    st.caption(
        f"Regla de decisión: se sugiere llamar si la probabilidad estimada es ≥ **{f3(UMBRAL)}** "
        "(umbral elegido exclusivamente con validación cruzada en entrenamiento)."
    )
    k = st.columns(5)
    k[0].metric("Sensibilidad / Recall («sí»)", f3(MP["recall_yes"]), help="Proporción de suscriptores reales que el modelo logra priorizar.")
    k[1].metric("Precisión («sí»)", f3(MP["precision_yes"]), help="Proporción de clientes priorizados que efectivamente contratan.")
    k[2].metric("Puntaje F1 («sí»)", f3(MP["f1_yes"]), help="Media armónica entre precisión y recall.")
    k[3].metric("PR-AUC", f3(MP["pr_auc"]), help="Capacidad global de ordenamiento sin depender de un umbral fijo (tasa base = 0,117).")
    k[4].metric("ROC-AUC", f3(MP["roc_auc"]))
    st.caption(
        "Desempeño en la clase «no»: precisión 0,947 · recall 0,759 · F1 0,843. "
        "La exactitud global (0,750) es secundaria porque las clases están desbalanceadas (88,3 % «no»)."
    )

    a, b = st.columns(2)
    with a:
        st.plotly_chart(
            matriz_fig(M["matriz_confusion"]["valores"], f"Matriz de confusión en prueba (n = {M['n_test']:,})".replace(",", ".")),
            width="stretch", config=PLOTLY_CONFIG,
        )
        st.caption(
            "**Verdaderos positivos (864):** suscriptores correctamente priorizados. "
            "**Falsos positivos (2.308):** llamadas a clientes que no contratan (costo de tiempo operativo). "
            "**Falsos negativos (405):** suscriptores no priorizados (ventas potencialmente perdidas)."
        )
    with b:
        imp = pd.DataFrame(M["importancia_variables"]).copy()
        imp["variable_es"] = imp["variable"].map(lambda c: NOMBRES_VARS.get(c, c))
        imp = imp.sort_values("caída media de PR-AUC")
        fig = px.bar(
            imp, x="caída media de PR-AUC", y="variable_es", error_x="desv.",
            orientation="h", title="Importancia de variables por permutación",
        )
        fig.update_traces(marker_color=AZUL)
        fig.update_layout(
            xaxis_title="Caída media de PR-AUC al permutar (adimensional)",
            yaxis_title="",
            margin=dict(t=55, b=20),
        )
        st.plotly_chart(bloquear_grafico(fig), width="stretch", config=PLOTLY_CONFIG)
        st.caption(
            "Las variables más influyentes son el resultado previo, el medio de contacto, el mes y los días desde "
            "el último contacto. El mes y el medio reflejan la operación de la campaña más que rasgos del cliente."
        )

    st.subheader("Comparación con la línea base y modelos alternativos (mismo conjunto de prueba)")
    comp = pd.DataFrame(M["comparacion_prueba"]).rename(columns={
        "modelo": "Modelo", "umbral": "Umbral", "recall_yes": "Recall «sí»",
        "precision_yes": "Precisión «sí»", "f1_yes": "F1 «sí»",
        "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "accuracy": "Exactitud",
    })
    for col in comp.columns:
        if col != "Modelo":
            comp[col] = comp[col].map(lambda x: f"{x:.3f}".replace(".", ","))
    st.table(comp)
    st.warning(
        "**Limitaciones clave:** Casi 3 de cada 4 llamadas priorizadas no concretan la venta (precisión 27,2 %): "
        "úsese para ordenar la cola de llamadas, no para descartar de forma absoluta. Además, hay 137 perfiles "
        "idénticos entre entrenamiento y prueba (1,3 %), sin efecto relevante en las métricas."
    )

# ---------------------------------------------------------------- 3. Explorar
with t3:
    st.subheader("Explora el desempeño según umbral y segmento de clientes")
    st.caption(
        f"Controles interactivos sobre el conjunto de prueba (umbral oficial = {f3(UMBRAL)}). "
        "Ajustar estos filtros permite analizar el equilibrio operativo entre cobertura (recall) y eficiencia (precisión)."
    )
    c1, c2 = st.columns([1, 2])
    with c1:
        opciones_umbral = sorted({round(0.05 + 0.01 * i, 2) for i in range(91)} | {UMBRAL})
        umbral = st.select_slider(
            "Umbral de probabilidad para llamar", options=opciones_umbral, value=UMBRAL,
            format_func=lambda v: (f"{v:.4f} (oficial)" if v == UMBRAL else f"{v:.2f}").replace(".", ","),
            help="Se prioriza a los clientes con probabilidad ≥ umbral. Bajarlo aumenta la cobertura, pero suma llamadas sin venta.",
        )
    with c2:
        f1c, f2c, f3c = st.columns(3)
        meses = f1c.multiselect(
            "Mes de contacto", ESQUEMA["categoricas"]["month"],
            default=[], placeholder="Todos los meses", format_func=fmt("month"),
        )
        trabajos = f2c.multiselect(
            "Ocupación", ESQUEMA["categoricas"]["job"],
            default=[], placeholder="Todas las ocupaciones", format_func=fmt("job"),
        )
        contactos = f3c.multiselect(
            "Medio de contacto", ESQUEMA["categoricas"]["contact"],
            default=[], placeholder="Todos los medios", format_func=fmt("contact"),
        )

    df = datos
    if meses:
        df = df[df["month"].isin(meses)]
    if trabajos:
        df = df[df["job"].isin(trabajos)]
    if contactos:
        df = df[df["contact"].isin(contactos)]

    if len(df) == 0:
        st.warning("Ningún cliente cumple con los filtros seleccionados. Quita algún filtro para ver resultados.")
    else:
        y_bool = (df["y"] == "yes").to_numpy()
        m = calcular_metricas(y_bool, df["proba_yes"].to_numpy(), umbral)
        k = st.columns(5)
        k[0].metric("Clientes en el segmento", f"{m['n']:,}".replace(",", "."))
        k[1].metric("Tasa real de suscripción", pct(m["tasa_base"]))
        k[2].metric(
            "Clientes a llamar", f"{m['llamados']:,}".replace(",", "."),
            pct(m["llamados"] / m["n"]) + " del segmento", delta_color="off",
        )
        k[3].metric("Recall «sí»", f3(m["recall"]))
        k[4].metric("Precisión «sí»", f3(m["precision"]))

        if m["positivos"] == 0:
            st.info("Este segmento no registra suscriptores reales, por lo que no es posible calcular el recall.")
        if m["llamados"] == 0:
            st.info("Con este umbral no se prioriza a ningún cliente; baja el umbral para calcular la precisión.")

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(
                matriz_fig(m["matriz"], f"Matriz de confusión del segmento (umbral {f3(umbral)})"),
                width="stretch", config=PLOTLY_CONFIG,
            )
        with g2:
            df_plot = df.assign(resultado_es=df["y"].map({"no": "No suscribe", "yes": "Sí suscribe"}))
            fig = px.histogram(
                df_plot, x="proba_yes", color="resultado_es", nbins=40, barmode="overlay", opacity=0.65,
                color_discrete_map={"No suscribe": GRIS, "Sí suscribe": AZUL},
                labels={"proba_yes": "Probabilidad estimada por el modelo", "resultado_es": "Resultado real"},
                title="Distribución de probabilidades según resultado real",
            )
            fig.add_vline(x=umbral, line_dash="dash", line_color=ROJO, annotation_text="Umbral")
            fig.update_layout(yaxis_title="Cantidad de clientes", margin=dict(t=55, b=20))
            st.plotly_chart(bloquear_grafico(fig), width="stretch", config=PLOTLY_CONFIG)

        if m["positivos"] > 0:
            llam, capt = curva_ganancia(y_bool, df["proba_yes"].to_numpy())
            paso = max(1, len(llam) // 400)
            fig = go.Figure()
            fig.add_scatter(x=llam[::paso], y=capt[::paso], mode="lines", name="Orden del modelo", line=dict(color=AZUL))
            fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", name="Llamar al azar", line=dict(color=GRIS, dash="dot"))
            if m["recall"] is not None:
                fig.add_scatter(
                    x=[m["llamados"] / m["n"] * 100], y=[m["recall"] * 100],
                    mode="markers", name="Umbral seleccionado", marker=dict(color=ROJO, size=11),
                )
            fig.update_layout(
                title="Curva de ganancia acumulada en el segmento",
                xaxis_title="Clientes llamados (% del segmento, ordenados de mayor a menor probabilidad)",
                yaxis_title="Suscriptores captados (%)",
                margin=dict(t=55, b=20),
            )
            st.plotly_chart(bloquear_grafico(fig), width="stretch", config=PLOTLY_CONFIG)
            st.caption("Cuanto más arriba de la línea punteada se ubique la curva azul, mayor ganancia entrega el ordenamiento del modelo.")

# ---------------------------------------------------------------- 4. Nuevos registros
with t4:
    st.subheader("Evaluar un cliente nuevo o una lista en CSV")
    st.caption(
        "El modelo utiliza únicamente las 13 variables disponibles **antes** de realizar la llamada "
        "(no solicita duración, n° de contactos actuales ni día)."
    )

    def decidir(proba):
        return "Llamar (Prioritario)" if proba >= UMBRAL else "No priorizar"

    ejemplo = dict(
        f_age=41, f_job="management", f_marital="married", f_education="tertiary", f_default="no",
        f_balance=8902, f_housing="yes", f_loan="no", f_contact="cellular", f_month="apr",
        f_pdays=249, f_previous=5, f_poutcome="failure",
    )

    def cargar_ejemplo():
        st.session_state.update(ejemplo)

    modo = st.radio(
        "Modalidad de ingreso",
        ["Formulario individual (un cliente)", "Carga masiva por archivo CSV"],
        horizontal=True,
    )

    if modo.startswith("Formulario"):
        st.button("Cargar datos de ejemplo", on_click=cargar_ejemplo)
        cat = ESQUEMA["categoricas"]
        with st.form("form_cliente"):
            c = st.columns(3)
            age = c[0].number_input("Edad (años)", value=35, step=1, key="f_age")
            job = c[1].selectbox("Ocupación", cat["job"], index=0, format_func=fmt("job"), key="f_job")
            marital = c[2].selectbox("Estado civil", cat["marital"], index=1, format_func=fmt("marital"), key="f_marital")

            c = st.columns(3)
            education = c[0].selectbox("Nivel educacional", cat["education"], index=1, format_func=fmt("education"), key="f_education")
            default = c[1].selectbox("¿Tiene deuda en mora?", cat["default"], index=0, format_func=fmt("default"), key="f_default")
            balance = c[2].number_input("Saldo anual promedio (€)", value=500, step=100, key="f_balance")

            c = st.columns(3)
            housing = c[0].selectbox("¿Tiene crédito hipotecario?", cat["housing"], index=0, format_func=fmt("housing"), key="f_housing")
            loan = c[1].selectbox("¿Tiene crédito de consumo?", cat["loan"], index=0, format_func=fmt("loan"), key="f_loan")
            contact = c[2].selectbox("Medio de contacto", cat["contact"], index=0, format_func=fmt("contact"), key="f_contact")

            c = st.columns(4)
            month = c[0].selectbox("Mes planificado del contacto", cat["month"], index=8, format_func=fmt("month"), key="f_month")
            pdays = c[1].number_input("Días desde contacto previo (−1 = nunca)", value=-1, step=1, key="f_pdays")
            previous = c[2].number_input("Contactos en campañas previas", value=0, step=1, key="f_previous")
            poutcome = c[3].selectbox("Resultado campaña anterior", cat["poutcome"], index=3, format_func=fmt("poutcome"), key="f_poutcome")

            enviar = st.form_submit_button("Calcular probabilidad", type="primary")

        if enviar:
            fila = pd.DataFrame([dict(
                age=age, job=job, marital=marital, education=education, default=default,
                balance=balance, housing=housing, loan=loan, contact=contact, month=month,
                pdays=pdays, previous=previous, poutcome=poutcome,
            )])
            X, problemas, avisos, _ = validar_registros(fila, ESQUEMA, COLUMNAS)
            if problemas:
                st.error("No se pudo evaluar el registro porque faltan datos o hay valores fuera de rango. Revisa las indicaciones:")
                st.table(pd.DataFrame(problemas).drop(columns="fila"))
            else:
                try:
                    p = float(modelo.predict_proba(X)[:, 1][0])
                except Exception as e:
                    st.error("El modelo no pudo procesar este registro. Verifica los valores ingresados.")
                    st.caption(f"Detalle técnico: {type(e).__name__}")
                else:
                    for a in avisos:
                        st.warning(a["aviso"] + " Revisa si los antecedentes son consistentes.")
                    posicion = float((datos["proba_yes"] >= p).mean())
                    r = st.columns(3)
                    r[0].metric("Probabilidad estimada", pct(p))
                    r[1].metric("Decisión sugerida", decidir(p), help=f"Se sugiere llamar si la probabilidad es ≥ {f3(UMBRAL)}.")
                    r[2].metric(
                        "Ubicación relativa en cartera",
                        f"Top {posicion * 100:.0f} %".replace(".", ","),
                        help="Porcentaje de clientes de prueba con probabilidad igual o superior.",
                    )
                    st.caption(
                        f"Referencia: la tasa base de suscripción es {pct(M['tasa_base_prueba'])}. "
                        "Este valor es una estimación estadística para priorizar llamadas, no una garantía individual."
                    )
    else:
        plantilla = pd.DataFrame([{
            k: v for k, v in zip(COLUMNAS, [41, "management", "married", "tertiary", "no", 8902,
                                            "yes", "no", "cellular", "apr", 249, 5, "failure"])
        }])
        st.download_button(
            "Descargar plantilla CSV de ejemplo",
            plantilla.to_csv(index=False).encode("utf-8"),
            file_name="plantilla_clientes.csv",
            mime="text/csv",
        )
        archivo = st.file_uploader("Sube un archivo CSV (máximo 5.000 filas)", type=["csv"])
        if archivo is not None:
            try:
                crudo = leer_csv_flexible(archivo)
            except Exception as e:
                st.error(f"No se pudo leer el archivo ({e}). Verifica que sea un CSV válido separado por comas o punto y coma.")
                crudo = None
            if crudo is not None:
                if crudo.empty:
                    st.error("El archivo no contiene filas de datos debajo del encabezado.")
                elif len(crudo) > 5000:
                    st.error(f"El archivo tiene {len(crudo):,} filas; el máximo permitido es 5.000.".replace(",", "."))
                else:
                    extras = [c for c in ("duration", "campaign", "day", "y") if c in crudo.columns]
                    if extras:
                        st.info(f"Se omitieron automáticamente las columnas {', '.join(extras)} por no estar disponibles antes de llamar.")
                    X, problemas, avisos, idx_ok = validar_registros(crudo, ESQUEMA, COLUMNAS)
                    if problemas:
                        st.error(f"Se detectaron {len(problemas)} observación(es). Las filas con error no se evalúan hasta corregirlas:")
                        st.table(pd.DataFrame(problemas))
                    for a in avisos:
                        st.warning(f"Fila {a['fila']}: {a['aviso']}")
                    if X is not None and len(X) > 0:
                        try:
                            proba = modelo.predict_proba(X)[:, 1]
                        except Exception as e:
                            st.error("El modelo no pudo procesar las filas válidas. Revisa el formato de los datos.")
                            st.caption(f"Detalle técnico: {type(e).__name__}")
                        else:
                            res = X.copy()
                            for col_cat, mapa in ETIQUETAS.items():
                                if col_cat in res.columns:
                                    res[col_cat] = res[col_cat].map(lambda v, mp=mapa: mp.get(v, v))
                            res.insert(0, "fila_csv", [i + 2 for i in idx_ok])
                            res["probabilidad_yes"] = proba.round(4)
                            res["decision_sugerida"] = np.where(proba >= UMBRAL, "Llamar (Prioritario)", "No priorizar")
                            res = res.sort_values("probabilidad_yes", ascending=False)
                            n_llamar = int((proba >= UMBRAL).sum())
                            st.success(
                                f"{len(res)} cliente(s) evaluados; **{n_llamar}** sugeridos para llamar "
                                f"({n_llamar / len(res) * 100:.0f} %). Ordenados de mayor a menor probabilidad."
                            )
                            if len(res) > 50:
                                st.caption("Mostrando los primeros 50 registros ordenados; descarga el CSV para ver la lista completa.")
                            st.table(res.head(50))
                            st.download_button(
                                "Descargar resultados completos (CSV)",
                                res.to_csv(index=False).encode("utf-8"),
                                file_name="resultados_clientes.csv",
                                mime="text/csv",
                            )
