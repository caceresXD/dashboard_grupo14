# ¿A quién llamar primero? Dashboard Solemne III (Grupo 14)

Dashboard interactivo en Streamlit que comunica los resultados del modelo Random Forest entrenado con el conjunto
**Bank Marketing** (UCI Machine Learning Repository, id 222, `bank-full.csv`). Usuario: jefe(a) de campañas de
telemarketing. Decisión: a qué clientes llamar primero.

**Aplicación en línea:** https://dashboardgrupo14-jee2ngupipk734gkrs7w5j.streamlit.app/

Integrantes: Máximo Inostroza Rojas y Benjamín Pardo Cáceres. Introducción a la Ciencia de Datos, Universidad San Sebastián.

## Contenido del repositorio

| Carpeta | Contenido |
|---|---|
| `dashboard_grupo14/` | Aplicación Streamlit y los archivos que necesita para funcionar |
| `cuaderno/` | Cuaderno 1 (Jupyter), ejecutado y con sus salidas: análisis completo y exportación del modelo |

## Qué muestra el dashboard

1. **Contexto y hallazgo:** organización, usuario, decisión, fuente de datos, criterio de éxito y el hallazgo principal.
2. **Resultados del modelo:** métricas en el conjunto de prueba reservado (precisión, recall y F1 por clase), matriz de confusión con interpretación de falsos positivos y falsos negativos, importancia de variables, comparación con la línea base y limitaciones.
3. **Explorar clientes:** control de umbral (parte en el umbral oficial, 0,4443) y filtros por mes, ocupación y tipo de contacto; actualizan indicadores, matriz de confusión, distribución de probabilidades y curva de ganancia.
4. **Evaluar nuevos clientes:** formulario (un cliente) o archivo CSV (varios, separado por `,` o `;`). Devuelve la probabilidad de suscripción y la decisión sugerida. Valida los datos y explica cómo corregir los errores sin detener la aplicación.

## Ejecutar el dashboard localmente

Requiere Python 3.11 o superior.

```bash
git clone https://github.com/caceresXD/dashboard_grupo14.git
cd dashboard_grupo14/dashboard_grupo14
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Se abre en `http://localhost:8501`.

## Archivos del dashboard (carpeta `dashboard_grupo14/`)

| Archivo | Contenido |
|---|---|
| `app.py` | Aplicación Streamlit |
| `utilidades.py` | Métricas, curva de ganancia y validación de registros |
| `bank_features.py` | Función `agregar_variables` que el modelo necesita (debe estar junto a `app.py`) |
| `modelo.joblib` | Pipeline de scikit-learn: variables nuevas, preprocesamiento y Random Forest |
| `metricas.json` | Umbral, métricas de prueba, comparación de modelos, importancia, deciles y esquema de entrada |
| `datos_dashboard.csv` | Conjunto de prueba (30 %, 10.851 clientes) con resultado real y probabilidad del modelo |
| `requirements.txt` | Dependencias (`scikit-learn==1.9.1` fijado en la versión con que se guardó el modelo) |

## Entrada del modelo

13 columnas: `age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan`, `contact`, `month`, `pdays`,
`previous`, `poutcome`, con los valores tal como vienen en `bank-full.csv`. No se usan `duration`, `campaign` ni `day`
porque no se conocen antes de llamar (fuga de información). Los rangos y valores válidos se leen de `metricas.json`.
En la pestaña 4 hay un botón para descargar una plantilla CSV.

## Cuaderno 1

`cuaderno/Cuaderno1_Grupo14.ipynb` contiene el análisis completo según CRISP-DM: muestra estratificada del 80 % con
semilla 14, calidad de datos, preparación, PCA, variables nuevas, modelos, evaluación y exportación de los archivos del
dashboard. El informe cita sus celdas por etiqueta (por ejemplo, `C1-26`).

Para volver a ejecutarlo de principio a fin:

```bash
cd cuaderno
pip install pandas numpy scikit-learn==1.9.1 matplotlib seaborn joblib notebook
jupyter notebook Cuaderno1_Grupo14.ipynb
```

Si no encuentra `bank-full.csv` en `../data/` o `data/`, lo descarga desde UCI. Las cifras del informe se obtuvieron
con pandas 3.1.0, numpy 2.5.4 y scikit-learn 1.9.1; con otras versiones pueden variar levemente.
También se puede abrir en [Google Colab](https://colab.research.google.com/github/caceresXD/dashboard_grupo14/blob/main/cuaderno/Cuaderno1_Grupo14.ipynb).

## Publicación

La aplicación está publicada en Streamlit Community Cloud desde la rama `main` de este repositorio, con
`dashboard_grupo14/app.py` como archivo principal. Si `modelo.joblib` se regenera, hay que actualizar la versión de
scikit-learn en `requirements.txt` con la de `metricas.json → versiones → python_sklearn`.

## Datos

Los datos corresponden a campañas reales de un banco portugués (2008–2010), publicadas por Moro, Cortez y Rita en el
repositorio UCI (DOI 10.24432/C5K306). No son sintéticos, pero pueden no representar la situación actual; las métricas
son un techo optimista.
