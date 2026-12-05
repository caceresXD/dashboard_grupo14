# ¿A quién llamar primero? Dashboard Solemne III (Grupo 14)

Dashboard interactivo en Streamlit que comunica los resultados del modelo Random Forest entrenado con el conjunto
**Bank Marketing** (UCI Machine Learning Repository, id 222, `bank-full.csv`). Usuario: jefe(a) de campañas de
telemarketing. Decisión: a qué clientes llamar primero.

**Aplicación en línea:** `[PENDIENTE: pegar URL pública tras desplegar en Streamlit Community Cloud]`

## Qué muestra

1. **Contexto y hallazgo:** organización, usuario, decisión, fuente de datos, criterio de éxito y el hallazgo principal.
2. **Resultados del modelo:** métricas en el conjunto de prueba reservado (incluyendo precisión, recall y F1 por clase), matriz de confusión con interpretación de falsos positivos y falsos negativos, importancia de variables, comparación con la línea base y limitaciones.
3. **Explorar clientes:** slider de umbral y filtros por mes, ocupación y tipo de contacto; actualizan indicadores, matriz de confusión, distribución de probabilidades y curva de ganancia.
4. **Evaluar nuevos clientes:** formulario (un cliente) o archivo CSV (varios, separado por `,` o `;`). Devuelve la probabilidad de suscripción y la decisión sugerida. Valida los datos y explica cómo corregir los errores sin detener la aplicación.

## Ejecutar localmente

Requiere Python 3.11 o superior.

```bash
git clone <URL-DEL-REPOSITORIO>
cd <carpeta-del-repositorio>
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Se abre en `http://localhost:8501`.

## Archivos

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

## Publicar en Streamlit Community Cloud

1. Sube a un repositorio público de GitHub todos los archivos de la tabla anterior, más este README (en la raíz).
2. En https://share.streamlit.io elige **New app**, selecciona el repositorio y la rama, y como archivo principal `app.py`.
3. En **Advanced settings** elige Python 3.12 (o 3.11+).
4. Publica y verifica que la URL abra sin iniciar sesión (ventana de incógnito). Debe seguir accesible hasta la publicación de notas.

## Notas

- Si `modelo.joblib` se regenera, hay que actualizar la versión de scikit-learn en `requirements.txt` con la de `metricas.json → versiones → python_sklearn`.
- Los datos corresponden a campañas reales de un banco portugués (2008–2010). No son sintéticos, pero pueden no representar la situación actual; las métricas son un techo optimista.
