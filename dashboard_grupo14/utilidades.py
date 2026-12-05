"""Funciones puras del dashboard (sin Streamlit): métricas, curva de ganancia y validación de registros."""
import numpy as np
import pandas as pd


def calcular_metricas(y_real, proba, umbral):
    """Métricas de la clase 'yes' y matriz de confusión para un umbral dado."""
    y = np.asarray(y_real).astype(bool)
    pred = np.asarray(proba) >= umbral
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    tn = int((~y & ~pred).sum())
    recall = tp / (tp + fn) if (tp + fn) else None
    precision = tp / (tp + fp) if (tp + fp) else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": len(y), "llamados": tp + fp,
        "positivos": tp + fn, "recall": recall, "precision": precision, "f1": f1,
        "tasa_base": (tp + fn) / len(y) if len(y) else None,
        "matriz": [[tn, fp], [fn, tp]],
    }


def curva_ganancia(y_real, proba):
    """% acumulado de suscriptores captados al llamar a los clientes por probabilidad descendente."""
    y = np.asarray(y_real).astype(bool)
    if len(y) == 0 or y.sum() == 0:
        return np.array([0.0]), np.array([0.0])
    orden = np.argsort(-np.asarray(proba), kind="stable")
    captados = np.cumsum(y[orden]) / y.sum() * 100
    llamados = np.arange(1, len(y) + 1) / len(y) * 100
    return llamados, captados


def validar_registros(df, esquema, columnas):
    """Valida un DataFrame contra el esquema de entrada del modelo.

    Devuelve (X_validas, problemas, avisos, indices_validos):
      - problemas: errores que impiden predecir esa fila (con cómo corregirlos)
      - avisos: incoherencias que no impiden predecir
    La fila se numera como en el archivo CSV (encabezado = fila 1).
    """
    problemas, avisos = [], []
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    duplicadas = [c for c in pd.Index(df.columns)[pd.Index(df.columns).duplicated()].unique()]
    if duplicadas:
        problemas.append({
            "fila": "—", "columna": ", ".join(duplicadas),
            "problema": "Columnas repetidas en el archivo",
            "cómo corregir": "Elimina las columnas duplicadas para que cada nombre aparezca una sola vez.",
        })
        return None, problemas, avisos, []

    faltan = [c for c in columnas if c not in df.columns]
    if faltan:
        problemas.append({
            "fila": "—", "columna": ", ".join(faltan),
            "problema": "Faltan columnas obligatorias",
            "cómo corregir": "Agrega esas columnas con los nombres exactos (usa la plantilla CSV).",
        })
        return None, problemas, avisos, []

    X = df[columnas].copy().reset_index(drop=True)
    malas = pd.Series(False, index=X.index)

    def reg(idx, col, prob, corr):
        malas.loc[idx] = True
        problemas.append({"fila": int(idx) + 2, "columna": col, "problema": prob, "cómo corregir": corr})

    for col, r in esquema["numericas"].items():
        crudo = X[col]
        vacio = crudo.isna() | (crudo.astype(str).str.strip() == "")
        num = pd.to_numeric(crudo, errors="coerce")
        for idx in X.index:
            val_num = num.iloc[idx]
            if vacio.iloc[idx]:
                reg(idx, col, "Valor vacío", f"Ingresa un número entero entre {r['min']} y {r['max']}.")
            elif pd.isna(val_num) or not np.isfinite(float(val_num)):
                reg(idx, col, f"'{crudo.iloc[idx]}' no es un número válido", "Usa solo dígitos enteros, sin texto ni símbolos.")
            elif float(val_num) != int(float(val_num)):
                reg(idx, col, f"{val_num} no es un entero", "Redondea a un número entero.")
            elif not (r["min"] <= float(val_num) <= r["max"]):
                reg(
                    idx, col, f"{int(float(val_num))} está fuera del rango visto en entrenamiento",
                    f"Usa un valor entre {r['min']} y {r['max']}.",
                )
        X[col] = num

    for col, validos in esquema["categoricas"].items():
        limpio = X[col].astype("string").str.strip()
        for idx in X.index:
            v = limpio.iloc[idx]
            if pd.isna(v) or v == "":
                reg(idx, col, "Valor vacío", f"Elige uno de: {', '.join(validos)}.")
            elif v not in validos:
                reg(
                    idx, col, f"'{v}' no es un valor válido",
                    f"Usa exactamente uno de: {', '.join(validos)} (minúsculas, en inglés).",
                )
        X[col] = limpio.astype(object)

    ok = ~malas
    for idx in X.index[ok]:
        f = X.loc[idx]
        if f["pdays"] == -1 and (f["previous"] > 0 or f["poutcome"] != "unknown"):
            avisos.append({
                "fila": int(idx) + 2,
                "aviso": "pdays = −1 (nunca contactado), pero hay contactos previos o poutcome distinto de 'unknown'.",
            })
        elif f["pdays"] >= 0 and f["previous"] == 0:
            avisos.append({
                "fila": int(idx) + 2,
                "aviso": "pdays ≥ 0 (contactado antes), pero previous = 0.",
            })
    X_ok = X[ok].copy()
    for col in esquema["numericas"]:
        X_ok[col] = X_ok[col].astype(int)
    return X_ok, problemas, avisos, list(X.index[ok])
