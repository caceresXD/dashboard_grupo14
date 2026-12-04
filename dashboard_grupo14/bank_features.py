# [C1-14] Variables nuevas propuestas con ayuda de IA — Grupo 14
# Este archivo debe estar junto a app.py en el repositorio del dashboard.
import numpy as np
import pandas as pd

VARIABLES_NUEVAS = ["contactado_antes", "n_creditos", "log_balance", "edad_extrema"]


def agregar_variables(X):
    X = pd.DataFrame(X).copy()
    # 1) ¿Fue contactado en una campaña anterior? (pdays = -1 significa "nunca")
    X["contactado_antes"] = (X["pdays"] != -1).astype(int)
    # 2) Carga crediticia: n° de créditos vigentes (hipotecario + consumo + en mora)
    X["n_creditos"] = ((X["housing"] == "yes").astype(int) + (X["loan"] == "yes").astype(int)
                       + (X["default"] == "yes").astype(int))
    # 3) Saldo en escala logarítmica con signo (reduce el efecto de saldos extremos)
    X["log_balance"] = np.sign(X["balance"]) * np.log1p(np.abs(X["balance"]))
    # 4) Edad en los extremos del ciclo de vida (estudiantes / jubilados)
    X["edad_extrema"] = ((X["age"] < 30) | (X["age"] >= 60)).astype(int)
    return X
