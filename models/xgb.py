# models/xgb.py
from datetime import datetime
import os
import pandas as pd
import mlflow
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score

#mlflow logging
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Agua_Potavel")
mlflow.autolog()

#escrever o path como se estivesse na raiz pois o script é executado por main.py
X_train = pd.read_csv("data/X_train_ready.csv")
y_train = pd.read_csv("data/y_train_ready.csv").values.ravel()

X_test = pd.read_csv("data/X_test_ready.csv")
y_test = pd.read_csv("data/y_test_ready.csv").values.ravel()

with mlflow.start_run(run_name="XGBoost_Model"):
    modelo = XGBClassifier(random_state=67)
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)

    acuracia = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='binary')

    mlflow.log_metric("acuracia_teste", acuracia)
    mlflow.log_metric("f1_score_teste", f1)

data_atual = datetime.now().strftime("%d/%m/%Y %H:%M:%S")

novos_resultados = {
    "Data_Execucao": [data_atual],
    "Modelo": ["XGBoost"],
    "Acuracia": [acuracia],
    "F1_Score": [f1]
}

df_novos = pd.DataFrame(novos_resultados)

if os.path.exists("data/progresso_modelos.csv"):
    df_antigo = pd.read_csv("data/progresso_modelos.csv")
    df_final = pd.concat([df_antigo, df_novos]).drop_duplicates(subset=["Modelo"], keep="last")
else:
    df_final = df_novos

df_final.to_csv("data/progresso_modelos.csv", index=False)