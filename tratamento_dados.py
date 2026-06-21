import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/water_potability.csv")

# Tratamento de nulos
imputer = SimpleImputer(strategy='median')
X = df.drop(columns=['Potability'])
y = df['Potability']
X_clean = imputer.fit_transform(X)

# Divisão treino/teste com estratificação para o desbalanceamento
X_train, X_test, y_train, y_test = train_test_split(X_clean, y, test_size=0.2, random_state=67, stratify=y)

# Escalonamento
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Salvar os dados tratados em arquivos temporários para os outros scripts usarem
pd.DataFrame(X_train_scaled).to_csv("data/X_train_ready.csv", index=False)
pd.DataFrame(X_test_scaled).to_csv("data/X_test_ready.csv", index=False)
y_train.to_csv("data/y_train_ready.csv", index=False)
y_test.to_csv("data/y_test_ready.csv", index=False)

print("Dados tratados e prontos para o treino!")