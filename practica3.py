import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Cargar el conjunto de datos de cáncer de mama
data = load_breast_cancer()

x = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

print("Primeras filas del conjunto de datos:")
print(x.head())

print("\nDistribución de clases:")
print(y.value_counts())

print("\nNombre de las clases:")
print(data.target_names)


# Dividir el conjunto de datos en entrenamiento y prueba
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTamaño del conjunto de entrenamiento:", x_train.shape[0])
print("Tamaño del conjunto de prueba:", x_test.shape[0])

# Crear un pipeline con estandarización y regresión logística
Pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logistic', LogisticRegression(max_iter=1000))
])

# Entrenar el modelo
Pipeline.fit(x_train, y_train)
# Realizar predicciones en el conjunto de prueba
y_pred = Pipeline.predict(x_test)
# Evaluar el rendimiento del modelo
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
print("\nResultados de la evaluación:")
print(f"Exactitud: {accuracy:.4f}")
print(f"Precisión: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=data.target_names))
print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred))

print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=data.target_names))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(Pipeline, x, y, cv=cv, scoring="f1")

print("\n======VALIDACIÓN CRUZADA======")
print("F1-score por fold:", cv_scores)
print("Promedio F1-Score:", cv_scores.mean())
print("Desviación estándar:", cv_scores.std())

# Visualización de la matriz de confusión
plt.figure(figsize=(8, 4))
plt.plot(range(1,6), cv_scores, marker='o')
plt.title('F1-Score por Fold en Validación Cruzada')
plt.xlabel('Fold')
plt.ylabel('F1-Score')
plt.grid(True)
plt.show()