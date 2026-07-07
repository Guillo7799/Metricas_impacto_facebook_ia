# Importa la librería para guardar y cargar modelos entrenados
import joblib

# Permite trabajar con rutas de archivos de forma independiente del sistema operativo
from pathlib import Path

# Importa pandas para manipulación de datos
import pandas as pd

# Importa Plotly para la generación de gráficos
import plotly.express as px
import plotly.io as pio

# Importa las métricas utilizadas para evaluar el modelo de regresión
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Importa el algoritmo XGBoost para regresión
from xgboost import XGBRegressor

# Importa la función encargada de preparar los datos para el entrenamiento
from app.services.ingenieria import preparar_datos_modelo


def entrenar_modelo():

    # Obtiene los datos de entrenamiento, prueba y las columnas utilizadas por el modelo
    X_train, X_test, y_train, y_test, columnas = preparar_datos_modelo()

    # Configura el modelo XGBoost con los hiperparámetros seleccionados
    modelo = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=42
    )

    # Entrena el modelo utilizando los datos de entrenamiento
    modelo.fit(X_train, y_train)

    # Genera las predicciones sobre el conjunto de prueba
    predicciones = modelo.predict(X_test)

    # Calcula el Error Absoluto Medio (MAE)
    mae = mean_absolute_error(y_test, predicciones)

    # Calcula la Raíz del Error Cuadrático Medio (RMSE)
    rmse = mean_squared_error(y_test, predicciones) ** 0.5

    # Calcula el coeficiente de determinación R²
    r2 = r2_score(y_test, predicciones)

    # Obtiene la importancia de cada variable utilizada por el modelo
    importancia = sorted(
        zip(columnas, modelo.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    )

    # Retorna el modelo entrenado junto con sus métricas e importancia de variables
    return modelo, mae, rmse, r2, importancia


def generar_grafico_importancia(importancia):

    # Convierte las diez variables más importantes en un DataFrame
    df_importancia = pd.DataFrame(
        importancia[:10],
        columns=["Variable", "Importancia"]
    )

    # Genera un gráfico de barras horizontal con la importancia de las variables
    grafico = px.bar(
        df_importancia,
        x="Importancia",
        y="Variable",
        orientation="h",
        title="Variables más importantes del modelo XGBoost",
        labels={
            "Importancia": "Importancia",
            "Variable": "Variable"
        }
    )

    # Invierte el eje Y para mostrar la variable más importante en la parte superior
    grafico.update_layout(
        yaxis=dict(autorange="reversed")
    )

    # Convierte el gráfico a formato HTML para ser mostrado en el dashboard
    return pio.to_html(grafico, full_html=False)


def generar_insights(mae, r2, importancia):

    # Inicializa una lista donde se almacenarán los hallazgos del modelo
    insights = []

    # Describe el porcentaje de variabilidad explicado por el modelo
    insights.append(
        f"El modelo logró explicar aproximadamente el {r2 * 100:.0f}% de la variabilidad de las interacciones."
    )

    # Indica cuál fue la variable más importante para realizar la predicción
    insights.append(
        f"La variable con mayor influencia fue '{importancia[0][0]}'."
    )

    # Muestra el error absoluto promedio obtenido durante la evaluación
    insights.append(
        f"El error absoluto medio fue de {mae:.2f} interacciones por publicación."
    )

    # Agrega una interpretación del comportamiento observado en el modelo
    insights.append(
        "El alcance de una publicación influye significativamente en la cantidad de interacciones obtenidas."
    )

    # Resume la utilidad práctica del modelo predictivo
    insights.append(
        "El modelo XGBoost permite estimar el impacto esperado de una publicación a partir de sus métricas de rendimiento."
    )

    # Retorna la lista de conclusiones generadas
    return insights


def guardar_modelo(modelo):

    # Obtiene la ruta de la carpeta donde será almacenado el modelo entrenado
    carpeta = Path(__file__).resolve().parents[2] / "models"

    # Crea la carpeta si todavía no existe
    carpeta.mkdir(exist_ok=True)

    # Define el nombre del archivo donde se guardará el modelo
    ruta = carpeta / "xgboost_model.pkl"

    # Guarda el modelo utilizando Joblib
    joblib.dump(modelo, ruta)

    # Retorna la ubicación donde fue almacenado el modelo
    return ruta


# Permite ejecutar este archivo directamente para entrenar y guardar el modelo
if __name__ == "__main__":

    # Entrena el modelo y obtiene las métricas de evaluación
    modelo, mae, rmse, r2, importancia = entrenar_modelo()

    # Guarda el modelo entrenado en la carpeta correspondiente
    ruta = guardar_modelo(modelo)

    # Imprime un encabezado informativo
    print("\nMODELO ENTRENADO")
    print("=" * 60)

    # Muestra las métricas obtenidas durante la evaluación
    print(f"MAE : {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²  : {r2:.4f}")

    # Muestra las diez variables más importantes para el modelo
    print("\nTOP 10 VARIABLES")

    for nombre, valor in importancia[:10]:
        print(f"{nombre:65} {valor:.4f}")

    # Indica la ubicación donde quedó almacenado el modelo entrenado
    print(f"\nModelo guardado en:\n{ruta}")