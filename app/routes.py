# Importa las herramientas de Flask para crear rutas y renderizar plantillas HTML
from flask import Blueprint, render_template

# Importa la función encargada de generar los resultados del análisis exploratorio
from app.services.exploracion import generar_graficos_eda

# Importa las funciones relacionadas con el entrenamiento del modelo y la generación de resultados
from app.services.modelo_xgboost import (
    entrenar_modelo,
    generar_insights,
    generar_grafico_importancia
)

# Crea un Blueprint para organizar las rutas de la aplicación
main = Blueprint("main", __name__)


# Define la ruta principal de la aplicación
@main.route("/")
def dashboard():
    # Genera los gráficos y métricas correspondientes al análisis exploratorio
    eda = generar_graficos_eda()

    # Entrena el modelo XGBoost y obtiene las métricas de evaluación
    _, mae, rmse, r2, importancia = entrenar_modelo()

    # Genera los insights automáticos obtenidos a partir del modelo
    insights = generar_insights(mae, r2, importancia)

    # Genera el gráfico con la importancia de las variables predictoras
    grafico_importancia = generar_grafico_importancia(importancia)

    # Renderiza la plantilla principal enviando toda la información necesaria para el dashboard
    return render_template(
        "dashboard.html",
        resumen=eda["resumen"],
        grafico_tipos=eda["grafico_tipos_html"],
        grafico_paid=eda["grafico_paid_html"],
        grafico_hora=eda["grafico_hora_html"],
        grafico_dia=eda["grafico_dia_html"],
        grafico_correlacion=eda["grafico_correlacion_html"],
        grafico_importancia=grafico_importancia,
        mae=round(mae, 2),
        rmse=round(rmse, 2),
        r2=round(r2, 4),
        insights=insights
    )