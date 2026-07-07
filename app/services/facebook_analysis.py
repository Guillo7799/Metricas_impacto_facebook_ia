import pandas as pd
import plotly.express as px
import plotly.io as pio


def cargar_datos():
    # Carga el dataset de Facebook desde la carpeta data usando punto y coma como separador
    df = pd.read_csv("data/dataset_Facebook.csv", sep=";")

    # Calcula el total de interacciones sumando las métricas principales de cada publicación
    df["interacciones"] = (
        df["reacciones"] +
        df["comentarios"] +
        df["compartidos"] +
        df["clics"]
    )

    # Calcula el porcentaje de engagement con base en las interacciones y el alcance
    df["engagement"] = (df["interacciones"] / df["alcance"]) * 100

    # Clasifica el nivel de impacto de cada publicación según el valor de engagement
    df["nivel_impacto"] = pd.cut(
        df["engagement"],
        bins=[0, 20, 28, 100],
        labels=["Bajo", "Medio", "Alto"]
    )

    # Retorna el dataframe con las nuevas columnas calculadas
    return df


def obtener_metricas_dashboard():
    # Carga los datos ya procesados con interacciones, engagement y nivel de impacto
    df = cargar_datos()

    # Calcula el total de publicaciones registradas en el dataset
    total_publicaciones = len(df)

    # Calcula el alcance total acumulado de todas las publicaciones
    alcance_total = int(df["alcance"].sum())

    # Calcula el engagement promedio de todas las publicaciones
    engagement_promedio = round(df["engagement"].mean(), 2)

    # Identifica la publicación con mayor engagement
    mejor_publicacion = df.sort_values(
        by="engagement",
        ascending=False
    ).iloc[0]

    # Genera un gráfico de barras con las interacciones acumuladas por producto
    grafico_productos = px.bar(
        df.groupby("producto")["interacciones"].sum().reset_index(),
        x="producto",
        y="interacciones",
        title="Interacciones por producto"
    )

    # Genera un gráfico circular con la distribución de publicaciones por nivel de impacto
    grafico_impacto = px.pie(
        df,
        names="nivel_impacto",
        title="Distribución de publicaciones por nivel de impacto"
    )

    # Obtiene las cinco publicaciones con mayor engagement
    top_publicaciones = df.sort_values(
        by="engagement",
        ascending=False
    ).head(5)

    # Genera una recomendación automática con base en los datos analizados
    recomendacion = generar_recomendacion(df)

    # Retorna las métricas, gráficos y resultados principales del dashboard
    return {
        "total_publicaciones": total_publicaciones,
        "alcance_total": alcance_total,
        "engagement_promedio": engagement_promedio,
        "mejor_publicacion": mejor_publicacion,
        "grafico_productos_html": pio.to_html(grafico_productos, full_html=False),
        "grafico_impacto_html": pio.to_html(grafico_impacto, full_html=False),
        "top_publicaciones": top_publicaciones.to_dict(orient="records"),
        "recomendacion": recomendacion
    }


def generar_recomendacion(df):
    # Identifica el tipo de contenido con mayor engagement promedio
    mejor_tipo = (
        df.groupby("tipo_contenido")["engagement"]
        .mean()
        .sort_values(ascending=False)
        .index[0]
    )

    # Identifica el producto con mayor engagement promedio
    mejor_producto = (
        df.groupby("producto")["engagement"]
        .mean()
        .sort_values(ascending=False)
        .index[0]
    )

    # Retorna una recomendación textual basada en los mejores resultados encontrados
    return (
        f"El tipo de contenido con mejor rendimiento es '{mejor_tipo}'. "
        f"El producto con mayor impacto promedio es '{mejor_producto}'. "
        "Se recomienda priorizar este tipo de publicación en futuras campañas."
    )