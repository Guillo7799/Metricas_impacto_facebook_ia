import pandas as pd
import plotly.express as px
import plotly.io as pio

# Importa las funciones encargadas de cargar y limpiar el dataset
from app.services.preparacion import cargar_dataset, limpiar_dataset


def obtener_dataset_limpio():
    # Carga el dataset original
    df = cargar_dataset()

    # Aplica el proceso de limpieza definido en el módulo de preparación
    df = limpiar_dataset(df)

    # Retorna el dataset ya limpio
    return df


def traducir_valores_dashboard(df):
    # Crea una copia del dataframe para no modificar el original
    df = df.copy()

    # Traduce los valores de la columna Type para mostrarlos en español
    df["Type"] = df["Type"].replace({
        "Photo": "Foto",
        "Status": "Estado",
        "Link": "Enlace",
        "Video": "Video"
    })

    # Traduce los valores de la columna Paid para identificar publicaciones orgánicas o pagadas
    df["Paid"] = df["Paid"].replace({
        0: "Orgánica",
        1: "Pagada"
    })

    # Traduce los números de la semana a nombres de días en español
    df["Post Weekday"] = df["Post Weekday"].replace({
        1: "Lunes",
        2: "Martes",
        3: "Miércoles",
        4: "Jueves",
        5: "Viernes",
        6: "Sábado",
        7: "Domingo"
    })

    # Retorna el dataframe con valores traducidos para el dashboard
    return df


def generar_resumen_eda(df):
    # Genera un diccionario con métricas generales del dataset
    resumen = {
        # Cantidad total de registros del dataset
        "total_registros": len(df),

        # Cantidad total de columnas del dataset
        "total_columnas": len(df.columns),

        # Promedio de interacciones totales
        "promedio_interacciones": round(df["Total Interactions"].mean(), 2),

        # Valor máximo registrado en las interacciones totales
        "max_interacciones": int(df["Total Interactions"].max()),

        # Tipo de publicación más frecuente
        "tipo_mas_frecuente": df["Type"].mode()[0],

        # Promedio del alcance total de las publicaciones
        "promedio_alcance": round(df["Lifetime Post Total Reach"].mean(), 2),
    }

    # Retorna el resumen generado
    return resumen


def generar_graficos_eda():
    # Obtiene el dataset limpio para trabajar en la exploración de datos
    df_original = obtener_dataset_limpio()

    # Genera el resumen estadístico general del dataset
    resumen = generar_resumen_eda(df_original)

    # Selecciona únicamente las columnas numéricas para calcular correlaciones
    columnas_numericas = df_original.select_dtypes(include=["int64", "float64"])

    # Calcula la correlación de cada variable numérica con Total Interactions
    correlaciones = (
        columnas_numericas
        .corr()["Total Interactions"]
        .drop(labels=["Total Interactions"], errors="ignore")
        .sort_values(ascending=False)
        .reset_index()
    )

    # Renombra las columnas del dataframe de correlaciones
    correlaciones.columns = ["Variable", "Correlacion"]

    # Traduce los valores categóricos para que los gráficos se visualicen en español
    df = traducir_valores_dashboard(df_original)

    # Gráfico del impacto promedio según el tipo de publicación
    grafico_tipos = px.bar(
        df.groupby("Type")["Total Interactions"].mean().reset_index(),
        x="Type",
        y="Total Interactions",
        title="Impacto promedio según el tipo de publicación",
        labels={
            "Type": "Tipo de publicación",
            "Total Interactions": "Interacciones promedio"
        }
    )

    # Gráfico comparativo entre publicaciones pagadas y orgánicas
    grafico_paid = px.bar(
        df.groupby("Paid")["Total Interactions"].mean().reset_index(),
        x="Paid",
        y="Total Interactions",
        title="Impacto promedio de publicaciones pagadas y orgánicas",
        labels={
            "Paid": "Tipo de publicación",
            "Total Interactions": "Interacciones promedio"
        }
    )

    # Agrupa las publicaciones por hora y calcula el promedio de interacciones
    horas = (
        df_original
        .groupby("Post Hour")["Total Interactions"]
        .mean()
        .reset_index()
    )

    # Formatea la hora en formato HH:00 para una mejor visualización
    horas["Hora"] = horas["Post Hour"].apply(lambda x: f"{int(x):02d}:00")

    # Gráfico del impacto promedio según la hora de publicación
    grafico_hora = px.bar(
        horas,
        x="Hora",
        y="Total Interactions",
        title="Impacto promedio según la hora de publicación",
        labels={
            "Hora": "Hora del día",
            "Total Interactions": "Interacciones promedio"
        }
    )

    # Define el orden correcto de los días para que el gráfico no aparezca desordenado
    orden_dias = [
        "Lunes",
        "Martes",
        "Miércoles",
        "Jueves",
        "Viernes",
        "Sábado",
        "Domingo"
    ]

    # Gráfico del impacto promedio por día de publicación
    grafico_dia = px.bar(
        df.groupby("Post Weekday")["Total Interactions"]
        .mean()
        .reindex(orden_dias)
        .reset_index(),
        x="Post Weekday",
        y="Total Interactions",
        title="Impacto promedio por día de publicación",
        labels={
            "Post Weekday": "Día",
            "Total Interactions": "Interacciones promedio"
        }
    )

    # Gráfico de las 10 variables con mayor correlación respecto a las interacciones
    grafico_correlacion = px.bar(
        correlaciones.head(10),
        x="Variable",
        y="Correlacion",
        title="Factores con mayor influencia en las interacciones",
        labels={
            "Variable": "Variable",
            "Correlacion": "Correlación"
        }
    )

    # Retorna el resumen, las correlaciones y los gráficos convertidos a HTML
    return {
        "resumen": resumen,
        "correlaciones": correlaciones,
        "grafico_tipos_html": pio.to_html(grafico_tipos, full_html=False),
        "grafico_paid_html": pio.to_html(grafico_paid, full_html=False),
        "grafico_hora_html": pio.to_html(grafico_hora, full_html=False),
        "grafico_dia_html": pio.to_html(grafico_dia, full_html=False),
        "grafico_correlacion_html": pio.to_html(grafico_correlacion, full_html=False),
    }


# Permite ejecutar este archivo directamente para probar la fase de exploración
if __name__ == "__main__":
    # Ejecuta la generación de resultados del EDA
    resultados = generar_graficos_eda()

    # Imprime el encabezado de la fase
    print("\nFASE 2 - EXPLORACIÓN DE DATOS")
    print("=" * 60)

    # Imprime el resumen general del dataset
    print("\nResumen general:")
    for clave, valor in resultados["resumen"].items():
        print(f"{clave}: {valor}")

    # Imprime las principales correlaciones con Total Interactions
    print("\nCorrelaciones principales con Total Interactions:")
    print(resultados["correlaciones"].head(10))