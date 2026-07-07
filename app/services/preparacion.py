# Permite trabajar con rutas de archivos de forma independiente del sistema operativo
from pathlib import Path

# Importa la librería para manipulación de datos
import pandas as pd


def cargar_dataset():
    # Construye la ruta absoluta hacia el archivo del dataset
    ruta = Path(__file__).resolve().parents[2] / "data" / "dataset_Facebook.csv"

    # Verifica que el archivo exista antes de intentar cargarlo
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {ruta}")

    # Lee el archivo CSV utilizando punto y coma como separador y codificación Latin-1
    df = pd.read_csv(
        ruta,
        sep=";",
        encoding="latin-1"
    )

    # Retorna el dataset cargado
    return df


def limpiar_dataset(df):

    # Informa el inicio del proceso de limpieza
    print("\nIniciando limpieza de datos...")

    # Guarda la cantidad inicial de registros
    registros_originales = len(df)

    # Elimina los registros que contienen valores nulos
    df = df.dropna()

    # Obtiene la cantidad de registros después de la limpieza
    registros_finales = len(df)

    # Muestra un resumen del proceso realizado
    print(f"Registros originales : {registros_originales}")
    print(f"Registros eliminados : {registros_originales - registros_finales}")
    print(f"Registros finales    : {registros_finales}")

    # Retorna el dataset limpio
    return df


def ejecutar_preparacion():

    # Carga el dataset original
    df = cargar_dataset()

    # Aplica el proceso de limpieza
    df = limpiar_dataset(df)

    # Muestra las dimensiones del dataset
    print("\n" + "=" * 60)
    print("DIMENSIONES")
    print("=" * 60)
    print(df.shape)

    # Muestra el nombre de todas las columnas disponibles
    print("\nCOLUMNAS")
    print("=" * 60)
    print(df.columns.tolist())

    # Muestra el tipo de dato de cada columna
    print("\nTIPOS")
    print("=" * 60)
    print(df.dtypes)

    # Verifica la existencia de valores nulos
    print("\nVALORES NULOS")
    print("=" * 60)
    print(df.isnull().sum())

    # Presenta estadísticas descriptivas de las variables numéricas
    print("\nESTADÍSTICAS")
    print("=" * 60)
    print(df.describe())

    # Muestra la cantidad de publicaciones por tipo de contenido
    print("\nTIPOS DE PUBLICACIÓN")
    print("=" * 60)
    print(df["Type"].value_counts())

    # Muestra la cantidad de publicaciones pagadas y orgánicas
    print("\nPUBLICACIONES PAGADAS")
    print("=" * 60)
    print(df["Paid"].value_counts())

    # Presenta una vista previa de los primeros registros del dataset
    print("\nPRIMERAS FILAS")
    print("=" * 60)
    print(df.head())

    # Retorna el dataset preparado
    return df


# Permite ejecutar este archivo directamente para validar el proceso de preparación
if __name__ == "__main__":
    try:
        # Ejecuta el proceso completo de carga y limpieza
        ejecutar_preparacion()

    except Exception as e:
        # Captura e imprime cualquier error producido durante la ejecución
        print("\nERROR DETECTADO:")
        print(type(e).__name__)
        print(e)