# Importa la función para dividir el dataset en entrenamiento y prueba
from sklearn.model_selection import train_test_split

# Importa las funciones de carga y limpieza del dataset
from app.services.preparacion import cargar_dataset, limpiar_dataset


def preparar_datos_modelo():
    # Carga el dataset original
    df = cargar_dataset()

    # Aplica el proceso de limpieza de datos
    df = limpiar_dataset(df)

    # Define la variable objetivo que el modelo deberá predecir
    variable_objetivo = "Total Interactions"

    # Lista de columnas que no serán utilizadas como variables predictoras
    columnas_excluir = [
        "Total Interactions",
        "like",
        "comment",
        "share"
    ]

    # Separa las variables independientes (X)
    X = df.drop(columns=columnas_excluir)

    # Separa la variable objetivo (y)
    y = df[variable_objetivo]

    # Crea una copia del conjunto de datos para evitar modificar el original
    X = X.copy()

    # Elimina columnas adicionales si fuera necesario
    # Actualmente no se elimina ninguna, pero se deja preparado para futuras modificaciones
    X = X.drop(columns=[], errors="ignore")

    # Convierte las variables categóricas numéricas al tipo entero
    X = X.astype({
        "Category": "int64",
        "Post Month": "int64",
        "Post Weekday": "int64",
        "Post Hour": "int64",
        "Paid": "int64"
    })

    # Reemplaza valores faltantes con cero
    X = X.fillna(0)

    # Convierte la variable categórica "Type" en variables binarias (One-Hot Encoding)
    X = X.join(
        X["Type"]
        .str.get_dummies()
        .add_prefix("Type_")
    )

    # Elimina la columna original ya que fue reemplazada por las variables binarias
    X = X.drop(columns=["Type"])

    # Divide el dataset en datos de entrenamiento (70%) y prueba (30%)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42
    )

    # Retorna los conjuntos de entrenamiento, prueba y la lista de variables finales
    return X_train, X_test, y_train, y_test, X.columns.tolist()


# Permite ejecutar este archivo de forma independiente para verificar el preprocesamiento
if __name__ == "__main__":
    # Ejecuta la preparación de los datos para el modelo
    X_train, X_test, y_train, y_test, columnas = preparar_datos_modelo()

    # Imprime el encabezado de la fase correspondiente
    print("\nFASE 3 - FEATURE ENGINEERING")
    print("=" * 60)

    # Muestra las dimensiones de los conjuntos de entrenamiento y prueba
    print("X_train:", X_train.shape)
    print("X_test :", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test :", y_test.shape)

    # Imprime la lista de variables finales utilizadas por el modelo
    print("\nColumnas finales del modelo:")
    for columna in columnas:
        print("-", columna)