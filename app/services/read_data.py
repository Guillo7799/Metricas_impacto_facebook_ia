# Importa la función que permite descargar datasets desde el repositorio UCI Machine Learning Repository
from ucimlrepo import fetch_ucirepo

# Descarga el dataset Facebook Metrics utilizando su identificador en UCI
facebook_metrics = fetch_ucirepo(id=368)

# Obtiene las variables independientes (features) del dataset
X = facebook_metrics.data.features

# Obtiene la variable o variables objetivo (targets) del dataset
y = facebook_metrics.data.targets