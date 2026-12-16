# App de retención de clientes

La app usa los tres modelos del notebook del ACA y las predicciones que generaron sobre el conjunto de prueba.

## 1. Exportar los datos de la app desde Colab

Agrega una celda después del paso 6 del notebook y ejecútala con Drive conectado.

```python
from importlib.metadata import version

import joblib
import pandas as pd
import sklearn

categorias = {
    columna: sorted(X_train[columna].dropna().unique().tolist())
    for columna in X_train.select_dtypes(exclude="number").columns
}

# Elige un registro de entrenamiento que tenga completas las entradas.
perfil_base = X_train.dropna().iloc[0].to_dict()

# Conserva la etiqueta y los puntajes de prueba sin identificadores de clientes.
prueba = pd.DataFrame({"abandono": y_test.to_numpy()})
for nombre, modelo in modelos_entrenados.items():
    prueba[nombre] = modelo.predict_proba(X_test)[:, 1]

salida = carpeta / "resultados"
salida.mkdir(exist_ok=True)

joblib.dump(
    {
        "modelos": modelos_entrenados,
        "modelo_seleccionado": modelo_seleccionado,
        "columnas": X_train.columns.tolist(),
        "categorias": categorias,
        "perfil_base": perfil_base,
        "prueba": prueba,
        "version_sklearn": sklearn.__version__,
    },
    salida / "datos_app_telco.joblib",
)

dependencias = [
    f"{paquete}=={version(paquete)}"
    for paquete in ("scikit-learn", "pandas", "numpy", "scipy", "joblib")
]
(salida / "requirements.txt").write_text(
    "streamlit>=1.57\n" + "\n".join(dependencias) + "\n",
    encoding="utf-8",
)

print("Archivos para la app guardados en", salida)
```

## 2. Ejecutar la app

1. Descarga desde Drive `datos_app_telco.joblib` y `requirements.txt`.
2. Junto a `app.py`, crea la carpeta `resultados` y guarda allí `datos_app_telco.joblib`. Coloca `requirements.txt` al lado de `app.py`.
3. Abre una terminal en esta carpeta. Usa la misma versión de Python que tienes en Colab. Puedes consultarla ejecutando `import sys; print(sys.version)` en el notebook.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 3. Probar las tres vistas

1. En **Simular un cliente**, ingresa un perfil y pulsa **Estimar riesgo**. La app muestra los puntajes de los tres modelos.
2. En **Comparar escenarios**, usa el perfil simulado como escenario A. Cambia el contrato a **Un año** en el escenario B y revisa la diferencia en puntos porcentuales. El cambio simulado describe la respuesta del modelo.
3. En **Ajustar umbral**, elige un modelo y compara, por ejemplo, 50 % y 35 %. Al reducir el umbral, el número de clientes marcados para contacto aumenta o se mantiene. Revisa cuántos abandonos adicionales detectas y cuántas falsas alarmas se generan.
