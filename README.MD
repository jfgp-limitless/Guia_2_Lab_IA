# Monitoreo de Deslizamientos de Tierra con SVM (SVR + SVC)

Práctica de Machine Learning que utiliza **Máquinas de Vectores de Soporte (SVM)** para analizar datos de sensores de monitoreo de deslizamientos de tierra (*landslide monitoring*), aplicando dos enfoques complementarios:

- **Regresión (SVR):** predice el valor continuo de humedad del suelo a 60 cm de profundidad (`Soil60cm`).
- **Clasificación (SVC):** predice un nivel de riesgo categórico (`Baja` / `Media` / `Alta`) derivado estadísticamente de `Soil60cm`.

El análisis se ejecuta de forma independiente para dos nodos de sensores (`Node1` y `Node2`).

---

## 📋 Descripción del dataset

El script espera un archivo Excel llamado:

```
Raw_Sensor_Data_Landslide_Monitoring.xlsx
```

ubicado en la **misma carpeta** que el script, con dos hojas: `Node1` y `Node2`. Cada hoja debe contener, como mínimo, las columnas:

| Columna | Descripción |
|---|---|
| `Date` | Fecha del registro (Excel o texto) |
| `Name` | Identificador del registro/nodo |
| `Rotation X/Y/Z` | Rotación del sensor en los tres ejes |
| `Acceleration X/Y/Z` | Aceleración del sensor en los tres ejes |
| `Raindrop` | Sensor de lluvia |
| `Vibration` | Sensor de vibración |
| `Soil20cm` | Humedad del suelo a 20 cm |
| `Soil40cm` | Humedad del suelo a 40 cm |
| `Soil60cm` | Humedad del suelo a 60 cm (**variable objetivo**) |
| `Temperature` | Temperatura |
| `Humidity` | Humedad ambiental |

---

## ⚙️ ¿Qué hace el script?

### 1. Carga y limpieza de datos (`cargar_nodo`)
- Elimina columnas vacías y normaliza nombres de columnas.
- Convierte `Date` desde formato numérico de Excel o texto a `datetime`.
- Convierte todas las variables numéricas y reemplaza valores infinitos por `NaN`.
- Elimina filas sin valor válido en el target (`Soil60cm`); los faltantes en los predictores se imputan luego con la **mediana** dentro del pipeline.
- Calcula y muestra la autocorrelación *lag-1* del target como advertencia sobre la dependencia temporal de los datos.

### 2. Regresión con SVR (`ejecutar_regresion`)
- Split entrenamiento/prueba (80/20).
- Búsqueda de hiperparámetros con `GridSearchCV` (validación cruzada de 3 folds) para los kernels **lineal** y **RBF**, usando una muestra de hasta 5000 filas del set de entrenamiento para acelerar el proceso.
- Entrena el mejor modelo de cada kernel sobre todo el set de entrenamiento y evalúa con:
  - MAE (Error Absoluto Medio)
  - RMSE (Raíz del Error Cuadrático Medio)
  - R² (Coeficiente de determinación)
- Genera gráficos:
  - Valores reales vs. predichos del mejor kernel.
  - Comparación de errores (MAE/RMSE) entre kernels.
- Exporta métricas a `metricas_regresion.csv`.

### 3. Clasificación con SVC (`ejecutar_clasificacion`)
- Deriva 3 clases (`Baja`, `Media`, `Alta`) a partir de los **terciles** (percentiles 33 y 67) de `Soil60cm`.
- **Importante:** `Soil60cm` no se usa como predictor del SVC (se evita fuga de información/*data leakage*).
- Split estratificado 80/20.
- Entrena SVC con kernels **lineal** y **RBF** (`class_weight="balanced"`).
- Evalúa con Accuracy, Precisión, Recall y F1 (todas macro-promediadas).
- Genera gráficos:
  - Matriz de confusión del mejor kernel.
  - Histograma de `Soil60cm` con las líneas de corte de los terciles.
- Exporta métricas a `metricas_clasificacion.csv` y el reporte detallado a `reporte_clasificacion.csv`.

### 4. Resumen final
Al finalizar, el script consolida los resultados de ambos nodos en:
- `resumen_regresion_todos_los_nodos.csv`
- `resumen_clasificacion_todos_los_nodos.csv`

---

## 📁 Estructura de resultados

```
resultados_msv/
├── Node1/
│   ├── metricas_regresion.csv
│   ├── svr_real_vs_predicho.png
│   ├── svr_comparacion_kernels.png
│   ├── metricas_clasificacion.csv
│   ├── reporte_clasificacion.csv
│   ├── svc_matriz_confusion.png
│   └── svc_terciles_soil60cm.png
├── Node2/
│   └── ... (misma estructura)
├── resumen_regresion_todos_los_nodos.csv
└── resumen_clasificacion_todos_los_nodos.csv
```

---

## 🚀 Instalación y uso

### Requisitos
- Python 3.9+

### Instalar dependencias

```bash
pip install pandas numpy matplotlib scikit-learn openpyxl
```

### Ejecutar

1. Coloca el script y el archivo `Raw_Sensor_Data_Landslide_Monitoring.xlsx` en la misma carpeta.
2. Ejecuta:

```bash
python nombre_del_script.py
```

3. Revisa la carpeta `resultados_msv/` generada con las métricas y gráficos.

---

## ⚠️ Notas importantes

- Las clases **Baja / Media / Alta** son **clases derivadas estadísticamente** de `Soil60cm` mediante terciles (percentiles 33 y 67 de los datos disponibles). **No representan una escala clínica ni geotécnica validada de riesgo de deslizamiento.**
- Una autocorrelación alta en `Soil60cm` indica dependencia temporal entre observaciones; un split aleatorio (como el usado aquí) puede producir métricas más optimistas que un split temporal (*train/test* por fechas). Si el objetivo es una evaluación más realista para series de tiempo, se recomienda considerar una validación basada en el tiempo.
- La búsqueda de hiperparámetros del SVR se realiza sobre una muestra de hasta 5000 filas del set de entrenamiento por motivos de rendimiento; esto puede afectar ligeramente los hiperparámetros óptimos encontrados en datasets muy grandes.

---

## 🛠️ Tecnologías utilizadas

- [pandas](https://pandas.pydata.org/) / [numpy](https://numpy.org/) — manipulación de datos
- [scikit-learn](https://scikit-learn.org/) — pipelines, SVR, SVC, GridSearchCV, métricas
- [matplotlib](https://matplotlib.org/) — visualización de resultados
- [openpyxl](https://openpyxl.readthedocs.io/) — lectura de archivos `.xlsx`

---

## 📄 Licencia

Este proyecto se distribuye con fines académicos/educativos. Ajusta esta sección según la licencia que desees aplicar (MIT, GPL, etc.).