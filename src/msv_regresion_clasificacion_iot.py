from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR, SVC


warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# CONFIGURACIÓN
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "Raw_Sensor_Data_Landslide_Monitoring.xlsx"
RESULTS_DIR = BASE_DIR / "resultados_msv"

NODES = ["Node1", "Node2"]
TARGET = "Soil60cm"

FEATURES = [
    "Rotation X",
    "Rotation Y",
    "Rotation Z",
    "Acceleration X",
    "Acceleration Y",
    "Acceleration Z",
    "Raindrop",
    "Vibration",
    "Soil20cm",
    "Soil40cm",
    "Temperature",
    "Humidity",
]

CLASS_LABELS = ["Baja", "Media", "Alta"]

TEST_SIZE = 0.20
RANDOM_STATE = 42

# La búsqueda de hiperparámetros del SVR se realiza sobre una muestra
# del conjunto de entrenamiento para que la práctica no tarde demasiado.
MAX_SAMPLES_GRIDSEARCH = 5000
CV_FOLDS = 3


# ============================================================
# UTILIDADES
# ============================================================

def convertir_fecha(serie):
    """Convierte fechas de Excel o texto a datetime."""
    numerica = pd.to_numeric(serie, errors="coerce")

    if numerica.notna().mean() > 0.80 and numerica.dropna().median() > 10000:
        return pd.to_datetime(
            numerica,
            unit="D",
            origin="1899-12-30",
            errors="coerce",
        )

    return pd.to_datetime(serie, errors="coerce")


def cargar_nodo(nombre_nodo):
    """Carga y limpia una hoja Node1 o Node2 del archivo Excel."""
    df = pd.read_excel(DATASET_PATH, sheet_name=nombre_nodo)

    # El archivo contiene columnas vacías con formato; se eliminan.
    df = df.dropna(axis=1, how="all")
    df.columns = [str(col).strip() for col in df.columns]

    columnas_requeridas = ["Date", "Name"] + FEATURES + [TARGET]
    faltantes = [col for col in columnas_requeridas if col not in df.columns]

    if faltantes:
        raise ValueError(
            f"En {nombre_nodo} faltan columnas requeridas: {faltantes}"
        )

    df["Date"] = convertir_fecha(df["Date"])

    columnas_numericas = FEATURES + [TARGET]
    for col in columnas_numericas:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[columnas_numericas] = df[columnas_numericas].replace(
        [np.inf, -np.inf], np.nan
    )

    filas_originales = len(df)

    # El target no se imputa: una fila sin Soil60cm no sirve para entrenar/evaluar.
    df = df.dropna(subset=[TARGET]).copy()

    # Los faltantes en predictores sí serán tratados con mediana dentro del pipeline.
    df = df.sort_values("Date", na_position="last").reset_index(drop=True)

    print("\n" + "=" * 72)
    print(f"{nombre_nodo} - PREPARACIÓN DEL DATASET")
    print("=" * 72)
    print(f"Filas leídas:                 {filas_originales}")
    print(f"Filas con {TARGET} válido:      {len(df)}")
    print(f"Filas eliminadas por target: {filas_originales - len(df)}")
    print("\nValores faltantes en predictores:")
    faltantes_pred = df[FEATURES].isna().sum()
    print(faltantes_pred[faltantes_pred > 0].to_string() if (faltantes_pred > 0).any()
          else "No hay faltantes en predictores después de filtrar el target.")

    print("\nResumen de Soil60cm:")
    print(df[TARGET].describe().to_string())

    autocorr = df[TARGET].autocorr(lag=1)
    print(f"\nAutocorrelación lag-1 de Soil60cm: {autocorr:.4f}")
    print(
        "Nota: una autocorrelación alta indica dependencia temporal; "
        "por eso un split aleatorio puede dar resultados más optimistas."
    )

    return df


def crear_pipeline_svr(kernel):
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel=kernel)),
        ]
    )


def crear_pipeline_svc(kernel):
    parametros = {
        "kernel": kernel,
        "C": 1.0,
        "class_weight": "balanced",
    }

    if kernel == "rbf":
        parametros["gamma"] = "scale"

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("svc", SVC(**parametros)),
        ]
    )


def muestra_gridsearch(X, y):
    if len(X) <= MAX_SAMPLES_GRIDSEARCH:
        return X, y

    rng = np.random.default_rng(RANDOM_STATE)
    indices = rng.choice(
        len(X),
        size=MAX_SAMPLES_GRIDSEARCH,
        replace=False,
    )

    return X.iloc[indices], y.iloc[indices]


# ============================================================
# REGRESIÓN SVR
# ============================================================

def ejecutar_regresion(df, nombre_nodo, carpeta_nodo):
    print("\n" + "-" * 72)
    print(f"{nombre_nodo} - REGRESIÓN SVR")
    print("-" * 72)

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    X_search, y_search = muestra_gridsearch(X_train, y_train)

    grids = {
        "linear": {
            "svr__C": [1, 10],
            "svr__epsilon": [0.1, 1.0],
        },
        "rbf": {
            "svr__C": [10, 100],
            "svr__epsilon": [0.1, 1.0],
            "svr__gamma": ["scale", 0.1],
        },
    }

    resultados = []
    modelos = {}

    for kernel, param_grid in grids.items():
        print(f"\nBuscando hiperparámetros para kernel {kernel.upper()}...")

        pipeline = crear_pipeline_svr(kernel)

        busqueda = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="neg_mean_absolute_error",
            cv=CV_FOLDS,
            n_jobs=-1,
        )

        busqueda.fit(X_search, y_search)

        mejor_modelo = clone(busqueda.best_estimator_)
        mejor_modelo.fit(X_train, y_train)

        pred = mejor_modelo.predict(X_test)

        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)

        modelos[kernel] = {
            "modelo": mejor_modelo,
            "pred": pred,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "params": busqueda.best_params_,
        }

        resultados.append(
            {
                "Nodo": nombre_nodo,
                "Kernel": kernel,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
                "Mejores_parametros": str(busqueda.best_params_),
            }
        )

        print(f"Mejores parámetros: {busqueda.best_params_}")
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R²:   {r2:.4f}")

    resultados_df = pd.DataFrame(resultados)
    resultados_df.to_csv(
        carpeta_nodo / "metricas_regresion.csv",
        index=False,
        encoding="utf-8-sig",
    )

    mejor_kernel = resultados_df.loc[
        resultados_df["RMSE"].idxmin(), "Kernel"
    ]
    mejor = modelos[mejor_kernel]

    print(f"\nMejor SVR para {nombre_nodo}: kernel {mejor_kernel.upper()}")

    # Gráfica real vs predicho
    plt.figure(figsize=(8, 6))

    max_puntos = min(5000, len(y_test))
    rng = np.random.default_rng(RANDOM_STATE)
    indices = (
        rng.choice(len(y_test), max_puntos, replace=False)
        if len(y_test) > max_puntos
        else np.arange(len(y_test))
    )

    y_plot = y_test.iloc[indices].to_numpy()
    pred_plot = mejor["pred"][indices]

    plt.scatter(y_plot, pred_plot, alpha=0.45, s=18)

    minimo = min(y_plot.min(), pred_plot.min())
    maximo = max(y_plot.max(), pred_plot.max())
    plt.plot([minimo, maximo], [minimo, maximo], "--", linewidth=1.5)

    plt.xlabel("Soil60cm real (%)")
    plt.ylabel("Soil60cm predicho (%)")
    plt.title(
        f"{nombre_nodo} - SVR {mejor_kernel.upper()}\n"
        f"MAE={mejor['mae']:.3f} | RMSE={mejor['rmse']:.3f} | R²={mejor['r2']:.3f}"
    )
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(carpeta_nodo / "svr_real_vs_predicho.png", dpi=180)
    plt.close()

    # Comparación de kernels
    plt.figure(figsize=(7, 5))
    x = np.arange(len(resultados_df))
    ancho = 0.35

    plt.bar(
        x - ancho / 2,
        resultados_df["MAE"],
        width=ancho,
        label="MAE",
    )
    plt.bar(
        x + ancho / 2,
        resultados_df["RMSE"],
        width=ancho,
        label="RMSE",
    )

    plt.xticks(x, resultados_df["Kernel"].str.upper())
    plt.ylabel("Error (%)")
    plt.title(f"{nombre_nodo} - Comparación de kernels SVR")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(carpeta_nodo / "svr_comparacion_kernels.png", dpi=180)
    plt.close()

    return resultados_df


# ============================================================
# CLASIFICACIÓN SVC
# ============================================================

def derivar_clases_por_terciles(df):
    """
    Deriva clases Baja/Media/Alta a partir de los cuantiles 1/3 y 2/3
    de Soil60cm.

    Soil60cm NO se usa como predictor del SVC para evitar fuga de información.
    """
    q1 = df[TARGET].quantile(1 / 3)
    q2 = df[TARGET].quantile(2 / 3)

    if q1 >= q2:
        raise ValueError(
            "Los cuantiles 1/3 y 2/3 coinciden. "
            "No es posible construir tres clases distintas con estos datos."
        )

    clases = pd.Series(
        np.select(
            [
                df[TARGET] <= q1,
                (df[TARGET] > q1) & (df[TARGET] <= q2),
            ],
            [
                "Baja",
                "Media",
            ],
            default="Alta",
        ),
        index=df.index,
        name="Clase",
    )

    return clases, q1, q2


def ejecutar_clasificacion(df, nombre_nodo, carpeta_nodo):
    print("\n" + "-" * 72)
    print(f"{nombre_nodo} - CLASIFICACIÓN SVC")
    print("-" * 72)

    y_clase, q1, q2 = derivar_clases_por_terciles(df)
    X = df[FEATURES].copy()

    print(
        f"Terciles de Soil60cm: q33={q1:.3f}% | q67={q2:.3f}%"
    )
    print("Definición de clases:")
    print(f"  Baja : Soil60cm <= {q1:.3f}%")
    print(f"  Media: {q1:.3f}% < Soil60cm <= {q2:.3f}%")
    print(f"  Alta : Soil60cm > {q2:.3f}%")
    print("\nDistribución de clases:")
    print(y_clase.value_counts().reindex(CLASS_LABELS).to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_clase,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_clase,
    )

    configuraciones = {
        "linear": crear_pipeline_svc("linear"),
        "rbf": crear_pipeline_svc("rbf"),
    }

    resultados = []
    modelos = {}

    for kernel, modelo in configuraciones.items():
        print(f"\nEntrenando SVC con kernel {kernel.upper()}...")

        modelo.fit(X_train, y_train)
        pred = modelo.predict(X_test)

        accuracy = accuracy_score(y_test, pred)
        precision = precision_score(
            y_test,
            pred,
            labels=CLASS_LABELS,
            average="macro",
            zero_division=0,
        )
        recall = recall_score(
            y_test,
            pred,
            labels=CLASS_LABELS,
            average="macro",
            zero_division=0,
        )
        f1 = f1_score(
            y_test,
            pred,
            labels=CLASS_LABELS,
            average="macro",
            zero_division=0,
        )

        modelos[kernel] = {
            "modelo": modelo,
            "pred": pred,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

        resultados.append(
            {
                "Nodo": nombre_nodo,
                "Kernel": kernel,
                "Accuracy": accuracy,
                "Precision_macro": precision,
                "Recall_macro": recall,
                "F1_macro": f1,
                "Q33_Soil60cm": q1,
                "Q67_Soil60cm": q2,
            }
        )

        print(f"Accuracy:        {accuracy:.4f}")
        print(f"Precision macro: {precision:.4f}")
        print(f"Recall macro:    {recall:.4f}")
        print(f"F1 macro:        {f1:.4f}")

    resultados_df = pd.DataFrame(resultados)
    resultados_df.to_csv(
        carpeta_nodo / "metricas_clasificacion.csv",
        index=False,
        encoding="utf-8-sig",
    )

    mejor_kernel = resultados_df.loc[
        resultados_df["F1_macro"].idxmax(), "Kernel"
    ]
    mejor = modelos[mejor_kernel]

    print(f"\nMejor SVC para {nombre_nodo}: kernel {mejor_kernel.upper()}")

    reporte = classification_report(
        y_test,
        mejor["pred"],
        labels=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(reporte).transpose().to_csv(
        carpeta_nodo / "reporte_clasificacion.csv",
        encoding="utf-8-sig",
    )

    # Matriz de confusión
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        mejor["pred"],
        labels=CLASS_LABELS,
        cmap="Blues",
        values_format="d",
        ax=ax,
    )
    ax.set_title(
        f"{nombre_nodo} - SVC {mejor_kernel.upper()}\n"
        f"F1 macro={mejor['f1']:.3f}"
    )
    plt.tight_layout()
    plt.savefig(carpeta_nodo / "svc_matriz_confusion.png", dpi=180)
    plt.close()

    # Distribución de clases y límites de terciles
    plt.figure(figsize=(8, 5))
    plt.hist(df[TARGET], bins=25, alpha=0.75)
    plt.axvline(q1, linestyle="--", linewidth=1.8, label=f"q33 = {q1:.2f}")
    plt.axvline(q2, linestyle="--", linewidth=1.8, label=f"q67 = {q2:.2f}")
    plt.xlabel("Soil60cm (%)")
    plt.ylabel("Número de muestras")
    plt.title(f"{nombre_nodo} - Terciles usados para las clases")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(carpeta_nodo / "svc_terciles_soil60cm.png", dpi=180)
    plt.close()

    return resultados_df


# ============================================================
# EJECUCIÓN POR NODO
# ============================================================

def procesar_nodo(nombre_nodo):
    carpeta_nodo = RESULTS_DIR / nombre_nodo
    carpeta_nodo.mkdir(parents=True, exist_ok=True)

    df = cargar_nodo(nombre_nodo)

    resultados_regresion = ejecutar_regresion(
        df,
        nombre_nodo,
        carpeta_nodo,
    )

    resultados_clasificacion = ejecutar_clasificacion(
        df,
        nombre_nodo,
        carpeta_nodo,
    )

    return resultados_regresion, resultados_clasificacion


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "\nNo se encontró el dataset.\n"
            f"Ubicación esperada: {DATASET_PATH}\n"
            "Coloca este script en la misma carpeta que "
            "'Raw_Sensor_Data_Landslide_Monitoring.xlsx'."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    resumen_regresion = []
    resumen_clasificacion = []

    for nodo in NODES:
        reg, clas = procesar_nodo(nodo)
        resumen_regresion.append(reg)
        resumen_clasificacion.append(clas)

    pd.concat(
        resumen_regresion,
        ignore_index=True,
    ).to_csv(
        RESULTS_DIR / "resumen_regresion_todos_los_nodos.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.concat(
        resumen_clasificacion,
        ignore_index=True,
    ).to_csv(
        RESULTS_DIR / "resumen_clasificacion_todos_los_nodos.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 72)
    print("PRÁCTICA FINALIZADA")
    print("=" * 72)
    print(f"Resultados guardados en:\n{RESULTS_DIR}")
    print(
        "\nImportante: las clases Baja/Media/Alta son clases derivadas "
        "estadísticamente de Soil60cm mediante terciles. No deben "
        "interpretarse como una escala clínica/geotécnica validada de riesgo."
    )


if __name__ == "__main__":
    main()
