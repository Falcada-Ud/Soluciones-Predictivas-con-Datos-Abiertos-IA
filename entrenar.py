"""Entrena y evalúa un clasificador de dictámenes agrícolas.

Uso: python entrenar.py
Entrada: solicitudes_agricolas.csv
Salida: modelo_agricola.pkl
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE = Path(__file__).resolve().parent
CSV_PATH = BASE / "solicitudes_agricolas.csv"
MODEL_PATH = BASE / "modelo_agricola.pkl"
FEATURES = ["municipio", "localidad", "variedad", "superficie_ha"]
TARGET = "dictamen"
CATEGORICAL = ["municipio", "localidad", "variedad"]
NUMERIC = ["superficie_ha"]


def main():
    df = pd.read_csv(CSV_PATH)
    required = FEATURES + [TARGET]
    missing_columns = sorted(set(required) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Faltan columnas requeridas: {missing_columns}")

    # No se usan nombres, folios, montos dictaminados ni fechas posteriores:
    # contienen datos personales o información que puede revelar el resultado.
    data = df[required].copy()
    data["superficie_ha"] = pd.to_numeric(data["superficie_ha"], errors="coerce")
    data = data.dropna(subset=required)
    if data[TARGET].nunique() < 2:
        raise ValueError("El objetivo debe contener al menos dos clases.")
    counts = data[TARGET].value_counts()
    if counts.min() < 2:
        raise ValueError("Cada clase necesita al menos dos registros para separar entrenamiento y evaluación.")

    X, y = data[FEATURES], data[TARGET].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    prep = ColumnTransformer(
        [
            ("categoricas", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("numerica", "passthrough", NUMERIC),
        ]
    )
    model = Pipeline(
        [
            ("preparacion", prep),
            (
                "clasificador",
                RandomForestClassifier(
                    n_estimators=400,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    # Ajusta el umbral solo con predicciones out-of-fold del conjunto de entrenamiento.
    # Así el conjunto de prueba permanece separado para la evaluación final.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    oof_probabilities = cross_val_predict(
        model, X_train, y_train, cv=cv, method="predict_proba"
    )
    labels = sorted(y.unique())
    positive_label = "Positivo"
    positive_index = labels.index(positive_label)
    thresholds = [round(float(t), 2) for t in np.arange(0.20, 0.81, 0.05)]
    threshold_scores = []
    for threshold in thresholds:
        oof_prediction = [
            positive_label if probability >= threshold else next(label for label in labels if label != positive_label)
            for probability in oof_probabilities[:, positive_index]
        ]
        threshold_scores.append(
            (threshold, accuracy_score(y_train, oof_prediction), balanced_accuracy_score(y_train, oof_prediction))
        )
    eligible = [score for score in threshold_scores if score[1] >= 0.80]
    if eligible:
        decision_threshold, oof_accuracy, oof_balanced_accuracy = max(
            eligible, key=lambda score: (score[2], score[1], -abs(score[0] - 0.5))
        )
    else:
        decision_threshold, oof_accuracy, oof_balanced_accuracy = max(
            threshold_scores, key=lambda score: (score[1], score[2])
        )

    model.fit(X_train, y_train)
    test_probabilities = model.predict_proba(X_test)[:, positive_index]
    negative_label = next(label for label in labels if label != positive_label)
    predicted = [
        positive_label if probability >= decision_threshold else negative_label
        for probability in test_probabilities
    ]

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_accuracy = accuracy_score(y_test, baseline.predict(X_test))
    metrics = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
        "baseline_accuracy": float(baseline_accuracy),
        "report": classification_report(y_test, predicted, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=labels).tolist(),
        "labels": labels,
        "positive_label": positive_label,
        "decision_threshold": decision_threshold,
        "oof_accuracy": float(oof_accuracy),
        "oof_balanced_accuracy": float(oof_balanced_accuracy),
        "test_size": int(len(y_test)),
        "rows_used": int(len(data)),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
    }

    # Reentrena con todos los registros una vez terminada la evaluación separada.
    model.fit(X, y)
    joblib.dump({"model": model, "features": FEATURES, "target": TARGET, "metrics": metrics}, MODEL_PATH)

    print(f"Registros utilizables: {len(data)} (de {len(df)})")
    print(f"Variables de entrada: {', '.join(FEATURES)}")
    print(f"Objetivo: {TARGET}")
    print(f"Umbral elegido solo con validación cruzada de entrenamiento: {decision_threshold:.2f}")
    print(f"Accuracy out-of-fold de entrenamiento: {oof_accuracy:.1%}")
    print(f"Accuracy en prueba separada: {metrics['accuracy']:.1%}")
    print(f"Accuracy de referencia (clase mayoritaria): {baseline_accuracy:.1%}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.1%}")
    print(classification_report(y_test, predicted, zero_division=0))
    if metrics["accuracy"] < 0.80:
        print("AVISO: el accuracy no alcanza el 80% solicitado.")
    if metrics["accuracy"] <= baseline_accuracy + 0.02:
        print("AVISO: el modelo apenas supera la referencia mayoritaria; no presentes el accuracy solo.")
    print(f"Modelo y métricas guardados en {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
