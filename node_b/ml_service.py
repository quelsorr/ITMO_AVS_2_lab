from __future__ import annotations

# Подключаем стандартные библиотеки
import hashlib
from io import BytesIO
import os
from pathlib import Path
from pickle import UnpicklingError
from typing import Any

# Подключаем библиотеки обработки данных,
# загрузки модели и создания веб-сервера
import joblib
import pandas as pd
from flask import Flask, jsonify
from sklearn.metrics import accuracy_score


# Преобразуем значения в формат, совместимый с JSON
def _json_value(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


# Функция получения предсказаний обученной модели
def predict_saved(artifact_dir: Path) -> dict[str, Any]:

    # Определяем расположение модели и тестовых данных
    model_path = artifact_dir / "model.joblib"
    test_path = artifact_dir / "test_data.csv"

    # Проверяем наличие необходимых файлов
    if not model_path.is_file() or not test_path.is_file():
        raise FileNotFoundError(
            "Saved model or test data is missing. Run train_model.py manually first."
        )

    # Загружаем ранее обученную модель
    bundle = joblib.load(model_path)

    # Проверяем формат сохранённой модели
    if not isinstance(bundle, dict) or bundle.get("format_version") != 1:
        raise ValueError(
            "Unsupported model file. Run train_model.py again."
        )

    # Считываем тестовый файл
    test_bytes = test_path.read_bytes()

    # Проверяем целостность тестового файла
    # Сравниваем контрольные суммы SHA-256
    if hashlib.sha256(test_bytes).hexdigest() != bundle["test_sha256"]:
        raise ValueError(
            "The test CSV does not match the saved model. Run train_model.py again."
        )

    # Загружаем тестовую выборку с сохранёнными типами данных
    test_data = pd.read_csv(
        BytesIO(test_bytes),
        dtype=bundle["data_dtypes"]
    )

    # Проверяем соответствие столбцов
    if test_data.columns.tolist() != bundle["data_columns"]:
        raise ValueError(
            "The test CSV columns do not match the saved model."
        )

    # Проверяем количество строк
    if len(test_data) != bundle["test_rows"] or len(test_data) != len(bundle["test_indices"]):
        raise ValueError(
            "The test CSV row count does not match the saved model."
        )

    # Проверяем отсутствие пропущенных значений
    if test_data.isna().any().any():
        raise ValueError(
            "The test CSV contains missing values."
        )

    # Получаем предсказания на тестовой выборке
    predictions = bundle["model"].predict(
        test_data[bundle["feature_columns"]]
    )

    # Формируем результат работы модели
    return {
        "status": "success",
        "target_column": bundle["target_column"],
        "train_rows": bundle["train_rows"],
        "test_rows": bundle["test_rows"],

        # Вычисляем точность классификации
        "accuracy": round(float(accuracy_score(
            test_data[bundle["target_column"]],
            predictions
        )), 4),

        # Формируем список предсказаний
        "predictions": [
            {
                "row_index": int(row_index),
                "prediction": _json_value(prediction)
            }
            for row_index, prediction in zip(
                bundle["test_indices"], predictions
            )
        ],
    }


# Функция создания Flask-приложения
def create_app(artifact_dir: Path | None = None) -> Flask:

    # Создаём веб-приложение
    app = Flask(__name__)

    # Определяем каталог с моделью
    saved_dir = artifact_dir if artifact_dir is not None else Path(
        os.getenv("ARTIFACT_DIR", "/home/MODEL")
    )

    # GET-маршрут для проверки готовности сервера
    @app.get("/health")
    def health():

        # Проверяем наличие модели и тестовых данных
        return jsonify({
            "status": "ok",
            "model_ready": (
                saved_dir / "model.joblib"
            ).is_file(),
            "test_data_ready": (
                saved_dir / "test_data.csv"
            ).is_file(),
        })

    # GET-маршрут для получения предсказаний
    @app.get("/predict")
    def predict():
        try:
            # Возвращаем предсказания в формате JSON
            return jsonify(predict_saved(saved_dir))

        # Обрабатываем отсутствие необходимых файлов
        except FileNotFoundError as exc:
            return jsonify({
                "status": "error",
                "message": str(exc)
            }), 503

        # Обрабатываем ошибки модели и данных
        except (
            ValueError, KeyError, TypeError,
            EOFError, UnpicklingError
        ) as exc:
            return jsonify({
                "status": "error",
                "message": str(exc)
            }), 422

    return app


# Создаём Flask-приложение
app = create_app()


# Запускаем сервер на порту 5000
# Адрес 0.0.0.0 позволяет принимать подключения
# на всех сетевых интерфейсах контейнера
# Режим отладки отключён
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
