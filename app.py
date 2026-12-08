from pathlib import Path

import joblib
import numpy as np

from flask import (
    Flask,
    render_template,
    request
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "diabetes_model.pkl"
METRICS_PATH = BASE_DIR / "metrics.pkl"

app = Flask(__name__)

FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income"
]

FIELDS = [
    ("HighBP", "Tekanan darah tinggi", "yesno"),
    ("HighChol", "Kolesterol tinggi", "yesno"),
    ("CholCheck", "Pemeriksaan kolesterol dalam 5 tahun terakhir", "yesno"),
    ("BMI", "Indeks massa tubuh (BMI)", "bmi"),
    ("Smoker", "Pernah merokok minimal 100 batang", "yesno"),
    ("Stroke", "Riwayat stroke", "yesno"),
    ("HeartDiseaseorAttack", "Riwayat penyakit jantung", "yesno"),
    ("PhysActivity", "Melakukan aktivitas fisik", "yesno"),
    ("Fruits", "Mengonsumsi buah setiap hari", "yesno"),
    ("Veggies", "Mengonsumsi sayuran setiap hari", "yesno"),
    ("HvyAlcoholConsump", "Konsumsi alkohol berat", "yesno"),
    ("AnyHealthcare", "Memiliki akses layanan kesehatan", "yesno"),
    ("NoDocbcCost", "Tidak berobat karena biaya", "yesno"),
    ("GenHlth", "Kondisi kesehatan umum", "health"),
    ("MentHlth", "Jumlah hari kesehatan mental kurang baik", "days"),
    ("PhysHlth", "Jumlah hari kesehatan fisik kurang baik", "days"),
    ("DiffWalk", "Kesulitan berjalan atau menaiki tangga", "yesno"),
    ("Sex", "Jenis kelamin sesuai pengodean dataset", "sex"),
    ("Age", "Kelompok usia", "age"),
    ("Education", "Tingkat pendidikan", "education"),
    ("Income", "Kelompok pendapatan", "income")
]


def load_model():

    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


def load_metrics():

    if not METRICS_PATH.exists():
        return {}

    return joblib.load(METRICS_PATH)


model = load_model()
metrics = load_metrics()


@app.route("/")
def index():

    return render_template(
        "index.html",
        active="home"
    )


@app.route("/prediksi", methods=["GET", "POST"])
def prediksi():

    result = None
    error = None

    if request.method == "POST":

        try:

            if model is None:
                raise ValueError(
                    "Model belum tersedia. Jalankan train_model.py terlebih dahulu."
                )

            values = []

            for feature in FEATURES:

                value = request.form.get(feature)

                if value is None or value.strip() == "":
                    raise ValueError(
                        f"Data {feature} belum diisi."
                    )

                values.append(float(value))

            data = np.array(values).reshape(1, -1)

            prediction = int(model.predict(data)[0])

            probability = None

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(data)[0]

                classes = list(model.classes_)

                if 1 in classes:
                    probability = float(
                        probabilities[classes.index(1)]
                    )

            result = {
                "prediction": prediction,
                "probability": probability,
                "label": (
                    "Terklasifikasi pada kelas diabetes"
                    if prediction == 1
                    else "Terklasifikasi pada kelas non-diabetes"
                )
            }

        except Exception as e:

            error = str(e)

    return render_template(
        "prediksi.html",
        active="prediksi",
        fields=FIELDS,
        result=result,
        error=error
    )


@app.route("/model")
def model_info():

    return render_template(
        "model.html",
        active="model",
        metrics=metrics
    )


@app.route("/edukasi")
def edukasi():

    return render_template(
        "edukasi.html",
        active="edukasi"
    )


@app.route("/tentang")
def tentang():

    return render_template(
        "tentang.html",
        active="tentang"
    )


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )