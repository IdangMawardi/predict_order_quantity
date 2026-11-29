
import os
from datetime import datetime

import joblib
import pandas as pd

from django.conf import settings
from django.shortcuts import render


# ==========================================
# LOAD MODEL RANDOM FOREST DATASET ASLI
# ==========================================

MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    "prediction",
    "model",
    "random_forest_order_quantity_asli.pkl"
)

model_package = joblib.load(MODEL_PATH)

model = model_package["model"]
label_encoders = model_package["label_encoders"]
feature_columns = model_package["feature_columns"]
material_mapping = model_package["material_mapping"]
categorical_columns = model_package["categorical_columns"]


# ==========================================
# LOAD DATASET ASLI
# ==========================================

DATA_PATH = os.path.join(
    settings.BASE_DIR,
    "prediction",
    "data",
    "me2n by manggarai 2.XLSX"
)

df = pd.read_excel(DATA_PATH)

df = df.dropna(how="all").copy()


# ==========================================
# NORMALISASI DATA
# ==========================================

def normalize_material(value):
    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


df["Material"] = df["Material"].apply(
    normalize_material
)

for col in categorical_columns:
    df[col] = (
        df[col]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

df["Net price"] = pd.to_numeric(
    df["Net price"],
    errors="coerce"
)


# ==========================================
# DAFTAR MATERIAL UNTUK FORM
# ==========================================

materials_df = (
    df[
        (df["Material"] != "") &
        (df["Material"].notna())
    ][["Material", "Short Text"]]
    .drop_duplicates(subset=["Material"])
    .sort_values("Material")
)

materials = []

for _, row in materials_df.iterrows():
    materials.append({
        "material": row["Material"],
        "short_text": row["Short Text"]
    })


# ==========================================
# FUNGSI PREDIKSI
# ==========================================

def prediction(request):

    selected = None
    prediction_result = None
    error_message = None

    order_date_input = ""
    delivery_date_input = ""

    if request.method == "POST":

        material = request.POST.get(
            "material", ""
        ).strip()

        order_date_input = request.POST.get(
            "order_date", ""
        )

        delivery_date_input = request.POST.get(
            "delivery_date", ""
        )

        try:

            # ==================================
            # AMBIL DATA MATERIAL
            # ==================================

            filtered = df[
                df["Material"] == material
            ]

            if filtered.empty:
                raise ValueError(
                    "Material tidak ditemukan."
                )

            row = filtered.iloc[0]

            if pd.isna(row["Net price"]):
                raise ValueError(
                    "Net Price untuk Material ini tidak tersedia."
                )

            selected = {
                "material": material,
                "short_text": row["Short Text"],
                "plant": row["Plant"],
                "storage_location": row["Storage Location"],
                "order_unit": row["Order Unit"],
                "net_price": row["Net price"]
            }

            # ==================================
            # PROSES PREDIKSI
            # ==================================

            if order_date_input and delivery_date_input:

                order_date = datetime.strptime(
                    order_date_input,
                    "%Y-%m-%d"
                )

                delivery_date = datetime.strptime(
                    delivery_date_input,
                    "%Y-%m-%d"
                )

                lead_time = (
                    delivery_date - order_date
                ).days

                if lead_time < 0:
                    raise ValueError(
                        "Delivery Date tidak boleh lebih awal dari Order Date."
                    )

                order_month = order_date.month
                order_day = order_date.day

                delivery_month = delivery_date.month
                delivery_day = delivery_date.day

                # ==================================
                # ENCODING MATERIAL
                # ==================================

                if material not in material_mapping:
                    raise ValueError(
                        "Material tidak ditemukan dalam mapping model."
                    )

                material_encoded = material_mapping[
                    material
                ]

                # ==================================
                # LABEL ENCODING FITUR KATEGORIKAL
                # ==================================

                encoded_values = {}

                for col in categorical_columns:

                    value = str(row[col]).strip()

                    encoder = label_encoders[col]

                    if value not in encoder.classes_:
                        raise ValueError(
                            f"Nilai {col} '{value}' tidak dikenal oleh model."
                        )

                    encoded_values[col] = int(
                        encoder.transform([value])[0]
                    )

                # ==================================
                # INPUT MODEL
                # ==================================

                input_values = {
                    "Material": int(material_encoded),
                    "Net price": float(row["Net price"]),
                    "Plant": encoded_values["Plant"],
                    "Storage Location": encoded_values["Storage Location"],
                    "Order Unit": encoded_values["Order Unit"],
                    "Order_Month": order_month,
                    "Order_Day": order_day,
                    "Delivery_Month": delivery_month,
                    "Delivery_Day": delivery_day,
                    "Lead_Time": lead_time
                }

                input_data = pd.DataFrame(
                    [input_values],
                    columns=feature_columns
                )

                # ==================================
                # PREDIKSI RANDOM FOREST
                # ==================================

                prediction_value = model.predict(
                    input_data
                )

                prediction_result = round(
                    float(prediction_value[0]),
                    2
                )

            elif order_date_input or delivery_date_input:

                raise ValueError(
                    "Kedua tanggal harus diisi."
                )

        except ValueError as e:

            error_message = str(e)

        except Exception as e:

            error_message = (
                "Terjadi kesalahan saat melakukan prediksi: "
                + str(e)
            )

    # ======================================
    # CONTEXT TEMPLATE
    # ======================================

    context = {
        "materials": materials,
        "selected": selected,
        "selected_material": (
            selected["material"] if selected else None
        ),
        "prediction": prediction_result,
        "error_message": error_message,
        "order_date_input": order_date_input,
        "delivery_date_input": delivery_date_input
    }

    return render(
        request,
        "prediction/prediction.html",
        context
    )
