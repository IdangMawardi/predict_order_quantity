from django.shortcuts import render
from django.conf import settings

import os
import joblib
import pandas as pd

from datetime import datetime


# ==========================
# LOAD MODEL
# ==========================

MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    "prediction",
    "model",
    "rf_inventory_model.pkl"
)

model_package = joblib.load(MODEL_PATH)

model = model_package["model"]
label_encoders = model_package["label_encoders"]


# ==========================
# LOAD DATASET
# ==========================

DATA_PATH = os.path.join(
    settings.BASE_DIR,
    "prediction",
    "data",
    "me2n by manggarai 2.XLSX"
)

df = pd.read_excel(DATA_PATH)

materials_df = (
    df[["Material", "Short Text"]]
    .dropna(subset=["Material"])
    .drop_duplicates(subset=["Material"])
    .sort_values("Material")
)

materials = []

for _, row in materials_df.iterrows():
    materials.append({
        "material": str(int(row["Material"])),
        "short_text": row["Short Text"]
    })

def prediction(request):

    selected = None
    prediction_result = None

    if request.method == "POST":

        material = request.POST.get("material")
        order_date = request.POST.get("order_date")
        delivery_date = request.POST.get("delivery_date")

        material_value = float(material)
        filtered = df[
            df["Material"] == material_value
        ]
        if filtered.empty:

            return render(
                request,
                 "prediction/prediction.html",
                 {
                     "materials": materials,
                     "prediction": "Material tidak ditemukan."
                 }
            )
        row = filtered.iloc[0]

        row = df[
            df["Material"] == material_value
        ].iloc[0]

        selected = {
            "material": material,
            "short_text": row["Short Text"],
            "plant": row["Plant"],
            "storage_location": row["Storage Location"],
            "order_unit": row["Order Unit"],
            "net_price": row["Net price"]
        }

        if order_date and delivery_date:

            order_date = datetime.strptime(
                order_date,
                "%Y-%m-%d"
            )

            delivery_date = datetime.strptime(
                delivery_date,
                "%Y-%m-%d"
            )

            order_month = order_date.month
            order_day = order_date.day

            delivery_month = delivery_date.month
            delivery_day = delivery_date.day

            lead_time = (
                delivery_date -
                order_date
            ).days

# ==========================
# ENCODE DATA
# ==========================

            material_encoded = label_encoders["Material"].transform(
                [str(float(material))]
            )[0]

            plant_encoded = label_encoders["Plant"].transform(
                [str(row["Plant"])]
            )[0]

            storage_encoded = label_encoders["Storage Location"].transform(
                [str(row["Storage Location"])]
            )[0]

            order_unit_encoded = label_encoders["Order Unit"].transform(
                [str(row["Order Unit"])]
            )[0]


# ==========================
# DATAFRAME INPUT MODEL
# ==========================

            input_data = pd.DataFrame([{

                "Material": material_encoded,

                "Net price": float(row["Net price"]),

                "Plant": plant_encoded,

                "Storage Location": storage_encoded,

                "Order Unit": order_unit_encoded,

                "Order_Month": order_month,

                "Order_Day": order_day,

                "Delivery_Month": delivery_month,

                "Delivery_Day": delivery_day,

                "Lead_Time": lead_time

            }])


# ==========================
# PREDICTION
# ==========================

            prediction = model.predict(input_data)

            prediction_result = round(
                float(prediction[0]),
                2
            )


    context = {

        "materials": materials,

        "selected": selected,

        "selected_material": selected["material"] if selected else None,

        "prediction": prediction_result,

    }

    return render(

        request,

        "prediction/prediction.html",

        context

    )            