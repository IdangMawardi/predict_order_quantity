import joblib

model_package = joblib.load("prediction/model/rf_inventory_model.pkl")

print(model_package["features"])