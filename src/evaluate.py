import json
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from src.data import load_labels, df_to_dataset
from tensorflow.keras.models import load_model

MODEL_PATH = 'D:\HealthCare_Projects\Hospital PPE Detection\models\mobilenet_ppe_finetuned.h5'
CSV_PATH = 'D:\HealthCare_Projects\Hospital PPE Detection\data\labels.csv'
LABELS_PATH = 'D:\HealthCare_Projects\Hospital PPE Detection\models\class_names.json'
IMG_DIR = 'D:\HealthCare_Projects\Hospital PPE Detection\data\images'


def evaluate():

    print("Loading CSV...")
    df = pd.read_csv(CSV_PATH)

    if "label" in df.columns:
        class_names = sorted(df["label"].unique().tolist())
        df["label_index"] = df["label"].astype("category").cat.codes
    elif "label_index" in df.columns:
        # Map back: index → name
        unique_indices = sorted(df["label_index"].unique())
        class_names = [str(i) for i in unique_indices]
    else:
        raise ValueError("Your CSV must contain 'label' or 'label_index' column.")

    class_to_index = {name: idx for idx, name in enumerate(class_names)}

    print("Class names:", class_names)
    print("class_to_index:", class_to_index)

    _, val_df = train_test_split(
        df,
        test_size=0.15,
        stratify=df["label_index"],
        random_state=42
    )


    val_ds = df_to_dataset(
        val_df,
        img_dir=IMG_DIR,
        class_to_index=class_to_index,
        batch_size=32,
        shuffle=False
    )

    print("Loading model...")
    model = load_model(MODEL_PATH)

    y_true = []
    y_pred = []

    print("Running evaluation...")
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        pred_idx = np.argmax(preds, axis=1)

        y_pred.extend(pred_idx.tolist())
        y_true.extend(labels.numpy().tolist())

    print("\n===== CLASSIFICATION REPORT =====")
    print(classification_report(y_true, y_pred, target_names=class_names))

    print("\n===== CONFUSION MATRIX =====")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    evaluate()

