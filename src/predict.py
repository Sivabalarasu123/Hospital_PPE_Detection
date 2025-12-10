import json, numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array

MODEL_PATH = 'D:\HealthCare_Projects\Hospital PPE Detection\models\mobilenet_ppe_model.h5'
CLASS_PATH = 'D:\HealthCare_Projects\Hospital PPE Detection\models\class_names.json'
IMG_SIZE = (224,224)

class Predictor:
    def __init__(self, model_path=MODEL_PATH, class_path=CLASS_PATH):
        self.model = tf.keras.models.load_model(model_path)
        with open(class_path, 'r') as f:
            self.class_names = json.load(f)

    def predict(self, img_path):
        img = load_img(img_path, target_size=IMG_SIZE)
        arr = img_to_array(img)/255.0
        preds = self.model.predict(arr[None, ...])[0]
        index = int(preds.argmax())
        return {'Predicted':self.class_names[index], 'Confidence':float(preds[index])}
