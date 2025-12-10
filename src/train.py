import os
import json
from sklearn.model_selection import train_test_split
from src.data import load_labels, df_to_dataset
from src.model import build_mobilenetv2
import tensorflow as tf

DATA_CSV = 'D:\HealthCare_Projects\Hospital PPE Detection\data\labels.csv'
IMG_DIR = 'D:\HealthCare_Projects\Hospital PPE Detection\data\images'
MODEL_DIR = 'D:\HealthCare_Projects\Hospital PPE Detection\models'
os.makedirs(MODEL_DIR, exist_ok=True)

def main(batch_size=32, epochs_top=8, epochs_finetune=6):
    df, class_names, class_to_index = load_labels(DATA_CSV)
    train_df, test_tf = train_test_split(df, test_size=0.15, stratify=df['label_index'], random_state=42)
    train_ds = df_to_dataset(train_df, IMG_DIR, class_to_index, batch_size=batch_size, shuffle=True)
    test_ds = df_to_dataset(test_tf, IMG_DIR, class_to_index, batch_size=batch_size, shuffle=False)

    num_classes = len(class_names)

    #Build model with base frozen (top training stage)
    model = build_mobilenetv2(num_classes, freeze_base=True)
    checkpoint_path = os.path.join(MODEL_DIR, 'mobilenet_ppe_top.h5')
    callbacks=[
        tf.keras.callbacks.ModelCheckpoint(checkpoint_path,save_best_only=True, monitor='val_accuracy', verbose=1),
        tf.keras.callbacks.EarlyStopping(patience=5, monitor='val_accuracy', restore_best_weights=True)
    ]

    #Fit top classifier layers
    print("Training top classifier layers...")
    history = model.fit(train_ds, epochs=epochs_top, validation_data=test_ds, callbacks=callbacks)

    # Fine-tuning block (unfreeze base)
    base = model.layers[0] # MobileNetV2 is first layer

    # alternate: get base by name; here let's set last 50 layers trainable
    for layer in model.layers:
        if hasattr(layer, 'name') and 'Conv' in layer.name:
            pass

    #simpler: set base.trainable=true
    model.layers[0].trainable = True

    # freeze batch-norm during fine-tune is optional, keras handles it
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    checkpoint_ft = os.path.join(MODEL_DIR, "mobilenet_ppe_finetuned.h5")
    callbacks_ft = [
        tf.keras.callbacks.ModelCheckpoint(checkpoint_ft, save_best_only=True, monitor='val_accuracy', verbose=1),
        tf.keras.callbacks.EarlyStopping(patience=4, monitor='val_accuracy', restore_best_weights=True)
    ]

    print("Fine-tuning full model (lower LR)...")
    history_ft = model.fit(train_ds, validation_data=test_ds, epochs=epochs_finetune, callbacks=callbacks_ft)

    #Save Final Model and class names
    final_path = os.path.join(MODEL_DIR,'mobilenet_ppe_model.h5')
    model.save(final_path)
    with open(os.path.join(MODEL_DIR, 'class_names.json'), 'w') as f:
        json.dump(class_names, f)
    print("Saved final model to:", final_path)

if __name__ == '__main__':
    main()