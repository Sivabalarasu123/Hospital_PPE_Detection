import tensorflow as tf
from tensorflow.keras import layers, Model, Sequential

def build_mobilenetv2(num_classes, input_shape=(224,224,3), lr=0.0001, freeze_base=True):
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])
    inputs = layers.Input(shape=input_shape)

    x = data_augmentation(inputs)

    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape
    )
    if freeze_base:
        base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAvgPool2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model