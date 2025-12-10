import os
import pandas as pd
import tensorflow as tf

IMG_SIZE = 224
AUTOTUNE = tf.data.AUTOTUNE # a hint to TensorFlow to automatically choose parallelism / buffer sizes for best performance.

def load_labels(csv_path='D:\HealthCare_Projects\Hospital PPE Detection\data\labels.csv'):

    df = pd.read_csv(csv_path, encoding='utf-8')
    class_names = sorted(df['label'].unique())
    class_to_index = {c:i for i, c in enumerate(class_names)}
    df['label_index'] = df['label'].map(class_to_index)
    return df, class_names, class_to_index

def parse_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (224, 224))
    img = img / 255.0
    return img, tf.cast(label, tf.int32)


def df_to_dataset(df, img_dir, class_to_index, batch_size=32, shuffle=True):
    AUTOTUNE = tf.data.AUTOTUNE

    # Construct full image paths
    file_paths = df["filename"].apply(lambda x: os.path.join(img_dir, x)).values

    # Convert labels to integer indices
    labels = df["label"].apply(lambda x: class_to_index[x]).values

    # Convert to tf tensors
    file_paths = tf.constant(file_paths, dtype=tf.string)
    labels = tf.constant(labels, dtype=tf.int32)

    # Create dataset
    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(df))

    ds = ds.map(parse_image, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(AUTOTUNE)

    return ds
