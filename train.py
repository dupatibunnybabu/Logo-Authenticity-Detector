from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from model_utils import IMG_HEIGHT, IMG_WIDTH, MODEL_PATH

DATASET_DIR = Path("dataset")
BATCH_SIZE = 16
EPOCHS = 25
SEED = 42

def load_dataset():
    images, labels = [], []
    class_map = {"fake": 0, "genuine": 1}

    for folder_name, label in class_map.items():
        folder = DATASET_DIR / folder_name
        if not folder.exists():
            raise FileNotFoundError(
                f"Missing folder: {folder}. Create dataset/fake and dataset/genuine."
            )

        count = 0
        for path in folder.iterdir():
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            image = tf.keras.utils.load_img(
                path, target_size=(IMG_HEIGHT, IMG_WIDTH), color_mode="rgb"
            )
            array = tf.keras.utils.img_to_array(image)
            images.append(array)
            labels.append(label)
            count += 1
        print(f"{folder_name}: loaded {count} images")

    if len(images) < 20:
        raise ValueError(
            f"Only {len(images)} images found. Add at least 20 images in total; "
            "more balanced examples are strongly recommended."
        )

    images = np.asarray(images, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)

    if len(np.unique(labels)) < 2:
        raise ValueError("Both dataset/fake and dataset/genuine must contain images.")

    return images, labels

def build_model():
    backbone = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
    )
    backbone.trainable = True
    for layer in backbone.layers[:-4]:
        layer.trainable = False

    inputs = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    print("Loading logo dataset...")
    images, labels = load_dataset()
    print(f"Total images: {len(images)} | Fake: {(labels == 0).sum()} | Genuine: {(labels == 1).sum()}")

    x_train, x_val, y_train, y_val = train_test_split(
        images, labels, test_size=0.2, random_state=SEED, stratify=labels
    )

    x_train = preprocess_input(x_train)
    x_val = preprocess_input(x_val)

    augmentation = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.2,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest"
    )

    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True
        )
    ]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.fit(
        augmentation.flow(x_train, y_train, batch_size=BATCH_SIZE, seed=SEED),
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    loss, accuracy = model.evaluate(x_val, y_val, verbose=0)
    print(f"\nValidation loss: {loss:.4f}")
    print(f"Validation accuracy: {accuracy * 100:.2f}%")

    probabilities = model.predict(x_val, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    print("\nClassification report (0=Fake, 1=Genuine):")
    print(classification_report(y_val, predictions, target_names=["Fake", "Genuine"], zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_val, predictions))
    print(f"\nModel saved to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
