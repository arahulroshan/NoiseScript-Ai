
import os
import tensorflow as tf
import numpy as np

# --------------------------------
# 1. CONFIGURATION
# --------------------------------

BATCH_SIZE = 128
EPOCHS = 15
NUM_CLASSES = 10

print("Starting NoiseScript AI Digit Training...")

# --------------------------------
# 2. LOAD MNIST DATASET
# --------------------------------

print("Loading MNIST dataset...")

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# --------------------------------
# 3. PREPROCESS DATA
# --------------------------------

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# MNIST images: 28 x 28
# Add channel dimension

x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

# --------------------------------
# 4. BUILD CNN MODEL
# --------------------------------

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
])

# --------------------------------
# 5. COMPILE MODEL
# --------------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# --------------------------------
# 6. TRAINING CALLBACKS
# --------------------------------

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    )
]

# --------------------------------
# 7. TRAIN MODEL
# --------------------------------

print("\nTraining Digit Recognition Model...")

history = model.fit(
    x_train,
    y_train,
    validation_data=(x_test, y_test),
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    callbacks=callbacks
)

# --------------------------------
# 8. EVALUATE MODEL
# --------------------------------

loss, accuracy = model.evaluate(x_test, y_test)

print("\nDigit Model Results")
print("-------------------")
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# --------------------------------
# 9. SAVE MODEL
# --------------------------------

os.makedirs("models", exist_ok=True)

model.save("models/digit_model.keras")

print("\nSUCCESS!")
print("Digit model saved at:")
print("models/digit_model.keras")

print("\nSupported digits: 0 1 2 3 4 5 6 7 8 9")
