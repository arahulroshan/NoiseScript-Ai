
import os
import tensorflow as tf
import tensorflow_datasets as tfds

# --------------------------------
# 1. CONFIGURATION
# --------------------------------

BATCH_SIZE = 128
EPOCHS = 20
NUM_CLASSES = 52

AUTOTUNE = tf.data.AUTOTUNE

print("Starting DigitAI Alphabet Training...")

# --------------------------------
# 2. LOAD EMNIST BYCLASS DATASET
# --------------------------------

print("Downloading / loading EMNIST dataset...")

(train_data, test_data) = tfds.load(
    "emnist/byclass",
    split=["train", "test"],
    as_supervised=True
)

# --------------------------------
# 3. KEEP ONLY ENGLISH LETTERS
# --------------------------------
# EMNIST ByClass labels:
# 0-9   = digits
# 10-35 = uppercase A-Z
# 36-61 = lowercase a-z

train_data = train_data.filter(
    lambda image, label: label >= 10
)

test_data = test_data.filter(
    lambda image, label: label >= 10
)

# --------------------------------
# 4. PREPROCESS IMAGES
# --------------------------------

def preprocess(image, label):

    # Correct EMNIST image orientation
    image = tf.transpose(image, perm=[1, 0, 2])

    # Normalize pixel values
    image = tf.cast(image, tf.float32) / 255.0

    # Convert labels:
    # 10 -> 0 (A)
    # 35 -> 25 (Z)
    # 36 -> 26 (a)
    # 61 -> 51 (z)
    label = tf.cast(label - 10, tf.int32)

    return image, label


train_data = (
    train_data
    .map(preprocess, num_parallel_calls=AUTOTUNE)
    .shuffle(20000)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

test_data = (
    test_data
    .map(preprocess, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

# --------------------------------
# 5. BUILD CNN MODEL
# --------------------------------

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu", padding="same"
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu", padding="same"
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        128, (3, 3), activation="relu", padding="same"
    ),
    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
])

# --------------------------------
# 6. COMPILE MODEL
# --------------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# --------------------------------
# 7. TRAINING CALLBACKS
# --------------------------------

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=4,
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
# 8. TRAIN MODEL
# --------------------------------

print("\nTraining Alphabet Recognition Model...")

history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=EPOCHS,
    callbacks=callbacks
)

# --------------------------------
# 9. EVALUATE MODEL
# --------------------------------

loss, accuracy = model.evaluate(test_data)

print("\nAlphabet Model Results")
print("----------------------")
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# --------------------------------
# 10. SAVE MODEL
# --------------------------------

os.makedirs("models", exist_ok=True)

model.save("models/alphabet_model.keras")

print("\nSUCCESS!")
print("Alphabet model saved at:")
print("models/alphabet_model.keras")

print("\nSupported characters:")
print("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
print("abcdefghijklmnopqrstuvwxyz")
# DEBUG: Check one training image
for image, label in train_data.take(1):
    print("Image shape:", image.shape)
    print("Label:", label.numpy())

    import matplotlib.pyplot as plt

    plt.imshow(image.numpy().squeeze(), cmap="gray")
    plt.title("Training Image")
    plt.axis("off")
    plt.show()