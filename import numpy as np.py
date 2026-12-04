import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Rescaling, Conv2D, MaxPooling2D, Flatten, Dense
)
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report
# ---------------------------------------------------------------
# 1. Load PlantVillage images from local folders
# ---------------------------------------------------------------
DATA_DIR = "PlantVillage"  # Change to your dataset folder path
train = image_dataset_from_directory(
    DATA_DIR + "/train",
    image_size=(128, 128),
    batch_size=32,
    label_mode="categorical",
    seed=42
)
class_names = train.class_names
val = image_dataset_from_directory(
    DATA_DIR + "/val",
    image_size=(128, 128),
    batch_size=32,
    label_mode="categorical",
    class_names=class_names,
    shuffle=False
)

test = image_dataset_from_directory(
    DATA_DIR + "/test",
    image_size=(128, 128),
    batch_size=32,
    label_mode="categorical",
    class_names=class_names,
    shuffle=False
)

# ---------------------------------------------------------------
# 2. Build a CNN with FOUR convolution layers
# ---------------------------------------------------------------
model = Sequential([
    Input(shape=(128, 128, 3)),
    Rescaling(1.0 / 255),

    Conv2D(32, (3, 3), activation="relu", padding="same"),
    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation="relu", padding="same"),
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    Flatten(),
    Dense(128, activation="relu"),
    Dense(len(class_names), activation="softmax")
])

model.summary()

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=6,
    restore_best_weights=True
)

# ---------------------------------------------------------------
# 3. Train and evaluate the deep CNN
# ---------------------------------------------------------------
history = model.fit(
    train,
    epochs=25,
    validation_data=val,
    callbacks=[early_stop],
    verbose=1
)

loss, acc = model.evaluate(test)
print(f"Plant Disease Test Accuracy: {acc * 100:.2f}%")

# ---------------------------------------------------------------
# 4. Plot accuracy and loss curves
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history["accuracy"], label="Training")
axes[0].plot(history.history["val_accuracy"], label="Validation")
axes[0].set_title("Accuracy vs Epoch")
axes[0].set_xlabel("Epoch index")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history.history["loss"], label="Training")
axes[1].plot(history.history["val_loss"], label="Validation")
axes[1].set_title("Loss vs Epoch")
axes[1].set_xlabel("Epoch index")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# 5. Confusion matrix and classification report
# ---------------------------------------------------------------
y_true, y_pred = [], []

for images, labels in test:
    predictions = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(predictions, axis=1))

class_ids = list(range(len(class_names)))

print("Class order:", class_names)

print("Confusion Matrix:\n",
      confusion_matrix(y_true, y_pred, labels=class_ids))
print(classification_report(
    y_true,
    y_pred,
    labels=class_ids,
    target_names=class_names,
    zero_division=0
))
model.save("plant_disease_model.keras")