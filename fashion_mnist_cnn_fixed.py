# # Fashion MNIST Classification using CNN
# 
# This notebook trains a Convolutional Neural Network (CNN) to classify images from the Fashion MNIST dataset into 10 clothing categories.

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

print("TensorFlow version:", tf.__version__)

# ## 1. Load the Fashion MNIST dataset

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

print("Training images:", x_train.shape)
print("Training labels:", y_train.shape)
print("Testing images:", x_test.shape)
print("Testing labels:", y_test.shape)

# ## 2. Display sample images

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

plt.figure(figsize=(10, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(class_names[y_train[i]])
    plt.axis("off")
plt.tight_layout()
plt.show()

print("First 20 training labels:", y_train[:20])

# ## 3. Preprocess the images
# 
# Normalize pixel values from 0–255 to 0–1, then add a channel dimension required by the CNN.

# Convert pixel values to floating-point numbers and normalize
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Add the grayscale channel dimension: (28, 28) -> (28, 28, 1)
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

print("Processed training shape:", x_train.shape)
print("Processed testing shape:", x_test.shape)

# ## 4. Build the CNN model

model = Sequential([
    tf.keras.Input(shape=(28, 28, 1)),

    Conv2D(64, (3, 3), activation="relu", padding="same"),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(64, (3, 3), activation="relu", padding="same"),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(10, activation="softmax")
])

model.summary()

# ## 5. Compile the model

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ## 6. Train the model

history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.1
)

# ## 7. Evaluate the model on test data

test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=2)

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")

# ## 8. Plot training and validation accuracy

plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training accuracy")
plt.plot(history.history["val_accuracy"], label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# ## 9. Make predictions

predictions = model.predict(x_test[:10])
predicted_labels = np.argmax(predictions, axis=1)

plt.figure(figsize=(12, 6))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].squeeze(), cmap="gray")

    predicted_name = class_names[predicted_labels[i]]
    actual_name = class_names[y_test[i]]

    plt.title(f"Predicted: {predicted_name}\nActual: {actual_name}",
              fontsize=8)
    plt.axis("off")

plt.tight_layout()
plt.show()

# ## 10. Save the trained model

model.save("fashion_mnist_cnn.keras")
print("Model saved as fashion_mnist_cnn.keras")
