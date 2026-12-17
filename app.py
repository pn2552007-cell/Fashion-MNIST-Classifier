import os
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Fashion MNIST Classifier",
    page_icon="👕",
    layout="centered"
)

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]
MODEL_PATH = "fashion_mnist_cnn.keras"

st.title("👕 Fashion MNIST Classifier")
st.write(
    "Upload a clothing image and let a Convolutional Neural Network "
    "(CNN) predict its category."
)
st.info(
    "This app uses the Fashion MNIST dataset. The first model training "
    "may take a few minutes on Streamlit Community Cloud."
)

@st.cache_resource(show_spinner=False)
def train_model():
    (x_train, y_train), _ = tf.keras.datasets.fashion_mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        x_train,
        y_train,
        epochs=3,
        batch_size=64,
        validation_split=0.1,
        verbose=0
    )

    model.save(MODEL_PATH)
    return model


@st.cache_resource(show_spinner=False)
def get_model():
    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)
    return train_model()


st.subheader("1. Prepare the AI model")

if "model_ready" not in st.session_state:
    st.session_state.model_ready = False

if st.button("Train / Load CNN Model", type="primary"):
    try:
        with st.spinner("Preparing the CNN model. This may take a few minutes..."):
            model = get_model()
            st.session_state.model_ready = True
        st.success("Model is ready!")
    except Exception as error:
        st.session_state.model_ready = False
        st.error("The model could not be prepared.")
        st.exception(error)

if st.session_state.model_ready:
    try:
        model = get_model()
        st.success("CNN model is ready. Upload an image below.")

        st.subheader("2. Upload a clothing image")
        uploaded_file = st.file_uploader(
            "Choose a PNG, JPG or JPEG image",
            type=["png", "jpg", "jpeg"]
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("L")
            st.image(image, caption="Uploaded image", width=220)

            # Fashion MNIST images are 28x28 grayscale images.
            resized = image.resize((28, 28))
            image_array = np.asarray(resized).astype("float32") / 255.0
            image_array = image_array.reshape(1, 28, 28, 1)

            if st.button("Classify Image"):
                probabilities = model.predict(image_array, verbose=0)[0]
                predicted_index = int(np.argmax(probabilities))

                st.subheader("3. Prediction")
                st.success(
                    f"Predicted category: {CLASS_NAMES[predicted_index]}"
                )
                st.metric(
                    "Model confidence",
                    f"{probabilities[predicted_index] * 100:.2f}%"
                )

                st.subheader("Class probabilities")
                for index, probability in enumerate(probabilities):
                    st.write(
                        f"{CLASS_NAMES[index]}: {probability * 100:.2f}%"
                    )
                    st.progress(float(probability))

                st.warning(
                    "This model was trained on small, centered, grayscale "
                    "Fashion MNIST images. It may not classify ordinary "
                    "photographs accurately."
                )
    except Exception as error:
        st.error("An error occurred while using the model.")
        st.exception(error)

st.divider()
st.caption("Built with Streamlit, TensorFlow, NumPy and Pillow.")
