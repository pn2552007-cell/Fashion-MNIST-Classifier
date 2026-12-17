# Fashion MNIST Image Classification using CNN

A Deep Learning web application that classifies clothing images into 10 different fashion categories using a **Convolutional Neural Network (CNN)** built with TensorFlow and Keras. The application is deployed using Streamlit.

## 🚀 Live Demo

[**Try the Fashion MNIST Classifier**](https://fashion-mnist-classifiergit-fk3fgwlpsgw8rszhqj8idz.streamlit.app/)

## 📌 Project Overview

This project uses a CNN model to recognize and classify fashion items from images.

Users can upload an image through the Streamlit interface, and the trained model predicts the corresponding clothing category.

## 🎯 Categories

The model classifies images into 10 categories:

1. T-shirt / Top
2. Trouser
3. Pullover
4. Dress
5. Coat
6. Sandal
7. Shirt
8. Sneaker
9. Bag
10. Ankle Boot

## 🧠 Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pillow (PIL)
- Streamlit
- Matplotlib

## 📊 Dataset

This project uses the **Fashion MNIST dataset**, which contains:

- 60,000 training images
- 10,000 testing images
- 10 fashion categories
- Image dimensions: 28 × 28 pixels
- Grayscale images

Dataset source: [Fashion MNIST – Keras](https://keras.io/api/datasets/fashion_mnist/)

## 🏗️ Model Architecture

The project uses a Convolutional Neural Network (CNN).

Main layers include:

- Convolutional Layer
- Max Pooling Layer
- Flatten Layer
- Dense Layer
- Dropout Layer
- Output Layer with 10 classes

The model is trained using the Adam optimizer and Sparse Categorical Crossentropy loss function.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/pn2552007-cell/Fashion-MNIST-Classifier.git
```

### 2. Navigate to the project folder

```bash
cd Fashion-MNIST-Classifier
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

## 📂 Project Structure

```text
Fashion-MNIST-Classifier/
│
├── app.py
├── requirements.txt
├── fashion.ipynb
└── README.md
```

## 💡 How It Works

1. The application loads or trains the CNN model.
2. The user uploads a clothing image.
3. The image is preprocessed into the model's expected input format.
4. The CNN analyzes the image.
5. The application displays the predicted clothing category.

## 🌐 Deployment

The application is deployed using **Streamlit Community Cloud**.

Live application: https://fashion-mnist-classifiergit-fk3fgwlpsgw8rszhqj8idz.streamlit.app/

## ⚠️ Limitations

- The model is trained on low-resolution, 28 × 28 grayscale Fashion MNIST images.
- Predictions on real-world clothing photographs may not always be accurate.
- The model is designed for the 10 categories in the Fashion MNIST dataset.

## 👨‍💻 Author

**Priyan**

GitHub: [pn2552007-cell](https://github.com/pn2552007-cell)

---

⭐ If you find this project useful, consider giving the repository a star!
