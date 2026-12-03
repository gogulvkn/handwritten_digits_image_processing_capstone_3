# Handwritten Digits Image Processing (Capstone 3)

A convolutional neural network (CNN) that recognizes handwritten digits (0-9), with an image processing pipeline for predicting on custom handwritten images.

## Features

- Image preprocessing: grayscale, resize to 28x28, invert, normalize
- CNN trained on the MNIST dataset
- Accuracy and loss visualization
- Prediction on your own digit images

## Tech Stack

Python, TensorFlow/Keras, OpenCV, NumPy, Matplotlib

## Project Structure

```
handwritten_digits_image_processing_capstone_3/
├── notebook.ipynb        # training and evaluation
├── model/                # saved model (.h5 / .keras)
├── samples/              # custom test images
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/gogulvkn/handwritten_digits_image_processing_capstone_3.git
cd handwritten_digits_image_processing_capstone_3
pip install -r requirements.txt
```

## Usage

**Train the model:** open and run `notebook.ipynb`.

**Predict on a custom image:**

```python
import cv2, numpy as np
from tensorflow.keras.models import load_model

model = load_model("model/digit_model.keras")

img = cv2.imread("samples/digit.png", cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (28, 28))
img = 255 - img                       # white digit on black background
img = img.astype("float32") / 255.0
img = img.reshape(1, 28, 28, 1)

print("Predicted digit:", np.argmax(model.predict(img)))
```

## Model

| Layer | Details |
|-------|---------|
| Conv2D + MaxPooling | feature extraction |
| Conv2D + MaxPooling | feature extraction |
| Flatten + Dense | classification |
| Softmax | 10 classes (0-9) |

## Results

- Test accuracy: ~99% (update with your actual value)

## Future Improvements

- Deploy with FastAPI or Gradio on Hugging Face Spaces
- Add a drawing canvas for live prediction
- Data augmentation for better handling of real-world handwriting

## Author

[gogulvkn](https://github.com/gogulvkn)
