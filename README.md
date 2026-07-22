Plant Disease Detection detects the disease in 3 classes Healthy, Rust, Powdery

# Plant Disease Detection Using Convolutional Neural Network (CNN)

## About the Project

Plant diseases can significantly reduce crop quality and agricultural productivity if they are not identified at an early stage. This project presents a deep learning-based solution for automatic plant disease detection using a Convolutional Neural Network (CNN).

The model is trained to classify plant leaf images into one of three categories:

- Healthy
- Powdery
- Rust

The project performs image preprocessing, CNN model training, evaluation, prediction on unseen images, and saves the trained model for future use.



## Project Objectives

- Build a CNN model for plant disease classification.
- Detect diseases from leaf images with good accuracy.
- Automate the identification process to reduce manual inspection.
- Save the trained model for future predictions without retraining.



## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Scikit-learn



## Dataset

The dataset consists of plant leaf images divided into two folders:

- Train
- Test

Each folder contains number of images belonging to the following classes:

- Healthy
- Powdery
- Rust


##  Image Preprocessing

Before training the CNN model, the following preprocessing steps are performed:

- Reading images using OpenCV
- Resizing all images to **128 × 128 pixels**
- Normalizing pixel values from **0–255** to **0–1**
- Encoding class labels using **LabelEncoder**


## CNN Model Architecture

The CNN model consists of the following layers:

- Conv2D (32 Filters, ReLU)
- MaxPooling2D
- Conv2D (64 Filters, ReLU)
- MaxPooling2D
- Flatten Layer
- Dense Layer (128 Neurons, ReLU)
- Output Layer (3 Neurons, Softmax)



## Model Configuration

| Parameter            | Value                           |
|----------------------|---------------------------------|
| Optimizer            | Adam                            |
| Loss Function        | Sparse Categorical Crossentropy |
| Activation Function  | ReLU, Softmax                   |
| Epochs               | 10                              |
| Image Size           | 128 × 128                       |
|--------------------------------------------------------|
---

## Model Evaluation

The trained model is evaluated using:

- Test Accuracy
- Test Loss


## Prediction

The project allows prediction of new plant leaf images using the trained CNN model.

The predicted output includes:

- Prediction Probabilities
- Predicted Disease

## Model Saving

After successful training, the model is saved as:

```text
Plant_Disease_Detection_Model.keras
```

The saved model can later be loaded to classify new leaf images without retraining the entire model.

---

## Project Structure

```text
Plant_Disease_Detection/
│
├── archive/
│   ├── Train/
│   └── Test/
│
├── Module1.py
├── predict.py
├── Plant_Disease_Detection_Model.keras
├── README.md

```

##  How to Run

### Clone the Repository

```bash
git clone https://github.com/pastelrutu/Plant_Disease_Detection.git
```

### Install Required Libraries

```bash
pip install tensorflow opencv-python numpy scikit-learn
```
### download the dataset from Kaggle.com
link: https://www.kaggle.com/datasets/rashikrahmanpritom/plant-disease-recognition-dataset

### Train the Model

```bash
python Module1.py
```

### Predict Using Saved Model

```bash
python predict.py
```

---

## Features

- Automatic image loading from folders
- Image preprocessing
- CNN-based image classification
- Disease prediction on new images
- Model saving for future predictions
- Easy-to-understand implementation
- Suitable for educational and internship purposes

---

##  Future Improvements

- Increase the number of plant disease classes.
- Improve model accuracy using data augmentation.
- Develop a web application using Flask or Django.
- Deploy the model for real-time disease detection.


## Author

**Rutuja Meshram**

Deep Learning Internship Project
