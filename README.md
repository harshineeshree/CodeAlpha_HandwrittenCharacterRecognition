# Handwritten Character Recognition using CNN

## Overview

This project implements a Handwritten Character Recognition system using a Convolutional Neural Network (CNN) and the MNIST dataset. The model is trained to recognize handwritten digits (0–9) with high accuracy.

## Objective

The objective of this project is to classify handwritten digits from images using deep learning techniques and image processing concepts.

## Dataset

* **MNIST Dataset**
* 60,000 training images
* 10,000 testing images
* Image size: 28 × 28 pixels
* Classes: Digits 0–9

## Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

## Model Architecture

The CNN model consists of:

1. Convolutional Layer (32 filters)
2. Max Pooling Layer
3. Convolutional Layer (64 filters)
4. Max Pooling Layer
5. Flatten Layer
6. Dense Layer (128 neurons)
7. Output Layer (10 classes with Softmax)

## Features

* Handwritten digit recognition
* CNN-based deep learning model
* Accuracy and validation analysis
* Confusion matrix visualization
* Sample prediction visualization
* Trained model saved as `model.h5`

## Project Structure

CodeAlpha_HandwrittenCharacterRecognition/

├── handwritten_character_recognition.py

├── model.h5

├── accuracy_loss_graph.png

├── confusion_matrix.png

├── sample_predictions.png

├── requirements.txt

└── README.md

## Results

* Achieved approximately 98–99% test accuracy on the MNIST dataset.
* Successfully classified handwritten digits using CNN.

## Output Files

* `accuracy_loss_graph.png` – Training and validation accuracy graph
* `confusion_matrix.png` – Model performance visualization
* `sample_predictions.png` – Sample digit predictions
* `model.h5` – Saved trained CNN model

## Future Enhancements

* EMNIST character recognition
* Alphabet recognition
* Real-time handwriting detection
* Word and sentence recognition using CRNN

## Author

Harshinee Shree G , AI & DS Undergraduate

## Internship

CodeAlpha Machine Learning Internship
