# HAND-AID: Detection of AI-Generated answers from Handwritten answer scripts using Image Processing

This repository contains the source code and datasets for a project focused on processing and analyzing handwritten documents. This project implements a Multimodal CNN-based architecture designed to classify handwritten documents across three languages: English, Hindi, and German. The model uses a "Simple Concatenation" strategy, merging visual features extracted from image processing with linguistic metadata to identify academic misconduct.

## Project Structure

* **Expanded Dataset**: Contains scanned images of the handwritten answer scripts.
   * **Original Handwritten**: The original answers dataset of handwritten scripts used for training and testing the model.
   * **AI Generated Handwritten**: AI-generated answers of the same questions to train and test the model.
   * **AI Generated Digital**: AI-generated images of questions & answers from AI tools to train and test the model.
* **Img_Processing_Multi_Modal_SimpleConcat.ipynb**: Code file implementing a multimodal CNN architecture with OCR-based feature extraction and Stratified 5-Fold cross-validation for multilingual handwriting classification.

## Getting Started

### Prerequisites
* Python 3.x
* Required libraries:
  * **Deep Learning**: TensorFlow, Keras
  * **Computer Vision**: OpenCV, Pytesseract
  * **Data Analysis**: NumPy, Pandas, Scikit-learn
  * **Visualization**: Matplotlib, Seaborn

### Features
1. **Image Preprocessing**: Automated image preprocessing and OCR text extraction using OpenCV and Pytesseract.
2. **Model Architecture**: A multimodal CNN that fuses spatial visual features and linguistic data via a concatenation layer.
3. **Evaluation**: Model validation using Stratified K-Fold cross-validation, ROC-AUC analysis, and confusion matrix.
