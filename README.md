# PCOS Detection Using Machine Learning and Deep Learning

## Project Overview

Polycystic Ovary Syndrome (PCOS) is a hormonal disorder affecting women's reproductive health. Early identification can be challenging due to varying symptoms and similarities with other health conditions.

This project implements machine learning and deep learning techniques to support preliminary PCOS screening using clinical patient data and ovarian ultrasound images. A Flask-based web application provides prediction results, estimated probabilities, and general health recommendations.

## Objectives

- Support early PCOS risk identification and awareness.
- Compare six machine learning algorithms using clinical patient data.
- Classify ovarian ultrasound images using Random Forest and CNN.
- Identify the best-performing clinical prediction model.
- Develop a user-friendly web application for clinical and image-based prediction.
- Encourage timely medical consultation.

## Features

- Clinical data-based PCOS prediction.
- Ovarian ultrasound image classification.
- Multiple machine learning model comparison.
- Deep learning-based image analysis.
- Prediction probabilities.
- General health recommendations.
- Interactive Flask web interface.

## Technologies Used

| Technology       | Purpose                          |
| ---------------- | -------------------------------- |
| Python           | Programming language             |
| Pandas           | Data preprocessing               |
| NumPy            | Numerical computation            |
| Scikit-learn     | Machine learning                 |
| XGBoost          | Gradient-boosted classification  |
| TensorFlow       | Deep learning                    |
| Keras            | CNN development                  |
| Pillow           | Image preprocessing              |
| Flask            | Web application                  |
| HTML and CSS     | User interface                   |
| Jupyter Notebook | Model development and evaluation |

## Dataset Description

### 1. PCOS Clinical Dataset

- Total records: 541
- Data type: Structured clinical data
- Features: Age, BMI, hormonal levels, menstrual cycle, blood pressure, clinical symptoms and ultrasound findings.
- Target variable: PCOS (Y/N)
- Class 0: No PCOS
- Class 1: PCOS
- Training and testing split: 80:20

### 2. Ovarian Ultrasound Dataset

| Category               | Number of Images |
| ---------------------- | ---------------: |
| Normal                 |               41 |
| Polycystic Ovary (PCO) |              116 |
| Total                  |              157 |
| Training images        |              125 |
| Testing images         |               32 |

The ultrasound dataset is used for binary image classification between Normal and Polycystic Ovary categories.

## Data Preprocessing

### Clinical Data

- Data cleaning and removal of unnecessary columns.
- Missing value handling using median imputation.
- Feature and target separation.
- Feature standardization using StandardScaler.
- Stratified 80:20 training and testing split.

### Ultrasound Images

- Image loading using Pillow.
- Grayscale conversion.
- Image resizing to 128 × 128 pixels.
- Pixel normalization between 0 and 1.
- Binary label encoding.
- Stratified training and testing split.
- Image flattening into 16,384 features for Random Forest.
- Spatial image representation of 128 × 128 × 1 for CNN.

## Algorithms Used

### Clinical Data Classification

1. Logistic Regression
2. Random Forest
3. XGBoost
4. Support Vector Machine (SVM)
5. Gradient Boosting
6. K-Nearest Neighbors (KNN)

### Ultrasound Image Classification

1. Random Forest
2. Convolutional Neural Network (CNN)

## CNN Architecture

- Input Layer (128 × 128 × 1)
- Convolutional Layer
- ReLU Activation
- Max Pooling Layer
- Flatten Layer
- Dense Layer
- Output Layer

## Clinical Model Performance Comparison

| Algorithm              |   Accuracy | Precision | Recall | F1-Score |
| ---------------------- | ---------: | --------: | -----: | -------: |
| Logistic Regression    |     89.91% |       84% |    86% |      85% |
| **Random Forest**      | **92.66%** |       94% |    83% |      88% |
| XGBoost                |     91.74% |       91% |    83% |      87% |
| Support Vector Machine |     88.99% |       90% |    75% |      82% |
| Gradient Boosting      |     90.83% |       93% |    78% |      85% |
| K-Nearest Neighbors    |     89.91% |       96% |    72% |      83% |

Random Forest achieved the highest reported clinical test accuracy of 92.66% and was selected for clinical prediction in the Flask application.

## System Workflow

### Clinical Prediction

Patient Input → Data Preprocessing → Trained ML Model → Prediction → Estimated Probability → Health Recommendations

### Ultrasound Image Prediction

Image Upload → Grayscale Conversion → Resizing → Normalization → Trained Image Model → Image Classification → Prediction Result

## Project Structure

- `app.py` – Flask application
- `templates/index.html` – Web interface
- `PCOS_Best_Model.pkl` – Trained clinical prediction model
- `PCOS_Features.pkl` – Clinical input features
- `PCOS_Image_RF.pkl` – Trained image classification model
- `PCOS_Image_CNN.keras` – Trained CNN model
- `PCOS_Model_Comparison.csv` – Model performance comparison
- `pcos_prediction.ipynb` – Model training and evaluation
- `mldataset.csv` – Clinical dataset
- `ovarian_ultrasound_dataset.zip` – Ultrasound image dataset
- `requirements.txt` – Python dependencies
- `README.md` – Project documentation

## Installation and Execution

### Step 1: Download the Repository

Download the repository using the Code → Download ZIP option and extract the files.

### Step 2: Install Dependencies

Open a terminal inside the project folder and execute:

`python -m pip install -r requirements.txt`

### Step 3: Run the Application

`python app.py`

### Step 4: Access the Web Application

Open the following URL in your browser:

[http://127.0.0.1:5001](http://127.0.0.1:5001)

### Step 5: Use the Application

- Enter clinical health information for PCOS risk prediction.
- Upload an ovarian ultrasound image for image classification.
- View the prediction results and general health recommendations.

## Application Screenshots

### Clinical Data Input Interface

![Clinical Input Part 1](Screenshots/clinical_input_part1.jpeg)

![Clinical Input Part 2](Screenshots/clinical_input_part2.jpeg)

### Positive PCOS Prediction

![PCOS Detected](Screenshots/PCOS_Detected.jpeg)

### Negative PCOS Prediction

![No PCOS Detected](Screenshots/PCOS_not_detected.jpeg)

### Ultrasound Image Upload Interface

![Ultrasound Upload](Screenshots/ultrasound_upload_page.jpeg)

### Ultrasound Image Analysis

![Uploaded Ultrasound](Screenshots/ultrasound_uploaded.jpeg)

### Random Forest and CNN Prediction Comparison

![Model Comparison](Screenshots/ultrasound_model_comparison.jpeg)


## Future Enhancements

- Expand the clinical and ultrasound datasets.
- Improve model generalization using diverse patient data.
- Integrate explainable AI techniques.
- Perform external validation using independent datasets.
- Explore combined clinical and ultrasound-based prediction.

## Conclusion

This project demonstrates the application of machine learning and deep learning techniques for preliminary PCOS screening and ovarian ultrasound image classification. The integration of trained models into a Flask-based web application provides an accessible platform for exploring AI-assisted reproductive health awareness.

## Disclaimer

This project is intended for educational and research purposes only and is not a substitute for professional medical diagnosis or advice.

