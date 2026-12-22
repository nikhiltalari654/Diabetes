# Diabetes Prediction Using Machine Learning and FastAPI

## Project Overview

This project is a Machine Learning-based Diabetes Prediction
system that predicts whether a person is likely to have diabetes
based on health-related input features.

The project uses the Gaussian Naive Bayes classification
algorithm with a Scikit-learn Pipeline and FastAPI for
serving model predictions through a REST API.

## Objectives

- Perform data preprocessing and cleaning.
- Handle invalid zero values using median replacement.
- Apply feature scaling using StandardScaler.
- Build a machine learning classification model.
- Evaluate model performance.
- Save the trained pipeline using Pickle.
- Serve the trained model using FastAPI.
- Test API predictions using Swagger UI.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Gaussian Naive Bayes
- FastAPI
- Uvicorn
- Pickle
- Jupyter Notebook

## Dataset Features

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Skinfold thickness |
| Insulin | Serum insulin level |
| BMI | Body Mass Index |
| DiabetesPedigreeFunction | Diabetes hereditary risk indicator |
| Age | Age in years |
| Outcome | Target variable (0 or 1) |

### Target Variable

- 0: Non-Diabetic
- 1: Diabetic

## Machine Learning Workflow

1. Import required libraries.
2. Load the diabetes dataset.
3. Replace invalid zero values with median values.
4. Separate independent and dependent variables.
5. Create a machine learning pipeline.
6. Split the dataset into training and testing sets.
7. Train the Gaussian Naive Bayes model.
8. Evaluate model accuracy.
9. Save the trained pipeline using Pickle.
10. Serve the model using FastAPI.
11. Test predictions using Swagger UI.

## Model Architecture

The Scikit-learn Pipeline consists of:

- StandardScaler: Standardizes numerical features.
- GaussianNB: Performs binary classification.

## Model Performance

| Metric | Score |
|---|---|
| Training Accuracy | 75.73% |
| Testing Accuracy | 69.48% |
| Training Data | 80% |
| Testing Data | 20% |
| Random State | 42 |

## Project Structure

```text
Diabetes/
│
├── app.py
├── diabetes.csv
├── Train.ipynb
├── diabetes_pipeline.pkl
├── requirements.txt
└── README.md
```

## Installation and Setup

### Step 1: Clone the repository

Clone this GitHub repository and open the project directory.

### Step 2: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 3: Train and save the model

```bash
jupyter nbconvert --to notebook --execute --inplace Train.ipynb
```

This generates the diabetes_pipeline.pkl file.

### Step 4: Start the FastAPI server

```bash
python -m uvicorn app:app --reload
```

### Step 5: Open Swagger UI

Open the local FastAPI documentation in your browser:

```text
http://127.0.0.1:8000/docs
```

## Sample API Request

```json
{
    "Pregnancies": 2,
    "Glucose": 120,
    "BloodPressure": 70,
    "SkinThickness": 20,
    "Insulin": 79,
    "BMI": 25.6,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 30
}
```

## Key Features

- Binary classification
- Data preprocessing
- Feature standardization
- Machine learning pipeline
- Model serialization
- REST API integration
- Interactive API documentation
- Real-time prediction requests

## Future Enhancements

- Prevent data leakage by integrating imputation into the pipeline.
- Compare multiple classification algorithms.
- Implement Random Forest and ensemble learning.
- Perform hyperparameter tuning using GridSearchCV.
- Evaluate precision, recall, F1-score and ROC-AUC.
- Develop a Streamlit user interface.
- Deploy the application on a cloud platform.
- Improve model generalization.

## Disclaimer

This project is developed for educational and machine learning
demonstration purposes only. It is not a substitute for
professional medical diagnosis.

## Conclusion

This project demonstrates an end-to-end machine learning
workflow, including data preprocessing, model training,
evaluation, model serialization and REST API integration
using FastAPI.
