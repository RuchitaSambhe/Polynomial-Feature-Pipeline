# Polynomial Feature Pipeline

## Project Overview
This project demonstrates a Machine Learning pipeline using Polynomial Features to improve the performance of a classification model. It uses the Wine dataset from Scikit-learn to compare a baseline Logistic Regression model with a Polynomial Features-based Logistic Regression model.

## Objectives
- Load and explore the Wine dataset.
- Split the dataset into training and testing sets.
- Build a baseline Logistic Regression pipeline.
- Apply Polynomial Features to generate additional features.
- Compare model performance using accuracy and cross-validation.
- Evaluate the model using a classification report.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn

## Project Structure
```text
Polynomial_Feature_Pipeline/
│
├── polynomial_pipeline.py
└── README.md
```

## Machine Learning Workflow
1. Load the Wine dataset.
2. Split the data into training and testing sets.
3. Apply StandardScaler to the baseline model.
4. Train the baseline Logistic Regression model.
5. Generate polynomial features using degree 2.
6. Scale the polynomial features.
7. Train the Polynomial Logistic Regression model.
8. Compare accuracy and 5-fold cross-validation scores.
9. Display the classification report.

## How to Run the Project

### 1. Clone the Repository
```bash
git clone https://github.com/USERNAME/Polynomial-Feature-Pipeline.git
```

### 2. Open the Project Folder
```bash
cd Polynomial-Feature-Pipeline
```

### 3. Install Required Libraries
```bash
pip install pandas numpy scikit-learn
```

### 4. Run the Python File
```bash
python polynomial_pipeline.py
```

## Model Evaluation
The project evaluates the models using:
- Test Accuracy
- 5-Fold Cross-Validation
- Classification Report
- Precision
- Recall
- F1-Score

## Dataset
The project uses the built-in Wine dataset provided by Scikit-learn. It contains chemical analysis measurements of wines belonging to three different classes.

## Conclusion
This project demonstrates how Polynomial Features can be used in a Machine Learning pipeline to capture nonlinear relationships between input features and improve classification performance.
