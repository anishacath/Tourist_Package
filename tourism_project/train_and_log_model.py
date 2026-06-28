
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn
import os

# --- Configuration ---
HF_TOKEN = os.environ.get('HF_TOKEN') # Get token from environment variable
HF_USERNAME = "anishacath" # Replace with your Hugging Face username
HF_DATASET_NAME = "tourism_customer_data"

repo_id = f"{HF_USERNAME}/{HF_DATASET_NAME}"

# Configure MLflow
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("DecisionTree_Model_Tuning")

print("MLflow tracking URI set to: ", mlflow.get_tracking_uri())
print("MLflow experiment set to: ", mlflow.get_experiment_by_name("DecisionTree_Model_Tuning").name)

# --- 1. Load Data ---
print(f"Loading train and test datasets from {repo_id}...")
hf_train_dataset = load_dataset(repo_id, split="train", token=HF_TOKEN)
hf_test_dataset = load_dataset(repo_id, split="test", token=HF_TOKEN)

train_df = hf_train_dataset.to_pandas()
test_df = hf_test_dataset.to_pandas()

X_train = train_df.drop('ProdTaken', axis=1)
y_train = train_df['ProdTaken']
X_test = test_df.drop('ProdTaken', axis=1)
y_test = test_df['ProdTaken']

print("Train and test datasets loaded.")

# --- 2. Preprocessing Setup ---
numerical_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X_train.select_dtypes(include=['object']).columns.tolist()

# Exclude 'CustomerID' from features if it exists and is not predictive
if 'CustomerID' in numerical_features:
    numerical_features.remove('CustomerID')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough' # Keep other columns if any, like CustomerID
)

print("Preprocessing pipeline created.")

# --- 3. Model Training and Hyperparameter Tuning with MLflow ---
with mlflow.start_run(run_name="Tuned Decision Tree Workflow") as run:
    print("Starting MLflow run...")
    # Create the Decision Tree Classifier pipeline
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(random_state=42))
    ])

    # Define the parameter grid for DecisionTreeClassifier
    param_grid = {
        'classifier__max_depth': [None, 5, 10, 15, 20],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__min_samples_leaf': [1, 2, 4],
        'classifier__criterion': ['gini', 'entropy']
    }

    # Initialize GridSearchCV
    grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=0)

    print("Performing GridSearchCV for Decision Tree Classifier...")
    grid_search.fit(X_train, y_train)
    print("GridSearchCV complete.")

    # Get the best parameters and best score
    best_params_dt = grid_search.best_params_
    best_score_dt = grid_search.best_score_
    best_dt_model = grid_search.best_estimator_

    print(f"Best Parameters for Decision Tree: {best_params_dt}")
    print(f"Best Cross-validation Accuracy for Decision Tree: {best_score_dt:.4f}")

    # Log the best parameters found by GridSearchCV
    mlflow.log_params(best_params_dt)

    # Log the best cross-validation accuracy
    mlflow.log_metric("cross_val_accuracy", best_score_dt)

    # Make predictions on the test set using the best model
    y_test_pred_tuned = best_dt_model.predict(X_test)

    # Evaluate the best model on the test set
    test_accuracy_tuned = accuracy_score(y_test, y_test_pred_tuned)
    mlflow.log_metric("test_accuracy", test_accuracy_tuned)

    print(f"Test Accuracy of Tuned Decision Tree Classifier: {test_accuracy_tuned:.4f}")

    # Log the tuned model
    # skops_trusted_types is necessary for mlflow.sklearn.log_model with ColumnTransformer
    mlflow.sklearn.log_model(
        best_dt_model,
        artifact_path="tuned_decision_tree_model", # Using artifact_path as name is deprecated
        name="tuned_decision_tree_model", # Use 'name' parameter for model name
        skops_trusted_types=['sklearn.compose._column_transformer._RemainderColsList']
    )

    print(f"MLflow Run ID: {run.info.run_id}")
    print("Model training and logging complete.")

print("Script finished.")
