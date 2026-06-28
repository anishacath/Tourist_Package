
import pandas as pd
from datasets import Dataset, load_dataset
from huggingface_hub import HfApi
from sklearn.model_selection import train_test_split
import os

# --- Configuration ---
HF_TOKEN = os.environ.get('HF_TOKEN') # Get token from environment variable
HF_USERNAME = "anishacath" # Replace with your Hugging Face username
HF_DATASET_NAME = "tourism_customer_data"

repo_id = f"{HF_USERNAME}/{HF_DATASET_NAME}"

# --- 1. Load Data and Initial Cleaning ---
print("Loading tourism.csv...")
df = pd.read_csv('tourism_project/tourism.csv')

if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])
    print("Dropped 'Unnamed: 0' column.")

# --- 2. Push Full Dataset to Hugging Face Hub ---
hf_api = HfApi()
print(f"Creating/checking dataset repo: {repo_id}")
hf_api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, token=HF_TOKEN, exist_ok=True)

hf_dataset = Dataset.from_pandas(df)
print("Pushing full dataset to Hugging Face Hub...")
hf_dataset.push_to_hub(repo_id=repo_id, token=HF_TOKEN, commit_message="Initial dataset upload")
print(f"Full dataset pushed to: https://huggingface.co/datasets/{repo_id}")

# --- 3. Split Data into Training and Testing Sets ---
X = df.drop('ProdTaken', axis=1)
y = df['ProdTaken']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

train_df = pd.concat([X_train, y_train], axis=1)
test_df = pd.concat([X_test, y_test], axis=1)

# Create data directory if it doesn't exist for local saves
os.makedirs('tourism_project/data', exist_ok=True)

# Save splits locally for potential debugging or subsequent steps
train_df.to_csv('tourism_project/data/train.csv', index=False)
test_df.to_csv('tourism_project/data/test.csv', index=False)
print("Train and test datasets saved locally.")

# --- 4. Upload Train and Test Splits to Hugging Face Hub ---
print(f"Uploading train and test splits to {repo_id}...")

hf_train_dataset = Dataset.from_pandas(train_df)
hf_test_dataset = Dataset.from_pandas(test_df)

hf_train_dataset.push_to_hub(repo_id=repo_id, split="train", token=HF_TOKEN, commit_message="Add train split")
hf_test_dataset.push_to_hub(repo_id=repo_id, split="test", token=HF_TOKEN, commit_message="Add test split")

print(f"Train and test splits uploaded to: https://huggingface.co/datasets/{repo_id}")
print("Data registration and splitting complete.")
