
from huggingface_hub import HfApi, create_repo
from google.colab import userdata
import os

# --- Configuration ---
HF_TOKEN = userdata.get('HF_TOKEN') # Your Hugging Face token from Colab secrets
HF_USERNAME = "anishacath" # Replace with your Hugging Face username
HF_SPACE_NAME = "wellness-tourism-predictor" # Desired name for your Hugging Face Space

SPACE_ID = f"{HF_USERNAME}/{HF_SPACE_NAME}"
LOCAL_DEPLOYMENT_PATH = "tourism_project/deployment"

# --- Initialize HfApi ---
hf_api = HfApi(token=HF_TOKEN)

# --- Create Hugging Face Space (if it doesn't exist) ---
try:
    create_repo(repo_id=SPACE_ID, repo_type="space", space_sdk="streamlit", private=False, token=HF_TOKEN)
    print(f"Hugging Face Space '{SPACE_ID}' created successfully or already exists.")
except Exception as e:
    print(f"Error creating/checking Hugging Face Space: {e}")
    # Depending on the error, you might want to exit or continue if it's just 'already exists'

# --- Upload Files to Space ---
print(f"\nUploading files from '{LOCAL_DEPLOYMENT_PATH}' to Hugging Face Space '{SPACE_ID}'...")
try:
    # Using upload_folder to push the entire directory
    hf_api.upload_folder(
        folder_path=LOCAL_DEPLOYMENT_PATH,
        repo_id=SPACE_ID,
        repo_type="space",
        token=HF_TOKEN,
        commit_message="Deploy Streamlit app and model"
    )
    print(f"Successfully uploaded deployment files to Hugging Face Space: https://huggingface.co/spaces/{SPACE_ID}")
    print("Your Streamlit app should be live shortly!")
except Exception as e:
    print(f"Error uploading files to Hugging Face Space: {e}")

