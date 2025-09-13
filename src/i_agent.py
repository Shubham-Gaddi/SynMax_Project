"""
I Agent CLI
Entry point for chat-based agent
Handles user interaction and orchestrates modules
"""
import sys
import os
from data_handler import DataManager
from dotenv import load_dotenv
import openai
import requests

# Load API key from .env
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")
MODEL = "gpt-4.1-nano"
DATASET_URL = "https://drive.google.com/file/d/109vhmnSLN3oofjFdyb58l_rUZRa0d6C8/view?usp=drivesdk"

# Download dataset from Google Drive if not present

def download_dataset_if_needed(data_dir):
    files = [f for f in os.listdir(data_dir) if f.endswith(('.parquet', '.csv'))]
    if files:
        return os.path.join(data_dir, files[0])
    print("No local dataset found. Downloading from Google Drive...")
    file_id = DATASET_URL.split('/d/')[1].split('/')[0]
    download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    local_path = os.path.join(data_dir, f"dataset_{file_id}.parquet")
    response = requests.get(download_url, stream=True)
    if response.status_code == 200:
        with open(local_path, 'wb') as f:
            f.write(response.content)
        print(f"Downloaded dataset to {local_path}")
        return local_path
    else:
        print("Failed to download dataset.")
        sys.exit(1)


def ask_llm(question, context):
    prompt = f"You are a data analysis agent.\nContext: {context}\nQuestion: {question}\nAnswer with concise results and supporting evidence."
    response = openai.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512
    )
    return response.choices[0].message.content


def main():
    print("=== I Agent CLI ===")
    print("This agent will ingest a dataset and answer your questions using LLMs.")
    data_dir = "data"
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    dataset_path = download_dataset_if_needed(data_dir)
    data_manager = DataManager(data_dir=data_dir)
    dataset_loaded = data_manager.load_dataset(dataset_path)
    if not dataset_loaded:
        print("No dataset loaded. Please add a .parquet or .csv file to the data directory.")
        sys.exit(1)
    print("Dataset loaded successfully.")
    print("Schema:")
    for col, info in data_manager.get_schema().items():
        print(f"  {col}: {info}")
    print("Missing value summary:")
    print(data_manager.get_missing_summary())

    # CLI loop for analysis and LLM
    while True:
        question = input("\nAsk a question (or 'exit'): ")
        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        # Basic pattern recognition
        if "cluster" in question:
            result = data_manager.find_clusters()
            print("\n[Pattern Recognition: Clustering]")
            print(result)
        elif "correlation" in question:
            result = data_manager.find_correlations()
            print("\n[Pattern Recognition: Correlations]")
            print(result)
        elif "anomal" in question or "outlier" in question:
            result = data_manager.detect_anomalies()
            print("\n[Anomaly Detection]")
            print(result)
        elif "cause" in question or "why" in question:
            result = data_manager.causal_hypothesis()
            print("\n[Causal Reasoning]")
            print(result)
        else:
            # Prepare context for LLM
            context = {
                "schema": data_manager.get_schema(),
                "missing_summary": data_manager.get_missing_summary()
            }
            answer = ask_llm(question, context)
            print(f"\nAgent Answer:\n{answer}")

if __name__ == "__main__":
    main()
