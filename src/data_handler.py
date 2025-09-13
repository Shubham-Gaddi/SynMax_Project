# DataManager: Handles dataset ingestion, schema inference, missing value handling
import pandas as pd
import os
from typing import Optional, Dict, Any

class DataManager:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.data = None
        self.schema = None
        self.file_path = None

    def load_dataset(self, file_path: Optional[str] = None) -> bool:
        """
        Load a dataset from a local path (.parquet, .csv).
        """
        if not file_path:
            # Find first .parquet or .csv file in data_dir
            files = [f for f in os.listdir(self.data_dir) if f.endswith(('.parquet', '.csv'))]
            if not files:
                print("No dataset file found in data directory.")
                return False
            file_path = os.path.join(self.data_dir, files[0])
        self.file_path = file_path
        try:
            if file_path.endswith('.parquet'):
                self.data = pd.read_parquet(file_path)
            elif file_path.endswith('.csv'):
                self.data = pd.read_csv(file_path)
            else:
                print("Unsupported file type.")
                return False
            print(f"Loaded dataset: {file_path}")
            self._infer_schema()
            return True
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return False

    def _infer_schema(self):
        """
        Infer schema and missing value stats for the loaded dataset.
        """
        if self.data is None:
            self.schema = None
            return
        schema = {}
        for col in self.data.columns:
            col_data = self.data[col]
            schema[col] = {
                'dtype': str(col_data.dtype),
                'non_null_count': int(col_data.count()),
                'null_count': int(col_data.isnull().sum()),
                'null_percentage': round(col_data.isnull().mean() * 100, 2)
            }
        self.schema = schema

    def get_schema(self) -> Dict[str, Any]:
        return self.schema if self.schema else {}

    def get_missing_summary(self) -> Dict[str, Any]:
        if self.data is None:
            return {}
        total_missing = int(self.data.isnull().sum().sum())
        columns_with_missing = [col for col in self.data.columns if self.data[col].isnull().any()]
        rows_with_missing = int(self.data.isnull().any(axis=1).sum())
        return {
            'total_missing_cells': total_missing,
            'columns_with_missing': columns_with_missing,
            'rows_with_missing': rows_with_missing
        }

    def find_clusters(self) -> dict:
        """
        Example: Find clusters using k-means (for numeric columns only)
        Returns cluster labels and centroids
        """
        if self.data is None:
            return {"error": "No data loaded."}
        from sklearn.cluster import KMeans
        import numpy as np
        numeric_cols = [col for col in self.data.columns if pd.api.types.is_numeric_dtype(self.data[col])]
        if not numeric_cols:
            return {"error": "No numeric columns for clustering."}
        X = self.data[numeric_cols].dropna()
        if len(X) < 2:
            return {"error": "Not enough data for clustering."}
        kmeans = KMeans(n_clusters=min(3, len(X)), random_state=42)
        labels = kmeans.fit_predict(X)
        return {
            "labels": labels.tolist(),
            "centroids": kmeans.cluster_centers_.tolist(),
            "columns": numeric_cols
        }

    def find_correlations(self) -> dict:
        """
        Find correlations between numeric columns
        """
        if self.data is None:
            return {"error": "No data loaded."}
        numeric_cols = [col for col in self.data.columns if pd.api.types.is_numeric_dtype(self.data[col])]
        if not numeric_cols:
            return {"error": "No numeric columns for correlation."}
        corr = self.data[numeric_cols].corr()
        return corr.to_dict()

    def detect_anomalies(self) -> dict:
        """
        Detect outliers using z-score for numeric columns
        """
        if self.data is None:
            return {"error": "No data loaded."}
        result = {}
        for col in self.data.columns:
            if pd.api.types.is_numeric_dtype(self.data[col]):
                vals = self.data[col].dropna()
                z = (vals - vals.mean()) / vals.std()
                outliers = vals[abs(z) > 3]
                result[col] = outliers.tolist()
        return result

    def causal_hypothesis(self) -> dict:
        """
        Placeholder: Suggest plausible causes for observed relationships
        """
        # In practice, this would use domain knowledge or LLM
        return {"note": "Causal reasoning is handled by LLM based on context and evidence."}

    def get_missing_summary(self) -> Dict[str, Any]:
        if self.data is None:
            return {}
        total_missing = int(self.data.isnull().sum().sum())
        columns_with_missing = [col for col in self.data.columns if self.data[col].isnull().any()]
        rows_with_missing = int(self.data.isnull().any(axis=1).sum())
        return {
            'total_missing_cells': total_missing,
            'columns_with_missing': columns_with_missing,
            'rows_with_missing': rows_with_missing
        }

# -------------------------------
# Function: clean_data
# -------------------------------
def clean_data(df):
    """
    Cleans the dataset by handling missing values.

    Parameters:
    - df (DataFrame): The dataset to clean.

    Returns:
    - DataFrame: Cleaned dataset.

    Strategy:
    - Numeric columns: fill missing values with median.
    - Categorical columns: fill missing values with mode.
    """
    for col in df.columns:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col].fillna(df[col].median(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
    print("Missing values handled.")
    return df

# -------------------------------
# Function: summarize_data
# -------------------------------
def summarize_data(df):
    """
    Prints a summary of the dataset.

    Parameters:
    - df (DataFrame): The dataset to summarize.
    """
    print("\n--- Dataset Summary ---")
    print(f"Shape: {df.shape}")
    print("\nColumn Types:")
    print(df.dtypes)
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nDescriptive Statistics:")
    print(df.describe(include='all'))

# -------------------------------
# Main Execution Block
# -------------------------------
if __name__ == "__main__":
    # Google Drive shareable link to the dataset
    shareable_link = "https://drive.google.com/file/d/109vhmnSLN3oofjFdyb58l_rUZRa0d6C8/view?usp=drivesdk  "
    local_filename = "dataset.parquet"

    # Download the file only if it doesn't already exist
    if not os.path.exists(local_filename):
        download_from_google_drive(shareable_link, local_filename)

    # Load, clean, and summarize the dataset
    df = load_parquet_file(local_filename)
    if df is not None:
        df = clean_data(df)
        summarize_data(df)