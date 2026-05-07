import os
import glob
from pyspark.sql import SparkSession
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

print("Starting Sanity Check...")

# Initialize SparkSession (just like in main.py)
spark = SparkSession.builder.appName("sanity_check").master("local[*]").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# 1. Read Gold Features and Labels using PySpark
feature_dir = "datamart/gold/features/"
label_dir = "datamart/gold/label_store/"

feature_files = (
    [
        os.path.join(feature_dir, f)
        for f in os.listdir(feature_dir)
        if f.endswith(".parquet")
    ]
    if os.path.exists(feature_dir)
    else []
)
label_files = (
    [
        os.path.join(label_dir, f)
        for f in os.listdir(label_dir)
        if f.endswith(".parquet")
    ]
    if os.path.exists(label_dir)
    else []
)

if not feature_files or not label_files:
    print(
        "Error: Missing Gold Parquet files. Have you run main.py inside your container yet to generate the data?"
    )
    exit(1)

print("Loading data via PySpark...")
df_features = spark.read.parquet(*feature_files)
df_labels = spark.read.parquet(*label_files)

# 2. Join on Customer_ID only
print("Joining Features and Labels...")
# The snapshot_date in Features is the application date.
# The snapshot_date in Labels is 6 months later (when mob == 6).
# So we must join ONLY on Customer_ID!
df_merged_spark = df_features.alias("f").join(
    df_labels.alias("l"), on="Customer_ID", how="inner"
)
print(
    f"Merged Dataset Shape in Spark: ({df_merged_spark.count()}, {len(df_merged_spark.columns)})"
)

# 3. Convert to Pandas for sklearn
print("Converting to Pandas for ML training...")
df_merged = df_merged_spark.toPandas()

if df_merged.empty:
    print("Error: Joined dataset is empty. Check your Customer_IDs and snapshot_dates.")
    exit(1)

# 4. Prepare data for sklearn (Handle Categoricals & Drop IDs)
print("Preparing data for ML...")
cols_to_drop = ["Customer_ID", "snapshot_date", "loan_id", "label_def", "label"]
X = df_merged.drop(columns=[col for col in cols_to_drop if col in df_merged.columns])
y = df_merged["label"]

# One-hot encode string/categorical columns so Logistic Regression doesn't crash
categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
if categorical_cols:
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# 5. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train Logistic Regression Model
print("Training Logistic Regression Model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 7. Evaluate
preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)

print("\n--- SANITY CHECK SUCCESSFUL! ---")
print("Features and Labels joined successfully.")
print("Nulls and Strings handled correctly.")
print("Model trained without crashing.")
print(f"Quick Baseline Accuracy: {acc:.4f}")
print("The Gold Feature Store is Machine Learning compatible!")
