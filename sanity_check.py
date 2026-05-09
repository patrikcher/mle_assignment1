import os
import glob
from pyspark.sql import SparkSession
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from pyspark.sql.functions import col as F_col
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

# 2. Point-in-Time (PIT) Join
# features.snapshot_date  = loan application/origination month  (safe to use)
# labels.loan_start_date  = same origination month              (join key)
# labels.snapshot_date    = MOB=6 observation date (~6 months future) ← must NOT enter X
print("Joining Features and Labels...")

df_merged_spark = (
    df_features.alias("f")
    .join(
        df_labels.alias("l"),
        on=(F_col("f.Customer_ID") == F_col("l.Customer_ID"))
        & (F_col("f.snapshot_date") == F_col("l.loan_start_date")),
        how="inner",
    )
    .drop(
        # Drop label-side duplicates that would otherwise leak future information into X:
        #   l.snapshot_date → the MOB=6 observation date (~6 months in the future)
        #   l.Customer_ID   → duplicate of f.Customer_ID
        F_col("l.snapshot_date"),
        F_col("l.Customer_ID"),
    )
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

# Save application date for Out-Of-Time validation split
df_merged["loan_start_date"] = pd.to_datetime(df_merged["loan_start_date"])

# Exhaustive list of ID / temporal / target columns that must never appear in X.
# Note: after the Spark join above, l.snapshot_date and l.Customer_ID are already
# dropped at the Spark level, so this list is a final safety net.
cols_to_drop = [
    "Customer_ID",  # loan applicant identifier
    "loan_id",  # loan identifier
    "snapshot_date",  # feature observation date (origination month)
    "loan_start_date",  # loan origination date — used only for OOT split
    "label_def",  # human-readable label description
    "label",  # TARGET — kept in y, must not be in X
]
X = df_merged.drop(columns=[c for c in cols_to_drop if c in df_merged.columns])
y = df_merged["label"]

# 5. Out-of-Time Train/Test Split
# We train on historical data (2023) and validate on future data (2024 onwards)
# CRITICAL: We split BEFORE encoding to prevent Train-Test Contamination.
split_date = pd.to_datetime("2024-01-01")
train_mask = df_merged["loan_start_date"] < split_date
test_mask = df_merged["loan_start_date"] >= split_date

X_train, y_train = X[train_mask].copy(), y[train_mask].copy()
X_test, y_test = X[test_mask].copy(), y[test_mask].copy()

# One-hot encode string/categorical columns so Logistic Regression doesn't crash
categorical_cols = X_train.select_dtypes(include=["object", "string"]).columns.tolist()
if categorical_cols:
    for col in categorical_cols:
        # Extract categories strictly from the training set to prevent leakage
        train_cats = X_train[col].astype('category').cat.categories
        X_train[col] = pd.Categorical(X_train[col], categories=train_cats)
        X_test[col] = pd.Categorical(X_test[col], categories=train_cats)
        
    X_train = pd.get_dummies(X_train, columns=categorical_cols, drop_first=True)
    X_test = pd.get_dummies(X_test, columns=categorical_cols, drop_first=True)

print(f"Train Size (before {split_date.date()}): {len(X_train)}")
print(f"Test Size (after {split_date.date()}): {len(X_test)}")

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
