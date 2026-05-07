import os
from pyspark.sql.functions import col

def process_feature_gold_table(snapshot_date_str, silver_features_directory, gold_features_directory, spark):
    """
    Combines the silver feature tables (attributes, financials, clickstream)
    into a single denormalized Gold Feature Store table for machine learning.
    """
    date_suffix = snapshot_date_str.replace('-', '_')
    
    # 1. Define paths for the 3 silver tables
    attr_path = os.path.join(silver_features_directory, "attributes", f"silver_attributes_{date_suffix}.parquet")
    fin_path = os.path.join(silver_features_directory, "financials", f"silver_financials_{date_suffix}.parquet")
    click_path = os.path.join(silver_features_directory, "clickstream", f"silver_clickstream_{date_suffix}.parquet")
    
    # Check if files exist before reading
    if not (os.path.exists(attr_path) and os.path.exists(fin_path) and os.path.exists(click_path)):
        print(f"Skipping Gold Feature processing for {snapshot_date_str}: Missing Silver files.")
        return None
        
    # 2. Read DataFrames
    attr_df = spark.read.parquet(attr_path)
    fin_df = spark.read.parquet(fin_path)
    click_df = spark.read.parquet(click_path)
    
    # 3. Join DataFrames
    # Joining on both Customer_ID and snapshot_date to avoid duplicate columns
    join_cols = ["Customer_ID", "snapshot_date"]
    
    combined_df = attr_df.join(fin_df, on=join_cols, how="inner") \
                         .join(click_df, on=join_cols, how="inner")
                         
    # 4. Impute Nulls
    # Categorical imputation
    cat_cols = ["Occupation", "Credit_Mix"]
    # Check if columns exist in df before filling (just to be safe)
    existing_cols = combined_df.columns
    cat_cols = [c for c in cat_cols if c in existing_cols]
    if cat_cols:
        combined_df = combined_df.fillna("Unknown", subset=cat_cols)
    
    # Numerical imputation
    # We fill with -1.0 to easily distinguish missing values for tree-based models like XGBoost
    num_cols = ["Age", "Annual_Income", "Num_of_Loan", "Num_of_Delayed_Payment", 
                "Changed_Credit_Limit", "Outstanding_Debt", "Amount_invested_monthly", 
                "Monthly_Balance", "Credit_History_Months"]
    num_cols = [c for c in num_cols if c in existing_cols]
    if num_cols:
        combined_df = combined_df.fillna(-1.0, subset=num_cols) 
    
    # 5. Save to Gold directory
    target_file = f"gold_features_{date_suffix}.parquet"
    target_path = os.path.join(gold_features_directory, target_file)
    
    combined_df.write.mode("overwrite").parquet(target_path)
    print(f"Saved Gold Features to: {target_path} (row count: {combined_df.count()})")
    
    return combined_df
