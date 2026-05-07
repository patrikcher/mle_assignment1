import os
import pandas as pd
import pyspark
from datetime import datetime
from pyspark.sql.functions import col


def process_feature_bronze_table(snapshot_date_str, bronze_directory, spark):
    """
    Ingests raw feature CSVs and saves them to the Bronze layer of the Feature Store.
    Filters by snapshot_date to create date-partitioned files.
    """
    # 1. Define source file paths
    sources = {
        "clickstream": "data/feature_clickstream.csv",
        "attributes": "data/features_attributes.csv",
        "financials": "data/features_financials.csv",
    }

    bronze_dfs = {}

    for table_name, file_path in sources.items():
        # 2. Load and filter the raw data
        df = spark.read.csv(file_path, header=True, inferSchema=True).filter(
            col("snapshot_date") == snapshot_date_str
        )

        # 3. Save to Bronze directory (partitioned by table and date)
        partition_name = (
            f"bronze_{table_name}_{snapshot_date_str.replace('-', '_')}.csv"
        )
        table_dir = os.path.join(bronze_directory, table_name)
        filepath = os.path.join(table_dir, partition_name)

        # Ensure sub-directory exists
        os.makedirs(table_dir, exist_ok=True)

        # Save if data exists for this snapshot
        count = df.count()
        if count > 0:
            df.coalesce(1).write.mode("overwrite").option("header", "true").csv(
                filepath
            )
            print(f"Saved {table_name} Bronze to: {filepath} (Count: {count})")
        else:
            print(f"Skipped {table_name}: No data for date {snapshot_date_str}")

        bronze_dfs[table_name] = df

    return bronze_dfs
