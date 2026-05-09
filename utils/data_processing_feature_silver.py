import os
from pyspark.sql.functions import col, regexp_replace, when, split, trim, lower
from pyspark.sql.types import IntegerType, FloatType, DateType


def process_attributes_silver(df):
    """
    Cleans the Attributes table: handles dirty Age, Occupation placeholders, and removes PII.
    """
    # 1. Clean Age (remove non-numeric noise, cast to int, filter range)
    df = df.withColumn(
        "Age", regexp_replace(col("Age"), r"[^0-9]", "").cast(IntegerType())
    )
    df = df.withColumn(
        "Age",
        when((col("Age") >= 18) & (col("Age") <= 100), col("Age")).otherwise(None),
    )

    # 2. Clean Occupation (handle '_______' placeholder)
    df = df.withColumn(
        "Occupation",
        when(col("Occupation") == "_______", None).otherwise(col("Occupation")),
    )

    # 3. PII Removal (Drop Name and SSN)
    df = df.drop("Name", "SSN")

    return df


def process_financials_silver(df):
    """
    Cleans the Financials table: sanitizes numeric strings, handles Credit_Mix, and parses time strings.
    """
    # 1. Sanitize Numeric Columns (Annual_Income, Outstanding_Debt, etc.)
    # Removing underscores and any other non-numeric characters except the decimal point
    numeric_cols = [
        "Annual_Income",
        "Num_of_Loan",
        "Num_of_Delayed_Payment",
        "Changed_Credit_Limit",
        "Outstanding_Debt",
        "Amount_invested_monthly",
        "Monthly_Balance",
    ]
    for c in numeric_cols:
        df = df.withColumn(
            c, regexp_replace(col(c), r"[^0-9.\-]", "").cast(FloatType())
        )
        df = df.withColumn(c, when(col(c) < 0, None).otherwise(col(c)))

    # 2. Clean Credit_Mix (handle '_' placeholder)
    df = df.withColumn(
        # if the column is '_', replace it with None, otherwise keep it as it is
        "Credit_Mix",
        when(col("Credit_Mix") == "_", None).otherwise(col("Credit_Mix")),
    )

    # 3. Parse Credit_History_Age (e.g., "22 Years and 1 Months" -> Total Months)
    # Using regex to extract numbers
    df = df.withColumn(
        "years",
        regexp_replace(
            split(col("Credit_History_Age"), "Years")[0], r"[^0-9]", ""
        ).cast(IntegerType()),
    )
    df = df.withColumn(
        "months",
        regexp_replace(split(col("Credit_History_Age"), "and")[1], r"[^0-9]", "").cast(
            IntegerType()
        ),
    )

    # Calculate Credit_History_Months by converting years to months and adding months
    df = df.withColumn(
        "Credit_History_Months",
        (when(col("years").isNotNull(), col("years")).otherwise(0) * 12)
        + (when(col("months").isNotNull(), col("months")).otherwise(0)),
    )

    # Drop intermediate columns and the original dirty credit history age string
    df = df.drop("years", "months", "Credit_History_Age")

    return df


def process_clickstream_silver(df):
    """
    Ensures clickstream behavioral features are correctly typed.
    """
    # Cast all fe_X columns to Float
    for i in range(1, 21):
        col_name = f"fe_{i}"
        df = df.withColumn(col_name, col(col_name).cast(FloatType()))

    return df


def process_feature_silver_table(
    snapshot_date_str, bronze_directory, silver_directory, spark
):
    """
    Main entry point for Silver feature processing.
    """
    tables = ["attributes", "clickstream", "financials"]
    silver_dfs = {}

    for table in tables:
        # 1. Load from Bronze
        partition_name = f"bronze_{table}_{snapshot_date_str.replace('-', '_')}.csv"
        bronze_path = os.path.join(bronze_directory, table, partition_name)

        if not os.path.exists(bronze_path):
            print(
                f"Skipping Silver for {table}: Bronze file not found at {bronze_path}"
            )
            continue

        df = spark.read.csv(bronze_path, header=True, inferSchema=True)

        # 2. Apply cleaning logic
        if table == "attributes":
            df = process_attributes_silver(df)
        elif table == "financials":
            df = process_financials_silver(df)
        elif table == "clickstream":
            df = process_clickstream_silver(df)

        # 2.5 Standardize Customer_ID for consistent joins
        df = df.withColumn("Customer_ID", lower(trim(col("Customer_ID"))))

        # 3. Save to Silver (using Parquet for better performance)
        target_dir = os.path.join(silver_directory, table)
        os.makedirs(target_dir, exist_ok=True)

        target_file = f"silver_{table}_{snapshot_date_str.replace('-', '_')}.parquet"
        target_path = os.path.join(target_dir, target_file)

        df.write.mode("overwrite").parquet(target_path)
        print(f"Saved Silver {table} to: {target_path}")

        silver_dfs[table] = df

    return silver_dfs
