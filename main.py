import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import random
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import pprint
import pyspark
import pyspark.sql.functions as F

from pyspark.sql.functions import col
from pyspark.sql.types import StringType, IntegerType, FloatType, DateType

import utils.data_processing_bronze_table
import utils.data_processing_silver_table
import utils.data_processing_gold_table
import utils.data_processing_feature_bronze
import utils.data_processing_feature_silver
import utils.data_processing_feature_gold


# Initialize SparkSession
spark = pyspark.sql.SparkSession.builder \
    .appName("dev") \
    .master("local[*]") \
    .getOrCreate()

# Set log level to ERROR to hide warnings
spark.sparkContext.setLogLevel("ERROR")

# set up config
snapshot_date_str = "2023-01-01"

start_date_str = "2023-01-01"
end_date_str = "2024-12-01"

# generate list of dates to process
def generate_first_of_month_dates(start_date_str, end_date_str):
    # Convert the date strings to datetime objects
    start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
    end_date = datetime.strptime(end_date_str, "%Y-%m-%d")
    
    # List to store the first of month dates
    first_of_month_dates = []

    # Start from the first of the month of the start_date
    current_date = datetime(start_date.year, start_date.month, 1)

    while current_date <= end_date:
        # Append the date in yyyy-mm-dd format
        first_of_month_dates.append(current_date.strftime("%Y-%m-%d"))
        
        # Move to the first of the next month
        if current_date.month == 12:
            current_date = datetime(current_date.year + 1, 1, 1)
        else:
            current_date = datetime(current_date.year, current_date.month + 1, 1)

    return first_of_month_dates

dates_str_lst = generate_first_of_month_dates(start_date_str, end_date_str)
print(dates_str_lst)

# --- BRONZE LAYER ---
bronze_lms_directory = "datamart/bronze/lms/"
bronze_features_directory = "datamart/bronze/features/"

for d in [bronze_lms_directory, bronze_features_directory]:
    if not os.path.exists(d):
        os.makedirs(d)

for date_str in dates_str_lst:
    print(f"\n--- Processing Bronze for {date_str} ---")
    utils.data_processing_bronze_table.process_bronze_table(date_str, bronze_lms_directory, spark)
    utils.data_processing_feature_bronze.process_feature_bronze_table(date_str, bronze_features_directory, spark)


# --- SILVER LAYER ---
silver_loan_daily_directory = "datamart/silver/loan_daily/"
silver_features_directory = "datamart/silver/features/"

for d in [silver_loan_daily_directory, silver_features_directory]:
    if not os.path.exists(d):
        os.makedirs(d)

for date_str in dates_str_lst:
    print(f"\n--- Processing Silver for {date_str} ---")
    # Silver Label Store
    utils.data_processing_silver_table.process_silver_table(date_str, bronze_lms_directory, silver_loan_daily_directory, spark)
    # Silver Feature Store
    utils.data_processing_feature_silver.process_feature_silver_table(date_str, bronze_features_directory, silver_features_directory, spark)


# --- GOLD LAYER (LABELS ONLY FOR NOW) ---
gold_label_store_directory = "datamart/gold/label_store/"
gold_features_directory = "datamart/gold/features/"

for d in [gold_label_store_directory, gold_features_directory]:
    if not os.path.exists(d):
        os.makedirs(d)

for date_str in dates_str_lst:
    print(f"\n--- Processing Gold for {date_str} ---")
    # Gold Label Store
    utils.data_processing_gold_table.process_labels_gold_table(date_str, silver_loan_daily_directory, gold_label_store_directory, spark, dpd = 30, mob = 6)
    # Gold Feature Store
    utils.data_processing_feature_gold.process_feature_gold_table(date_str, silver_features_directory, gold_features_directory, spark)


# Final Check
folder_path = gold_label_store_directory
files_list = [folder_path+os.path.basename(f) for f in glob.glob(os.path.join(folder_path, '*'))]
if files_list:
    df = spark.read.option("header", "true").parquet(*files_list)
    print("\nFinal Gold Label Store Count:", df.count())
    df.show(5)

# Final Check Features
folder_path = gold_features_directory
files_list = [folder_path+os.path.basename(f) for f in glob.glob(os.path.join(folder_path, '*'))]
if files_list:
    df_feat = spark.read.option("header", "true").parquet(*files_list)
    print("\nFinal Gold Feature Store Count:", df_feat.count())
    df_feat.select("Customer_ID", "snapshot_date", "Age", "Annual_Income", "fe_1").show(5)
