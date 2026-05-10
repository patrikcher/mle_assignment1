# Executive Report: The Credit Risk Data Pipeline & Feature Store

**To:** Project Stakeholders (Technical & Non-Technical)  
**Subject:** Building a Reliable, Anti-Leakage Machine Learning Foundation  

---

## 1. Introduction: Why This Pipeline Matters
In high-stakes environments like Credit Risk, a machine learning model is only as good as the data feeding it. If a model is trained on "dirty" or "future" data, it will look perfect in testing but fail catastrophically in the real world. 

This report outlines how we built a **Medallion-style data pipeline** that automates data cleaning and—most importantly—structurally prevents the three most common types of "Data Leakage" that lead to model failure.

---

## 2. Our Architecture: The Medallion Path
We use a three-tier system to turn raw, messy information into high-quality business assets.

| Layer | Technical Name | What Happens Here? | Business Value |
| :--- | :--- | :--- | :--- |
| 🥉 | **Bronze** | **Raw Landing:** We capture data exactly as it arrived from the source. | **Auditability:** We can always trace a decision back to the original source data. |
| 🥈 | **Silver** | **Cleansing:** We remove "noise," fix formatting, and strip out private info (PII). | **Trust:** Ensures the data is clean, standardized, and follows privacy laws. |
| 🥇 | **Gold** | **ML-Ready Hub:** We organize data into "Feature Stores" (for training) and "Label Stores" (outcomes). | **Agility:** Data is "off-the-shelf" and ready for a Data Scientist to use immediately. |

### 🔍 Deep Dive: Bronze to Silver Transformations
The following table outlines the specific cleaning and engineering steps that transform our raw data into trustworthy assets.

| Dataset | Category | Action Taken | Technical Rationale |
| :--- | :--- | :--- | :--- |
| **All Tables** | Standardization | Lowercase & trim `Customer_ID` | Ensures 100% join reliability across datasets. |
| **Loan Daily** | Type-Casting | Cast schema (Date, Float, Int) | Converts CSV text into computable formats. |
| **Loan Daily** | Risk Logic | Calculate `DPD` & `MOB` | Automates the core metrics for delinquency tracking. |
| **Attributes** | Privacy | Drop `Name` and `SSN` | Guarantees PII compliance before ML processing. |
| **Attributes** | Sanitization | Clean `Age` (Numeric only) | Removes data-entry noise and edge cases. |
| **Financials** | Normalization | Convert `Credit_History` to months | Simplifies complex text into a model-ready feature. |
| **Financials** | Sanitization | Strip symbols from currency strings | Prepares debt and income data for calculation. |
| **Clickstream**| Type-Casting | Cast `fe_1` - `fe_20` to `Float` | Readying behavioral metrics for ML algorithms. |

---

## 3. Protecting Model Integrity: Solving the "Leakage" Problem
Because this report will be circulated without a live presentation, we have highlighted the three primary technical "guardrails" we built to protect the company from inaccurate models.

### A. The "Time-Machine" Guard (Temporal Leakage)
*   **The Problem:** Using data from the future to predict the past (e.g., using a customer's spending habits *after* they got a loan to predict if they *should* have gotten it).
*   **Our Solution:** **Point-in-Time (PIT) Joins**.
*   **How it works:** We strictly align our records so the model only sees the customer's data *exactly as it existed* on the day of the loan application. 
*   **Business Impact:** Ensures the model's accuracy reflects real-world conditions where the future is unknown.

### B. The "Spoiler" Guard (Target Leakage)
*   **The Problem:** When the model has access to the "answer" during training (e.g., including a "Loan Paid Off" column when trying to predict if they will default).
*   **Our Solution:** **Physical Store Separation**.
*   **How it works:** We keep our "Feature Store" (the data used for prediction) and our "Label Store" (the outcomes) in separate folders. It is physically impossible for a "spoiler" like "Loan Paid Off" to enter the model's features.
*   **Business Impact:** Prevents "too-good-to-be-true" models that fail to catch defaults in production.

### C. The "Data Contamination" Guard (Train-Test Contamination)
*   **The Problem:** When the model "peeks" at the test data during its learning phase (e.g., looking at the average income of the entire dataset to fill in missing values).
*   **Our Solution:** **Strict Date-Based Splitting & Constant Imputation**.
*   **How it works:** We train strictly on 2023 data and test on 2024. We use fixed constants (like `-1.0` for missing values) so the 2024 data can never mathematically influence the 2023 training process.
*   **Business Impact:** Guarantees that the model's performance on new, future customers will be reliable.

---

## 4. High-Level Pipeline Visualization

```mermaid
%%{init: {'theme': 'default', 'themeVariables': {'background': '#ffffff'}, 'flowchart': {'rankSpacing': 50, 'nodeSpacing': 20, 'ranker': 'dagre'}}}%%
flowchart LR
    subgraph ML_Phase ["The ML 'Clean Room'"]
        direction TB
        M1{{"1. Align Data in Time"}}
        M2{{"2. Split by Year (2023 vs 2024)"}}
        M4{{"3. Train the AI Model"}}
        
        M1 --> M2 --> M4
    end

    subgraph Data_Factory ["Automated Data Factory"]
        direction LR
        Bronze[(Raw Data)] --> Silver[(Clean Data)] --> Gold[(ML Hub)]
    end

    Gold -.->|"Safe Features"| M1
```

---

## 5. Who is this for? (Data Personas & Use Cases)
The Medallion Feature Store is a multi-purpose asset designed to serve different teams across the organization.

| Persona | Primary Layer | How they use the pipeline |
| :--- | :--- | :--- |
| **Data Scientists** | 🥇 **Gold Layer** | Use the "off-the-shelf" features to build, train, and deploy machine learning models with zero manual cleaning. |
| **Business Analysts** | 🥈 **Silver Layer** | Connect BI tools (like Tableau or PowerBI) to the clean, standardized records for reliable dashboarding and trend analysis. |
| **Risk & Audit Officers** | 🥉 **Bronze Layer** | Access the raw, immutable history to verify data lineage and ensure the models were trained on valid source information. |
| **Data Engineers** | ⚙️ **Automated Logic** | Use the existing code as a blueprint to quickly onboard new data sources into the ecosystem. |

---

## 6. Technical Foundations
For our technical colleagues, the pipeline is built using **PySpark** for horizontal scalability and **Parquet** for high-performance storage. This ensures that as our loan volume grows from thousands to millions, the infrastructure will handle the load without a re-write.

## 7. Conclusion
By prioritizing **Point-in-Time correctness** and **physical data isolation**, we have built more than just a database; we have built a reliable, production-ready machine learning engine. This architecture minimizes financial risk and provides a trusted foundation for our company's future AI growth.
