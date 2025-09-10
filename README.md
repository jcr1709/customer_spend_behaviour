# 🛒 Customer Spending Behavior Analytics

## 📌 Project Overview
This project analyzes customer shopping trends and spending behavior using **PySpark on Databricks**.  
The goal is to **segment customers into meaningful clusters** to support targeted marketing strategies, improve personalization, and gain insights into purchasing habits.

---

## 🎯 Objectives
- Clean and preprocess raw shopping trend data.
- Engineer useful features (e.g., age groups, subscription status).
- Explore spending patterns across demographics (gender, category, payment method).
- Apply **K-Means clustering** using Spark MLlib.
- Evaluate clustering quality with **Silhouette Score**.
- Generate business insights from customer segments.

---

## 📂 Dataset
- **File**: `shopping_trends.csv`  
- **Source**: (sample dataset uploaded to Databricks FileStore)  
- **Size**: ~1000+ records, containing attributes like:
  - `Customer_ID`
  - `Age`
  - `Gender`
  - `Category`
  - `Purchase_Amount_(USD)`
  - `Payment_Method`
  - `Subscription_Status`
  - `Previous_Purchases`

---

## 🛠 Tech Stack
- **Language**: Python (PySpark)
- **Platform**: Databricks
- **Big Data Tools**: Spark SQL, Spark MLlib
- **ML Algorithm**: K-Means Clustering
- **Visualization**: Databricks built-in display + Spark aggregation

---

## 🔄 Workflow
1. **Data Cleaning & Preprocessing**
   - Removed duplicates and handled null values.
   - Normalized column names (lowercase, no spaces).
   - Converted string columns to lowercase/trimmed text.
   - Created derived features:
     - `age_group` (teen, 20s, 30s, 40s, 50+)
     - `subscribed` (binary flag for subscription status)

2. **Exploratory Analysis**
   - Average spend by category, payment method, gender, and age group.
   - Count distributions across demographics.

3. **Feature Engineering**
   - Selected features: `age`, `purchase_amount_(usd)`, `previous_purchases`, `subscribed`.
   - Assembled into feature vectors.
   - Applied standard scaling.

4. **Clustering**
   - Applied **K-Means** (k=3, k=4 tested).
   - Evaluated with **Silhouette Score**.

5. **Insights**
   - Identified groups such as:
     - High-spending loyal subscribers
     - Mid-range frequent buyers
     - Occasional budget shoppers
   - Business takeaway: segmentation enables **targeted offers** and **personalized campaigns**.

---

## 📊 Sample Insights
- **Average spend by gender**: Males slightly higher spend on average than females.  
- **Average spend by age group**: 30s and 40s age groups are the most profitable segments.  
- **Cluster Example**:
  - Cluster 0 → High spend, subscribed, frequent buyers  
  - Cluster 1 → Moderate spend, occasional buyers  
  - Cluster 2 → Low spend, non-subscribers  

---

## 🚀 How to Run
1. Upload `shopping_trends.csv` to your Databricks `FileStore/tables/`.
2. Import notebook (`Customer_Spending_Analytics.dbc` or `.ipynb`) into Databricks.
3. Run the notebook step by step.
4. Adjust `k` in KMeans for experimenting with different cluster sizes.

---

## 📌 Future Improvements
- Add visualizations outside Databricks (e.g., Matplotlib/Seaborn in PySpark).  
- Test advanced clustering algorithms (Gaussian Mixture, Hierarchical).  
- Integrate with dashboards (Power BI, Tableau) for business consumption.  

---

## 👨‍💻 Author
**Jayachandra Reddy Punreddy**  
- 📧 [jayachandrareddy354@gmail.com](mailto:jayachandrareddy354@gmail.com)  
- 🌐 [LinkedIn](https://www.linkedin.com/in/jayachandra-reddy-punreddy-9032ab241/)  
- 💻 [GitHub](https://github.com/jcr1709)
