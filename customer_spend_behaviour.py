# Databricks notebook source
df=spark.read.csv("/FileStore/tables/shopping_trends.csv",inferSchema=True,header=True)
df.display()

# COMMAND ----------

df.printSchema()
df.show(5)
df.count()
df.select(df.Gender).distinct().show()

# COMMAND ----------

from pyspark.sql.functions import *
df.select([count(when(col(c).isNull(),c)).alias(c) for c in df.columns]).display()
df.count()
df.dropDuplicates().count()

# COMMAND ----------

df = df.dropDuplicates()

# COMMAND ----------

df.columns

# COMMAND ----------

df=df.toDF(*[c.strip().lower().replace(' ','_') for c in df.columns])

# COMMAND ----------

df.select("gender", "category", "payment_method").distinct().display()

# COMMAND ----------

duplicate_count = df.count() - df.dropDuplicates().count()
print(f"Number of duplicate rows: {duplicate_count}")

df = df.dropDuplicates()


# COMMAND ----------

string_cols=[field.name for field in df.schema.fields if field.dataType.simpleString()=='string']
for c in string_cols:
    df=df.withColumn(c,lower(trim(col(c))))

# COMMAND ----------

df.describe().display()

# COMMAND ----------

# df = df.na.drop()
df.printSchema()

# COMMAND ----------

df.select("purchase_amount_(usd)", "review_rating").describe().display()


# COMMAND ----------

df.groupBy("category").agg(avg("purchase_amount_(usd)").alias("avg_spend")).orderBy("avg_spend",ascending=False).display()

# COMMAND ----------

df.groupBy("payment_method").count().orderBy("count",ascending=False).display()

# COMMAND ----------

df.groupBy("gender").agg(avg("purchase_amount_(usd)").alias("avg_spend_by_gender")).orderBy("avg_spend_by_gender",ascending=False).display()

# COMMAND ----------

df=df.withColumn("age_group",
                 when(df.age<20,"teen")
                 .when(df.age<30,"20s")
                 .when(df.age<40,"30s")
                 .when(df.age<50,"40s")
                 .otherwise("50+")
                 )

# COMMAND ----------

df.groupBy("age_group").agg(avg("purchase_amount_(usd)").alias("spend_avg_by_age_group")).orderBy("spend_avg_by_age_group",ascending=False).display()

# COMMAND ----------

df=df.withColumn("subscribed",when(df.subscription_status == "Yes", 1).otherwise(0))

# COMMAND ----------

from pyspark.ml.feature import VectorAssembler

features = ["age", "purchase_amount_(usd)", "previous_purchases", "subscribed"]
assembler = VectorAssembler(inputCols=features, outputCol="features")

assembled_df = assembler.transform(df)


# COMMAND ----------

df.printSchema()

# COMMAND ----------

from pyspark.ml.feature import StandardScaler

scaler = StandardScaler(
    inputCol="features",
    outputCol="scaled_features",
    withStd=True,
    withMean=False
)

scaler_model = scaler.fit(assembled_df)
scaled_df = scaler_model.transform(assembled_df)


# COMMAND ----------

scaled_df.select("features", "scaled_features").show(truncate=False)


# COMMAND ----------

from pyspark.ml.clustering import KMeans

# Try 3 clusters to begin with (you can experiment later)
kmeans = KMeans(featuresCol='scaled_features', k=3, seed=42)

model = kmeans.fit(scaled_df)

clustered_df = model.transform(scaled_df)


# COMMAND ----------

clustered_df.select("customer_id", "features", "prediction").show(truncate=False)


# COMMAND ----------

from pyspark.ml.clustering import KMeans

kmeans = KMeans(featuresCol="scaled_features", k=4, seed=1)  # You can try different values for k
model = kmeans.fit(scaled_df)

predictions = model.transform(scaled_df)
predictions.select("customer_id", "scaled_features", "prediction").display()


# COMMAND ----------

from pyspark.ml.evaluation import ClusteringEvaluator

evaluator = ClusteringEvaluator(featuresCol='scaled_features', predictionCol='prediction', metricName='silhouette')
silhouette_score = evaluator.evaluate(predictions)
print(f"Silhouette Score: {silhouette_score}")


# COMMAND ----------

