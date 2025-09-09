# 🌟 Ubuntu-Powered Python Data Analysis: “I Am Because We Are” in Code 🌍🛒

# 🎯 Lesson Goal:
# By the end of this script, you will be able to load, explore, clean, and visualize
# fictional e-commerce data using Python — all while embracing the Ubuntu philosophy:
# “I am because we are.” In business, no order is an island. Every product, every
# customer, every purchase — they matter because they are part of a community. Let’s
# honor that together.

# 🧑‍⚕️ What You'll Need:
# Libraries: pandas, matplotlib, seaborn, numpy, scikit-learn

# 💡 Ubuntu Tip: Just like in a village, we help each other learn. If you get stuck,
# revisit the comments — learning is a shared journey.

# Import all necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import sys

# Set style for beautiful plots — because beauty honors the community!
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# 📦 Step 1: Create Our Ubuntu E-Commerce Dataset 🛒
# Since we’re focusing on fun and accessibility, let’s create a fictional dataset
# inspired by Ubuntu values — where every purchase contributes to the health of
# the whole community.

print("🛒 Welcome to Ubuntu E-Commerce!")
print("Where every customer’s data is honored and cared for.\n")

# 🌿 Ubuntu E-Commerce Dataset: "We grow because we are together."
data = {
    'Order_ID': range(1001, 1101),
    'Order_Value': np.random.randint(5, 500, size=100),
    'Product_Category': np.random.choice(['Electronics', 'Books', 'Clothing', 'Home Goods', 'Groceries'], size=100),
    'Region': np.random.choice(['North', 'South', 'East', 'West'], size=100),
    'Shipping_Time_Days': np.random.randint(1, 10, size=100),
    'Customer_Rating': np.random.randint(1, 11, size=100),  # 1-10 scale
    'Repeat_Customer': np.random.choice([True, False], size=100, p=[0.3, 0.7])
}

# Create DataFrame — our digital marketplace 🌳
df = pd.DataFrame(data)

# Show first 10 orders (customers)
print(df.head(10))

# 💬 Ubuntu Reflection: Each row is a transaction. The value, category, and rating —
# these aren’t just numbers. They represent customer needs and experiences. Handle them with care.

# 🔍 Step 2: Explore the Data — Know Your Community
# Before we act, we listen. In Ubuntu, understanding comes before action.

# 🧭 Basic exploration — Who are our customers?
print("\n=== Marketplace Snapshot ===")
print(f"Total Orders: {len(df)}")
print(f"Average Order Value: ${df['Order_Value'].mean():.2f}")
print(f"Most Popular Category: {df['Product_Category'].mode()[0]}")
print(f"Average Customer Rating: {df['Customer_Rating'].mean():.2f}/10")

# 📊 Let’s see the regional distribution — balance matters in Ubuntu
print("\n=== Regional Harmony ===")
print(df['Region'].value_counts())

# 📈 Visualize Product Categories — see what the community is purchasing together
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='Product_Category', palette='viridis')
plt.title("🛍️ Top Product Categories — We Grow By Serving All", fontsize=16)
plt.xlabel("Product Category")
plt.ylabel("Number of Orders")
plt.xticks(rotation=45)
plt.show()

# 💬 Ubuntu Reflection: When we visualize data, we’re not just making charts — we’re
# giving voice to the community’s needs. Who is being served most? Who needs more product variety?

# 🧹 Step 3: Clean the Data — Healing the Gaps Together
# In Ubuntu, we don’t leave anyone behind — not even missing data!
# Let’s imagine some records have missing customer ratings. We’ll fill them with
# the community average — because we support each other.

# 🤕 Introduce some missing data (for teaching purposes)
df.loc[np.random.choice(df.index, size=10, replace=False),
       'Customer_Rating'] = np.nan
print("\n=== Before Healing ===")
print(f"Missing Customer Ratings: {df['Customer_Rating'].isnull().sum()}")

# 🤝 Ubuntu Clean: Fill missing ratings with community average — collective care!
avg_rating = df['Customer_Rating'].mean()
df['Customer_Rating'].fillna(avg_rating, inplace=True)
print("=== After Ubuntu Healing ===")
print(f"Missing Customer Ratings: {df['Customer_Rating'].isnull().sum()}")
print(f"Filled with community average: {avg_rating:.2f}")

# 💬 Ubuntu Reflection: Instead of deleting incomplete records (abandoning people),
# we uplift them using the wisdom of the whole. That’s Ubuntu data science.

# 📈 Step 4: Analyze & Visualize — Wisdom Through Sharing
# Let’s find insights that help our company serve better — together.

# 🧠 Question: Is order value different across product categories?
plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x='Product_Category', y='Order_Value', palette='Set2')
plt.title(
    "💸 Order Value by Product Category — Understanding to Serve Better", fontsize=16)
plt.xlabel("Product Category")
plt.ylabel("Order Value ($)")
plt.xticks(rotation=45)
plt.show()

# 💡 Insight: Maybe Electronics have higher values? Let's check!
avg_value_by_category = df.groupby('Product_Category')['Order_Value'].mean()
print("\n=== Average Order Value by Category ===")
print(avg_value_by_category.round(2))

# ❤️ Question: Is customer satisfaction linked to shipping time?
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='Shipping_Time_Days', y='Customer_Rating',
                hue='Product_Category', palette='deep', s=100)
plt.title(
    "😊 Satisfaction vs Shipping Time — Are Quicker Deliveries Happier?", fontsize=16)
plt.xlabel("Shipping Time (Days)")
plt.ylabel("Customer Rating (1-10)")
plt.legend(title='Category')
plt.show()

# 🔢 Correlation check
corr = df['Shipping_Time_Days'].corr(df['Customer_Rating'])
print(f"\nCorrelation between Shipping Time and Satisfaction: {corr:.2f}")
print("Slight negative? Maybe longer shipping = slightly lower rating. Let’s dig deeper together!")

# 💬 Ubuntu Reflection: Data reveals patterns — but only when we ask compassionate
# questions. Why might longer shipping times lower satisfaction? Can we improve logistics?

# 🤖 Step 5: Simple Prediction — Serving the Future Together
# Let’s predict if a customer is a "repeat" customer, so we can prepare resources
# for retention campaigns.

# 🔄 Convert categorical to numeric (so the machine can understand our village)
df_encoded = pd.get_dummies(
    df, columns=['Product_Category', 'Region'], drop_first=True)

# 🎯 Target: Repeat_Customer
X = df_encoded.drop(['Repeat_Customer', 'Order_ID'], axis=1)
y = df_encoded['Repeat_Customer']

# 🤲 Ubuntu Split: Share data between training (learning) and testing (serving)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42)

# 🌱 Grow a Forest of Wisdom (Random Forest Classifier)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 🎯 Predict
y_pred = model.predict(X_test)

# 📋 Ubuntu Report: How well did we serve?
print("\n=== 🌿 Ubuntu Customer Prediction Report ===")
print(classification_report(y_test, y_pred))

# 🖼️ Confusion Matrix — Who did we miss? Let’s learn together.
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=[
            'New Customer', 'Repeat Customer'], yticklabels=['New Customer', 'Repeat Customer'])
plt.title("🔍 Confusion Matrix — Where Can We Improve Our Service?")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.show()

# 💬 Ubuntu Reflection: Even machines must learn with humility. If our model misclassifies,
# we don’t blame the data — we ask: “What did we miss? How can we listen better next time?”

# 🌈 Step 6: Celebrate & Reflect — Ubuntu Closing Circle
print("\n🎉 CONGRATULATIONS! You’ve completed the Ubuntu Data Journey.")
print("You didn’t just analyze data — you honored stories, healed gaps, and predicted needs with compassion.")
print("\n🌿 Ubuntu Principles in Your Code:")
print("→ You treated missing data with community averages — no one left behind.")
print("→ You visualized categories to understand collective demands.")
print("→ You predicted needs to prepare resources — proactive care.")
print("→ You reflected on meaning, not just metrics.")

print("\n🌍 Because in data, as in life: I am because we are.")

# 📚 Bonus: Recommended Kaggle Datasets (for your next Ubuntu project!)
# E-Commerce Dataset
# Retail Sales Data
# Customer Churn Prediction Dataset

# 💡 Ubuntu Challenge: When you use real data, ask:
# “Whose voices are missing? How can my analysis serve the underserved?”

# ✅ Summary Checklist (Ubuntu Edition):
# Created or loaded an e-commerce dataset with care 🛒
# Explored the community’s needs 📊
# Cleaned data with compassion (no one deleted!) 🤝
# Visualized to understand, not just to impress 🎨
# Built a model to serve, not just to score 🤖
# Reflected on the human stories behind the numbers ❤️
# Shared your learning or notebook with someone 🌍

# 🙏 Final Ubuntu Blessing:
# “May your code be clean, your charts be clear, and your heart remember — behind every row, there is a person.
# Analyze with wisdom. Serve with compassion.
# I am because we are.”
