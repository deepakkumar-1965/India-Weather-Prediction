
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_weather.csv")

# 1. Temperature Graph
plt.figure(figsize=(8, 5))
plt.hist(df["MaxTemp"], bins=30)
plt.title("Maximum Temperature Distribution")
plt.xlabel("Temperature")
plt.ylabel("Count")
plt.show()

# 2. Rainfall Graph
plt.figure(figsize=(8, 5))
plt.hist(df["Rainfall"], bins=30)
plt.title("Rainfall Distribution")
plt.xlabel("Rainfall")
plt.ylabel("Count")
plt.show()

# 3. Humidity Graph
plt.figure(figsize=(8, 5))
plt.hist(df["Humidity3pm"], bins=30)
plt.title("Humidity at 3 PM")
plt.xlabel("Humidity")
plt.ylabel("Count")
plt.show()

# 4. Rain Tomorrow Graph
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="RainTomorrow")
plt.title("Rain Tomorrow Count")
plt.show()

print("All graphs created successfully!")
