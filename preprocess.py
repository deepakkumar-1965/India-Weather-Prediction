
import pandas as pd

# Load Indian weather dataset
df = pd.read_csv("dataset/weather_daily.csv")

print("Original Data:")
print(df.head())

# Convert date column
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Remove duplicate records
df = df.drop_duplicates()

# Sort by city and date
df = df.sort_values(["city", "date"])

# Create tomorrow's rainfall column
df["rain_tomorrow"] = (
    df.groupby("city")["precipitation_sum"].shift(-1) > 0
).astype("float")

# Remove last record of each city (no tomorrow value)
df = df.dropna(subset=["date", "rain_tomorrow"])

# Fill missing numeric values
numeric_cols = df.select_dtypes(include="number").columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

# Fill missing text values
text_cols = df.select_dtypes(include="object").columns
for col in text_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Save cleaned dataset
df.to_csv("dataset/cleaned_india_weather.csv", index=False)

print("\nCleaned Data:")
print(df.head())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nFile saved successfully!")
