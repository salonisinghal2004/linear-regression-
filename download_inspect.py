"""Download and inspect the Salary Prediction dataset."""
import urllib.request
import pandas as pd
import os

# Download the dataset
url = 'https://raw.githubusercontent.com/Pranjali1049/Salary_Prediction/main/Salary_Data.csv'
os.makedirs('data/raw', exist_ok=True)
response = urllib.request.urlopen(url)
data = response.read()
with open('data/raw/Salary_Data.csv', 'wb') as f:
    f.write(data)
print(f'Downloaded {len(data)} bytes')

# Load and inspect
df = pd.read_csv('data/raw/Salary_Data.csv', encoding='utf-8-sig')
print(f'\n=== SHAPE ===')
print(f'Rows: {df.shape[0]}, Columns: {df.shape[1]}')

print(f'\n=== COLUMNS ===')
for col in df.columns:
    print(f'  - "{col}" (dtype: {df[col].dtype})')

print(f'\n=== FIRST 5 ROWS ===')
print(df.head().to_string())

print(f'\n=== LAST 5 ROWS ===')
print(df.tail().to_string())

print(f'\n=== MISSING VALUES ===')
print(df.isnull().sum())

print(f'\n=== DUPLICATES ===')
print(f'Duplicate rows: {df.duplicated().sum()}')

print(f'\n=== DESCRIPTIVE STATISTICS ===')
print(df.describe().to_string())

print(f'\n=== CATEGORICAL UNIQUE VALUES ===')
for col in df.select_dtypes(include='object').columns:
    nunique = df[col].nunique()
    print(f'\n{col} ({nunique} unique):')
    if nunique <= 20:
        print(df[col].value_counts().to_string())
    else:
        print(f'Top 15:')
        print(df[col].value_counts().head(15).to_string())

print(f'\n=== SALARY RANGE ===')
if 'Salary' in df.columns:
    print(f'Min: {df["Salary"].min()}')
    print(f'Max: {df["Salary"].max()}')
    print(f'Mean: {df["Salary"].mean():.2f}')
    print(f'Median: {df["Salary"].median():.2f}')
