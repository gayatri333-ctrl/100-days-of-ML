import pandas as pd

# A widely used public copy of the Kaggle Titanic training set (891 passengers)
URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

try:
    df = pd.read_csv(URL)
except Exception as error:
    print("Download failed:", error)
    print("\nManual option: download train.csv from Kaggle's 'Titanic - Machine Learning from Disaster'")
    print("competition, rename it to titanic.csv, and put it in this folder.")
    raise SystemExit(1)

print("Shape:", df.shape)
print("Columns:", list(df.columns))
print(f"Survival rate: {df['Survived'].mean():.3f}")

missing = df.isna().sum()
print("\nMissing values (only columns that have any):")
print(missing[missing > 0])

df.to_csv("titanic.csv", index=False)
print("\nSaved titanic.csv in the current folder")