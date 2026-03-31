import os
import requests
import pandas as pd

url = "https://raw.githubusercontent.com/karolzak/financial_phrasebank/master/Sentences_AllAgree.txt"
save_path = "data/financial_phrasebank.csv"

os.makedirs("data", exist_ok=True)

print("Downloading dataset...")

response = requests.get(url)
response.raise_for_status()

lines = response.text.strip().split("\n")

data = []
for line in lines:
    line = line.strip()
    if not line:
        continue

    parts = line.rsplit("@", 1)

    if len(parts) == 2:
        sentence, sentiment = parts
        data.append([sentence.strip().strip('"'), sentiment.strip()])

df = pd.DataFrame(data, columns=["sentence", "sentiment"])
df.to_csv(save_path, index=False)

print("Dataset saved successfully!")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nClass distribution:")
print(df["sentiment"].value_counts())