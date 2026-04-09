import pandas as pd

df = pd.read_csv("data/train.csv")

def convert_dialog(x):
    x = x.strip()[1:-1]
    parts = x.split("\n")
    return [p.strip().strip("'").strip('"') for p in parts]

def convert_emotion(x):
    x = x.strip()[1:-1]
    return [int(i) for i in x.split()]

df["dialog"] = df["dialog"].apply(convert_dialog)
df["emotion"] = df["emotion"].apply(convert_emotion)

print(type(df["dialog"][0]))
print(type(df["emotion"][0]))
print(df["dialog"][0])
print(df["emotion"][0])