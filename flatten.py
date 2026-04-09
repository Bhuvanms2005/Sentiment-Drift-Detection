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

rows = []

for i in range(len(df)):
    dialog = df["dialog"][i]
    emotions = df["emotion"][i]
    for j in range(len(dialog)):
        rows.append([dialog[j], emotions[j]])

new_df = pd.DataFrame(rows, columns=["text", "emotion"])

print(new_df.shape)
print(new_df.head())

new_df.to_csv("data/processed_train.csv", index=False)