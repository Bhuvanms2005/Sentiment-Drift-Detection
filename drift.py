import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("data/train.csv")

def convert_emotion(x):
    x = x.strip()[1:-1]
    return [int(i) for i in x.split()]

df["emotion"] = df["emotion"].apply(convert_emotion)

def drift_score(emotions):
    transitions = 0
    for i in range(1, len(emotions)):
        if emotions[i] != emotions[i-1]:
            transitions += 1
    return transitions / len(emotions)

df["drift"] = df["emotion"].apply(drift_score)

print(df[["emotion", "drift"]].head())
print("\nAverage Drift:", df["drift"].mean())
plt.hist(df["drift"], bins=20)
plt.xlabel("Drift Score")
plt.ylabel("Frequency")
plt.title("Emotion Drift Distribution")
plt.show()