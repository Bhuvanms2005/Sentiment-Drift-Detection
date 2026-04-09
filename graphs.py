import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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

all_emotions = []
lengths = []

for i in range(len(df)):
    emotions = df["emotion"][i]
    all_emotions.extend(emotions)
    lengths.append(len(emotions))

plt.figure()
pd.Series(all_emotions).value_counts().sort_index().plot(kind="bar")
plt.title("Emotion Distribution")
plt.xlabel("Emotion Label")
plt.ylabel("Frequency")
plt.show()

plt.figure()
plt.hist(lengths, bins=20)
plt.title("Conversation Length Distribution")
plt.xlabel("Number of Utterances")
plt.ylabel("Frequency")
plt.show()

transition_matrix = [[0]*7 for _ in range(7)]

for emotions in df["emotion"]:
    for i in range(1, len(emotions)):
        prev = emotions[i-1]
        curr = emotions[i]
        transition_matrix[prev][curr] += 1

plt.figure()
sns.heatmap(transition_matrix, annot=True, fmt="d")
plt.title("Emotion Transition Matrix")
plt.xlabel("To Emotion")
plt.ylabel("From Emotion")
plt.show()

def drift_score(emotions):
    transitions = 0
    for i in range(1, len(emotions)):
        if emotions[i] != emotions[i-1]:
            transitions += 1
    return transitions / len(emotions)

df["drift"] = df["emotion"].apply(drift_score)

plt.figure()
plt.hist(df["drift"], bins=20)
plt.title("Emotion Drift Distribution")
plt.xlabel("Drift Score")
plt.ylabel("Frequency")
plt.show()