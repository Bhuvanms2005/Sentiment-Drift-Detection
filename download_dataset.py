import os
from dotenv import load_dotenv
import kagglehub
load_dotenv()
if not os.getenv("KAGGLE_USERNAME") or not os.getenv("KAGGLE_KEY"):
    raise EnvironmentError("Kaggle API credentials not found in .env file")
dataset_path = kagglehub.dataset_download(
    "thedevastator/dailydialog-multi-turn-dialog-with-intention-and"
)
print("Dataset downloaded successfully!")
print("Dataset path:", dataset_path)

print("\nFiles in dataset directory:")
for file in os.listdir(dataset_path):
    print(" -", file)