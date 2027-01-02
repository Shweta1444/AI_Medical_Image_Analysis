
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv(
    "outputs/model_prediction_comparison.csv"
)

x = np.arange(len(df))
width = 0.35

plt.figure(figsize=(15, 7))

plt.bar(
    x - width/2,
    df["Prediction_Score_CNN"],
    width,
    label="CNN"
)

plt.bar(
    x + width/2,
    df["Prediction_Score_DenseNet"],
    width,
    label="DenseNet121"
)

plt.xticks(
    x,
    df["Disease"],
    rotation=45,
    ha="right"
)

plt.ylabel("Prediction Score")
plt.title("CNN vs DenseNet121 Prediction Comparison")
plt.legend()
plt.tight_layout()

plt.savefig(
    "outputs/model_comparison.png",
    dpi=300
)

plt.show()

print("Visualization saved successfully!")
