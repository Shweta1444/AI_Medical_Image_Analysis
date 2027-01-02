
import pandas as pd

# Load prediction results
cnn = pd.read_csv(
    "outputs/cnn_prediction_results.csv"
)

dense = pd.read_csv(
    "outputs/densenet_prediction_results.csv"
)

# Merge both results
comparison = pd.merge(
    cnn,
    dense,
    on="Disease",
    suffixes=("_CNN", "_DenseNet")
)

# Save comparison
comparison.to_csv(
    "outputs/model_prediction_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON REPORT")
print("=" * 55)
print(comparison.to_string(index=False))

print("\nComparison report saved successfully!")
