
import tensorflow as tf
import numpy as np
import pandas as pd
import cv2
import sklearn
import flask
import matplotlib
import seaborn
import notebook

print("================================")
print(" AI MEDICAL PROJECT SETUP CHECK ")
print("================================")

print("TensorFlow:", tf.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("OpenCV:", cv2.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Flask: Installed")
print("Matplotlib:", matplotlib.__version__)
print("Seaborn:", seaborn.__version__)
print("Jupyter Notebook: Installed")

print("\nGPU Devices:")
print(tf.config.list_physical_devices("GPU"))

print("\nAll libraries imported successfully!")
