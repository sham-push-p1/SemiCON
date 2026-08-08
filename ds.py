import numpy as np
arr = np.load(r"D:/flutter_projects/SemiCON/raw_data/train/train/GT/000000.npy")
print("shape:", arr.shape)
print("dtype:", arr.dtype)
print("min/max:", arr.min(), arr.max())