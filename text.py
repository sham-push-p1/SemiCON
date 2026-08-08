import numpy as np

# adjust path to wherever you extracted these
arr = np.load("D:\flutter_projects\SemiCON\raw_data\NoisyL/000000.npy")
print("shape:", arr.shape)
print("dtype:", arr.dtype)
print("min/max:", arr.min(), arr.max())