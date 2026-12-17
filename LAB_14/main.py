import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


# ==============================================================================
# TASK B: Dynamic Time Warping (DTW) Implementation & Heatmap Visualization
# ==============================================================================
def dtw_distance(a, b):
  """Computes the DTW distance and accumulated-cost matrix between sequences a and b."""  #[cite: 1]
  # Convert inputs to NumPy arrays so indexing and element-wise operations work cleanly
  a, b = np.asarray(a), np.asarray(b)  #[cite: 1]

  # Create a padded DP table of shape (len(a) + 1, len(b) + 1) initialized to infinity;
  # the extra row/column (index 0) acts as out-of-bounds boundaries with cost inf
  D = np.full((len(a) + 1, len(b) + 1), np.inf)  #[cite: 1]

  # Set the starting boundary anchor D(0, 0) = 0 before warping begins
  D[0, 0] = 0  #[cite: 1]

  # Iterate over sequence A (rows, 1-indexed in D) and sequence B (columns, 1-indexed in D)
  for i in range(1, len(a) + 1):  #[cite: 1]
    for j in range(1, len(b) + 1):  #[cite: 1]
      # Compute local point-to-point cost |A[i-1] - B[j-1]| for the current pair
      cost = abs(a[i - 1] - b[j - 1])  #[cite: 1]

      # Add local cost to the minimum cumulative cost among top (i-1, j),
      # left (i, j-1), and diagonal top-left (i-1, j-1) predecessors
      D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])  #[cite: 1]

  # Return final DTW distance at bottom-right D[-1, -1] and the unpadded cost matrix D[1:, 1:]
  return D[-1, -1], D[1:, 1:]  #[cite: 1]


# Define two sequences of different lengths (length 3 and length 4)
A = [1, 2, 3]  #[cite: 1]
B = [1, 1, 2, 3]  #[cite: 1]

# Compute total DTW distance and the 3x4 accumulated-cost matrix
distance, matrix = dtw_distance(A, B)  #[cite: 1]
print("DTW distance:", distance)  #[cite: 1]
print("Accumulated-cost matrix:\n", matrix)  #[cite: 1]

# Render a heatmap with B indices on the x-axis, A indices on the y-axis, and integer annotations
sns.heatmap(matrix, annot=True, fmt=".0f", cmap="Blues")  #[cite: 1]
plt.xlabel("Sequence B index")  #[cite: 1]
plt.ylabel("Sequence A index")  #[cite: 1]
plt.title("DTW accumulated costs")  #[cite: 1]
plt.show()  #[cite: 1]


# ==============================================================================
# TASK C: Time-Shifted vs. Differently Shaped Equal-Length Signals
# ==============================================================================
# Define three 8-sample signals: reference, a time-shifted version, and a different shape
reference = np.array([0, 0, 1, 3, 5, 3, 1, 0])  #[cite: 1]
shifted = np.array([0, 1, 3, 5, 3, 1, 0, 0])  #[cite: 1]
different = np.array([0, 0, 0, 0, 1, 1, 0, 0])  #[cite: 1]

# Plot all three signals on one chart with distinct markers, labels, and grid for comparison
plt.plot(reference, marker="o", label="Reference")  #[cite: 1]
plt.plot(shifted, marker="s", label="Shifted")  #[cite: 1]
plt.plot(different, marker="^", label="Different")  #[cite: 1]
plt.xlabel("Time index")  #[cite: 1]
plt.ylabel("Signal value")  #[cite: 1]
plt.legend()  #[cite: 1]
plt.grid(alpha=0.3)  #[cite: 1]
plt.show()  #[cite: 1]


def euclidean(a, b):
  """Computes the point-to-point Euclidean (L2) distance between equal-length arrays."""  #[cite: 1]
  return np.linalg.norm(np.asarray(a) - np.asarray(b))  #[cite: 1]


# Compare Euclidean distance (sensitive to phase shifts) vs. DTW distance (warps time axis)
print("Euclidean (reference vs shifted):", euclidean(reference, shifted))  #[cite: 1]
print("Euclidean (reference vs different):", euclidean(reference, different))  #[cite: 1]
print("DTW (reference vs shifted):", dtw_distance(reference, shifted)[0])  #[cite: 1]
print("DTW (reference vs different):", dtw_distance(reference, different)[0])  #[cite: 1]


# ==============================================================================
# TASK D: Nearest-Template Classification with Unequal-Length Sequences
# ==============================================================================
# Stored movement templates (length 8) and incoming query signal (length 7)
template_A = np.array([0, 0, 1, 3, 5, 3, 1, 0])  #[cite: 1]
template_B = np.array([0, 0, 2, 2, 1, 0, 0, 0])  #[cite: 1]
query = np.array([0, 1, 3, 5, 3, 1, 0])  # different length  #[cite: 1]

# Calculate DTW distances from the query to both templates (index [0] extracts distance only)
dist_A = dtw_distance(query, template_A)[0]  #[cite: 1]
dist_B = dtw_distance(query, template_B)[0]  #[cite: 1]

# Assign the query to whichever template yields the smaller DTW distance
predicted_class = "A" if dist_A < dist_B else "B"  #[cite: 1]

# Output individual template distances and the final predicted class
print("DTW(query, template_A):", dist_A)  #[cite: 1]
print("DTW(query, template_B):", dist_B)  #[cite: 1]
print("Predicted class:", predicted_class)  #[cite: 1]