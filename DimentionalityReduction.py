import matplotlib.pyplot as plt
from holoviews.ipython.display_hooks import grid_display
from sklearn.decomposition import PCA
import numpy as np
from sklearn.datasets import fetch_openml
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

# Load the MNIST dataset
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
print(mnist.data.shape)  # (70000, 784)

# split into training and test sets
X_train, X_test = mnist.data[:70000] , mnist.data[70000:]
y_train, y_test = mnist.target[:70000], mnist.target[70000:]

df_JuanBarrero = mnist.data

#Display sample images from each digit class (0–9) to understand the dataset
def display_images_by_class(data, labels):
    plt.figure(figsize=(10, 5))
    unique_classes = np.unique(labels)
    for i, digit in enumerate(unique_classes):
        # Find the first occurrence of each digit class
        index = np.where(labels == digit)[0][0]
        plt.subplot(2, 5, i + 1)
        plt.imshow(data[index].reshape(28, 28), cmap='gray')
        plt.title(f"Digit: {digit}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()

    # Call the function
display_images_by_class(X_train, y_train)