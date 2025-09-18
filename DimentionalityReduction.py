import matplotlib.pyplot as plt
from PIL.ImImagePlugin import number
from datashader.bundling import batches
from holoviews.ipython.display_hooks import grid_display
from ipykernel.kernelbase import Kernel
from joblib.testing import param
from sklearn.decomposition import PCA, KernelPCA
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import IncrementalPCA
from sklearn.datasets import make_swiss_roll
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import numpy as np
from sklearn.datasets import fetch_openml
import warnings

from sqlalchemy.dialects.mssql.information_schema import columns
from statsmodels.sandbox.panel.sandwich_covariance_generic import kernel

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

#PCA application extract 1st and 2nd principal components
pca = PCA(n_components=2)
pca.fit_transform(df_JuanBarrero)
print("Explain Variance Ratio: ", round(pca.explained_variance_ratio_.sum(),2), "Explained Variance: ", round(pca.explained_variance_.sum(),2))

#2d hyperplane scatter plot 2 pricnipal components

X_scatter = pca.transform(df_JuanBarrero)
plt.figure(figsize=(10, 7))
scatter = plt.scatter(X_scatter[:, 0], X_scatter[:, 1],c=y_train.astype(int), cmap='tab10', alpha=0.6)
plt.colorbar(scatter, ticks=range(10))
plt.xlabel('Principal Component 1')
plt.ylabel('Principal component 2')
plt.title('2D MNIST Dataset')
plt.show()


# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_JuanBarrero)

# Apply IncrementalPCA with n_components=154 in batches
n_batches = 10
ipca = IncrementalPCA(n_components=154)

for batch in np.array_split(X_scaled, n_batches):
    ipca.partial_fit(batch)

# Transform the dataset to the reduced dimensionality
X_reduced = ipca.transform(X_scaled)

# Apply the inverse transform to obtain the reconstructed version
X_reconstructed = ipca.inverse_transform(X_reduced)

# Record the shapes of the original, reduced, and reconstructed datasets
print("Original dataset shape:", X_scaled.shape)
print("Reduced dataset shape:", X_reduced.shape)
print("Reconstructed dataset shape:", X_reconstructed.shape)

# Display original and reconstructed images side by side
def display_original_and_reconstructed(original, reconstructed, n_samples=10):
    plt.figure(figsize=(15, 5))
    for i in range(n_samples):
        # Original image
        plt.subplot(2, n_samples, i + 1)
        plt.imshow(original[i].reshape(28, 28), cmap='gray')
        plt.title("Original")
        plt.axis('off')

        # Reconstructed image
        plt.subplot(2, n_samples, i + 1 + n_samples)
        plt.imshow(reconstructed[i].reshape(28, 28), cmap='gray')
        plt.title("Reconstructed")
        plt.axis('off')

    plt.tight_layout()
    plt.show()

# Call the function to display images
display_original_and_reconstructed(X_scaled, X_reconstructed)


#Question #2

#Swiss roll dataset
n_samples = 1000
noise = 0.2

# Unpack dataset properly
X, t = make_swiss_roll(n_samples, noise=noise, random_state=42)

# 3D scatter plot
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap='Spectral')
ax.set_title('3D Swiss Roll Dataset')
plt.show()

# KernelPCA with linear, rbf and sigmoid to reduce to 2D
kpca_linear = KernelPCA(n_components=2, kernel='linear')
X_kpca_linear = kpca_linear.fit_transform(X)

kpca_rbf = KernelPCA(n_components=2, kernel='rbf', gamma=0.002)
X_kpca_rbf = kpca_rbf.fit_transform(X)

kpca_sigmoid = KernelPCA(n_components=2, kernel='sigmoid', gamma=0.002, coef0=1)
X_kpca_sigmoid = kpca_sigmoid.fit_transform(X)

#2d scatter plots for each kernel

def plot_2d_scatter(X_transformed, title):
    plt.figure(figsize=(10, 7))
    scatter = plt.scatter(X_transformed[:, 0], X_transformed[:, 1], c=t, cmap='Spectral', alpha=0.6)
    plt.colorbar(scatter)
    plt.title(title)
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.show()
# Plot for linear kernel
plot_2d_scatter(X_kpca_linear, '2D Projection using KernelPCA (Linear Kernel)')
# Plot for rbf kernel
plot_2d_scatter(X_kpca_rbf, '2D Projection using KernelPCA (RBF Kernel)')
# Plot for sigmoid kernel
plot_2d_scatter(X_kpca_sigmoid, '2D Projection using KernelPCA (Sigmoid Kernel)')

# Split the dataset into training and testing sets
# Apply KernelPCA with RBF kernel

X, t = make_swiss_roll(n_samples, noise=noise, random_state=42)

y = t > 6.9

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = Pipeline([
    ('kpca', KernelPCA(n_components=2, kernel='rbf', gamma=0.002)),
    ('log_reg', LogisticRegression()),
])

param_grid = {
    'kpca__gamma': [0.001, 0.01, 0.1, 1, 10],
    'log_reg__C': [0.1, 1, 10, 100]
}

grid = GridSearchCV(clf, param_grid, cv=5)
#print best params
grid.fit(X_train, y_train)

#Plot the reduced dataset with best kernel from GridSearchCV
#best parameters:
print("Best parameters found: ", grid.best_params_)

X_kpca_best = grid.best_estimator_.named_steps['kpca'].transform(X)
plot_2d_scatter(X_kpca_best, '2D Projection using Best KernelPCA from GridSearchCV')






