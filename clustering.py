import preprocessing
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# GLOBAL VARIABLES
max_score = 0
best_k = 0
silhouette_avg_list = []
silhouette_avg = 0 

def silhouette_plot(X, labels):
    global silhouette_avg, silhouette_avg_list
    
    n_samples = X.shape[0]
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    silhouette_vals = np.zeros(n_samples)
    
    for i in range(n_samples):
        own_cluster = labels[i]
        own_indices = np.where(labels == own_cluster)[0]
        own_indices = own_indices[own_indices != i]
        
        if len(own_indices) > 0:
            a_i = np.mean(np.linalg.norm(X[i] - X[own_indices], axis=1))
        else:
            a_i = 0
            
        b_i_list = []
        for other_label in unique_labels:
            if other_label == own_cluster: continue
            other_indices = np.where(labels == other_label)[0]
            avg_dist = np.mean(np.linalg.norm(X[i] - X[other_indices], axis=1))
            b_i_list.append(avg_dist)
            
        b_i = min(b_i_list) if b_i_list else 0
        silhouette_vals[i] = (b_i - a_i) / max(a_i, b_i) if max(a_i, b_i) > 0 else 0

    ax1 = plt.gca() 
    y_lower = 10
    silhouette_avg = np.mean(silhouette_vals)
    silhouette_avg_list.append(silhouette_avg)

    for i in unique_labels:
        ith_cluster_vals = silhouette_vals[labels == i]
        ith_cluster_vals.sort()
        size_cluster_i = ith_cluster_vals.shape[0]
        y_upper = y_lower + size_cluster_i
        
        color = cm.nipy_spectral(float(i) / n_clusters)
        ax1.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_cluster_vals,
                          facecolor=color, edgecolor=color, alpha=0.7)
        
        ax1.text(-0.05, y_lower + 0.5 * size_cluster_i, str(int(i)), fontsize=8)
        y_lower = y_upper + 10

    ax1.set_title(f"K = {n_clusters}", fontsize=10)
    ax1.axvline(x=silhouette_avg, color="red", linestyle="--")
    ax1.set_yticks([]) 
    ax1.set_xlim([-0.1, 1])

    return silhouette_avg

def kmeans(k):
    global best_k, max_score
    
    random_idx = np.random.choice(X_pca.shape[0], k, replace=False)
    centroids = X_pca[random_idx]

    # K-Means Iteration
    for iteration in range(10):
        old_centroids = centroids.copy()
        distances = np.sqrt(((X_pca[:, np.newaxis] - centroids)**2).sum(axis=2))
        labels = np.argmin(distances, axis=1)
        centroids = np.array([X_pca[labels == i].mean(axis=0) if len(X_pca[labels==i]) > 0 else centroids[i] for i in range(k)])
        if np.all(old_centroids == centroids):
            break

    score = silhouette_plot(X_pca, labels)
    #print(f"Average Silhouette Score: {score:.4f}")

    if score >= max_score:
        max_score = score
        best_k = k
    
    return best_k

def best_kmeans(best_k):
    #print(f"\nFinal Model for the optimal K = {best_k}")
    random_idx = np.random.choice(X_pca.shape[0], best_k, replace=False)
    centroids = X_pca[random_idx]

    for iteration in range(20):
        old_centroids = centroids.copy()
        distances = np.sqrt(((X_pca[:, np.newaxis] - centroids)**2).sum(axis=2))
        final_labels = np.argmin(distances, axis=1)
        centroids = np.array([X_pca[final_labels == i].mean(axis=0) for i in range(best_k)])
        if np.all(old_centroids == centroids): break

    with open('label.txt', 'w') as f:
        for label in final_labels:
            f.write(f"{label + 1}\n")
    
    return final_labels

def silhoutte_overall_plot(k_values, silhouette_avg_list):
    plt.figure(figsize=(8, 8))
    ks = [1] + list(k_values)
    scores = [0] + silhouette_avg_list
    plt.plot(ks, scores, marker='o', linestyle='-', color='b', linewidth=2)
    for i, txt in enumerate(scores):
        plt.annotate(f"{txt:.2f}", (ks[i], scores[i]), textcoords="offset points", xytext=(0,10), ha='center')
    plt.xlabel('Cluster (K)')
    plt.ylabel('Silhouette Coefficient')
    plt.title('Silhouette Analysis for K=1 to 10')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xticks(range(1, 11))
    plt.savefig('silhouette_line_plot.png')

# MAIN EXECUTION
dataset_file = sys.argv[1]
data_sentences = preprocessing.readfile(dataset_file)
X_pca = preprocessing.vectorize_pca(data_sentences)

k_values = range(2, 11)
plt.figure(figsize=(15, 15))

# Testing K-Means
print("Start Clustering")
for idx, k in enumerate(k_values):
    plt.subplot(3, 3, idx + 1)
    kmeans(k)

# Show Silhouette Grid
#plt.tight_layout()
#plt.subplots_adjust(top=0.95)
#plt.suptitle("Manual Silhouette Combined Plots (K=2 to 10)", fontsize=16)
#plt.show()

# Final Clustering and Line Plot

final_labels = best_kmeans(best_k)
silhoutte_overall_plot(k_values, silhouette_avg_list)

print("Clustering and Silhouette Analysis Done!")