import sys
import numpy as np
import matplotlib.pyplot as plt

def readfile(filename):
    try:
        f = open(filename)
        next(f)
        text = f.readlines()
        print("--- Files loaded successfully ---")
        sentences = []

    except Exception as e:
        print(f"Error loading files: {e}")

    for line in text:
        parts = line.split(None, 1)
        if len(parts) > 1:
            sentences.append(parts[1])
    
    return sentences

def vectorize_pca(sentences):

    #Stopword removal
    stopwords = [
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", 
    "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", 
    "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", 
    "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", 
    "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", 
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", 
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", 
    "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", 
    "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", 
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", 
    "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
    ]

    all_words = []
    for s in sentences:
        all_words.extend(s.lower().split())

    vocab = sorted(list(set([w for w in all_words if w not in stopwords]))) 

    #Vectorization
    matrix = []
    for s in sentences:
        tokens = s.lower().split()
        row = [tokens.count(word) for word in vocab]
        matrix.append(row)
    X_manual = np.array(matrix)

    #Normalization
    squared_X = X_manual ** 2
    lengths = np.sqrt(np.sum(squared_X, axis=1))
    X_normalized = X_manual / (lengths[:, np.newaxis] + 1e-9)

    #PCA
    mean_vec = np.mean(X_normalized, axis=0)
    X_centered = X_normalized - mean_vec
    cov_matrix = np.cov(X_centered.T)
    eigen_values, eigen_vectors = np.linalg.eig(cov_matrix)
    idx = eigen_values.argsort()[::-1]
    top_vectors = eigen_vectors[:, idx[:2]]
    X_pca_manual = np.dot(X_centered, top_vectors)
    X_pca = np.real(X_pca_manual)

    return X_pca

def makeplot(X_pca):
    plt.figure(figsize=(8, 6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.5, s=10)
    plt.title("Scatter Plot")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()