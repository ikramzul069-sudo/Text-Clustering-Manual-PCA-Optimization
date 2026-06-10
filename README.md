# Text Clustering & Manual PCA Optimization

<div align="center">
  <img src="https://img.shields.io/badge/Language-Python-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/Library-NumPy-lightblue.svg" alt="NumPy">
  <img src="https://img.shields.io/badge/Library-Matplotlib-orange.svg" alt="Matplotlib">
</div>

---

## 1. About This Project & File Structure

### Project Description
This project implements text processing, dimensionality reduction (PCA), and clustering (K-Means) algorithms manually from scratch using Python, without relying on high-level machine learning libraries like Scikit-Learn. 

The primary objective of this project is to group text data into optimal clusters through the following stages:
* **Text Processing & Vectorization:** Removing stopwords, converting sentences into word frequency matrices, and normalizing them.
* **Principal Component Analysis (PCA):** Reducing text data dimensionality manually by computing the covariance matrix, eigenvalues, and eigenvectors to project the data into 2 principal components (PC1 and PC2).
* **K-Means Clustering:** Grouping data using the K-Means algorithm for K values ranging from 2 to 10.
* **Silhouette Evaluation:** Calculating the Silhouette Coefficient manually for each iteration to automatically determine the optimal number of clusters (K).

### File Structure & Functionality
Here is a breakdown of what each file in this repository does:
* **`preprocessing.py`**: The script that handles text cleaning (stopword removal), feature extraction (matrix creation), data normalization, and PCA computation to reduce data dimensionality to 2D.
* **`clustering.py`**: The main execution script. This file contains the K-Means algorithm, Silhouette Score calculation, optimal cluster search, and Matplotlib visualizations.
* **`data_train.txt`** *(Input)*: The raw dataset containing a list of sentences (text) to be processed and clustered.
* **`label.txt`** *(Generated)*: An automatically generated text file containing the final cluster labels for each row of text data based on the optimal K value.
* **`silhouette_line_plot.png`** *(Generated)*: The visualization plot showing the comparison of Silhouette scores from K=1 to 10 for performance analysis.

---

## 2. Set-Up
Before running this project, ensure your local environment has the following dependencies installed:

1. **Python:** Python 3.x installed on your system.
2. **Python Libraries:** Install the basic math and visualization packages using `pip`:
```bash
pip install numpy matplotlib
```

## 3. Compilation
Since this project uses Python, traditional compilation (like make or gcc) is not required. Instead, you utilize the Python interpreter to execute the script directly from your terminal.

Ensure all files (preprocessing.py, clustering.py, and data_train.txt) are placed in the same root directory before execution.

## 4. Execution
You run this clustering simulation as a single Python script command through the command line, passing the dataset filename as an argument (sys.argv[1]).

Running the Script:
Open your terminal, navigate to the project directory, and run the following command:
python clustering.py data_train.txt

Expected Results:
Once the program finishes its clustering iterations and mathematical computations, you will get the following results:

Console Output: The terminal will display the file loading status ("--- Files loaded successfully ---"), the start of the clustering process, and finally the completion message "Clustering and Silhouette Analysis Done!".

Visualization Windows: Matplotlib will pop up several graph windows (the PCA scatter plot and the Silhouette plots for evaluation). You may need to close these graph windows for the script to continue processing.

Generated Output Files: Your directory will be updated with new files: label.txt (the clustering result for each sentence) and silhouette_line_plot.png (the K performance graph).
