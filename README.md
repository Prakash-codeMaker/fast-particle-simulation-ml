

# Fast Particle Shower Simulation using Machine Learning (CERN-inspired)

## Overview
This project demonstrates the application of machine learning to significantly accelerate particle shower simulations, a computationally intensive task in high-energy physics. By developing a surrogate model using a PyTorch neural network, we can predict energy deposition patterns orders of magnitude faster than traditional Monte Carlo methods, while maintaining high accuracy.

## Motivation
High-energy physics experiments, such as those at CERN's Large Hadron Collider (LHC), generate vast amounts of data. Simulating particle interactions and detector responses accurately is crucial for data interpretation and detector design, but traditional methods like Geant4 Monte Carlo simulations are extremely slow and resource-intensive. This computational bottleneck necessitates faster simulation techniques, for which machine learning offers a powerful solution.

## Dataset
We used a synthetic dataset of **75,000 samples** designed to mimic realistic particle physics data. The dataset includes:
*   **Features:** `particle_energy` (GeV), `incident_angle` (degrees), `detector_layer` (simplified depth index), `material_density` (arbitrary units).
*   **Target:** `energy_deposit` (arbitrary units).
The dataset incorporates physics-inspired non-linear relationships and Gaussian noise to simulate detector limitations and statistical fluctuations.

## Model Architecture
A simple yet effective feedforward neural network was built using PyTorch:
*   **Input Layer:** 4 neurons (for the features).
*   **Hidden Layers:** Three fully connected layers with ReLU activation functions:
    *   First hidden layer: 64 neurons
    *   Second hidden layer: 32 neurons
    *   Third hidden layer: 16 neurons
*   **Output Layer:** 1 neuron (for `energy_deposit` prediction) with no activation.

The model was trained for 100 epochs using Mean Squared Error (MSE) as the loss function and the Adam optimizer.

## Key Results
Our machine learning surrogate model achieved a significant performance and efficiency gain:
*   **Model Accuracy (R² on test set):** **0.8555**
*   **Simulated Monte Carlo Time (1000 samples):** **6.4509 seconds**
*   **ML Inference Time (1000 samples):** **0.003423 seconds**
*   **Speedup Achieved:** **1884.33×**

These results demonstrate that the ML model can provide predictions nearly **1884 times faster** than a simulated traditional approach, with strong predictive accuracy.

## Visualizations

### Distribution of Energy Deposit
![Distribution of Energy Deposit](images/energy_deposit_distribution.png)

### Correlation Matrix
![Correlation Matrix](images/correlation_matrix.png)

### Actual vs. Predicted Energy Deposit
![Actual vs Predicted](images/actual_vs_predicted.png)

### Residual Plot
![Residual Plot](images/residual_plot.png)

### Histogram of Residuals
![Histogram of Residuals](images/histogram_of_residuals.png)

## Conclusion
This project successfully validated the potential of machine learning to serve as an efficient and accurate surrogate for complex particle shower simulations. The achieved speedup is critical for modern high-energy physics, enabling faster detector design, real-time data analysis, and expanded scientific discovery through the simulation of larger event statistics. ML models can approximate macroscopic physical behaviors without explicit, iterative calculations, thereby revolutionizing computational workflows in the field.

## Usage
To run this notebook:
1.  Open the `.ipynb` file in Google Colab.
2.  Ensure all cells are run sequentially from top to bottom to establish dependencies and variable definitions.

## Requirements
The following Python libraries are required:
*   `numpy`
*   `pandas`
*   `matplotlib`
*   `seaborn`
*   `scikit-learn`
*   `torch`
*   `tqdm`

These can be installed via `pip install numpy pandas matplotlib seaborn scikit-learn torch tqdm`.
