# Knowledge Distillation: MNIST Digit Recognition (MLOps Lab 6)

This project demonstrates the power of **Knowledge Distillation (KD)** by compressing a deep Convolutional Neural Network (Teacher) into a shallow, lightweight network (Student) using the MNIST dataset.

The goal is to transfer the generalization capabilities of the large model to the smaller model, achieving high accuracy with a fraction of the parameters.

## File Overview

- **`knowledge_distillation.ipynb`**: The complete implementation notebook containing:
  1.  **Data Loading**: Preprocessing MNIST data (normalization, reshaping).
  2.  **Model Creation**: Defining the Teacher (Deep CNN) and Student (Shallow CNN) architectures.
  3.  **Distiller Class**: Custom Keras model implementing the KD loss function with **KL Divergence**.
  4.  **Training & Evaluation**: Training the teacher, distilling to the student, and training a baseline student from scratch for comparison.
  5.  **Visualization**: Plotting training curves and visualizing predictions.

## Model Architectures

### 1. Teacher Model (Deep CNN)
-   **Structure**: 3 Convolutional Blocks with Batch Normalization and Dropout.
-   **Complexity**: ~207,594 parameters.
-   **Role**: Acts as the expert, providing "soft targets" (probability distributions) that reveal dark knowledge about class similarities.

### 2. Student Model (Shallow CNN)
-   **Structure**: 2 Convolutional Layers with Max Pooling (No BatchNorm/Dropout).
-   **Complexity**: ~30,762 parameters.
-   **Compression**: **~6.7x smaller** than the Teacher.

## Distillation Process

The Student minimizes a combined loss function:
$$ \mathcal{L} = \alpha \mathcal{L}_{student} + (1 - \alpha) T^2 \mathcal{L}_{distillation} $$

-   **Student Loss ($\mathcal{L}_{student}$)**: Standard Cross-Entropy loss against ground truth labels.
-   **Distillation Loss ($\mathcal{L}_{distillation}$)**: KL Divergence between the Teacher's and Student's soft predictions.
-   **Temperature ($T=10$)**: Softens the output probabilities to expose more information from the Teacher.
-   **Alpha ($\alpha=0.1$)**: Weights the importance of hard labels vs. soft teacher targets.

## Results

| Model | Test Accuracy | Parameters | Compression |
| :--- | :---: | :---: | :---: |
| **Teacher (Deep CNN)** | **99.21%** | 207,594 | 1.0x |
| **Student (Distilled)** | **98.48%** | 30,762 | **6.7x** |
| Student (Scratch) | 98.12% | 30,762 | 6.7x |

**Key Finding**: The Distilled Student outperforms the Student trained from scratch by **+0.36%**, demonstrating effective knowledge transfer.

---
