# Digit Recognition using Neural Network

A neural network implemented **from scratch** using Python and NumPy to recognize 
handwritten digits from the MNIST dataset. No ML libraries used — pure backpropagation!

## Project Overview
This project was built as part of a 5th Semester Mini Project at Graphic Era University.
It implements a neural network with one hidden layer trained using the 
backpropagation algorithm with Stochastic Gradient Descent (SGD).

## Results
| Model | Accuracy | Training Time |
|---|---|---|
| Binary (3 vs 8) | 99.40% | ~13 minutes |
| Multi-class (0-9) | 96.89% | ~21 minutes |

## Network Architecture
- Input Layer  : 784 units (28×28 pixels)
- Hidden Layer : 100 units (Sigmoid activation)
- Output Layer : 1 unit for binary / 10 units for multi-class

## Features
- Load and visualize MNIST digits
- Binary classification (digit 3 vs digit 8)
- Multi-class classification (digits 0-9)
- Backpropagation implemented from first principles
- Stochastic Gradient Descent with decaying learning rate (1/√t)
- Early stopping based on loss change threshold

## Requirements
pip install numpy matplotlib

## How to Run
python Digitrecognition.py

## Dataset
MNIST handwritten digit dataset
- 60,000 training samples
- 10,000 test samples
- 784 features per sample (28×28 pixels)