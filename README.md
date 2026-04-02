# NumPy Neural Network: The XOR Challenge

This project is a from-scratch implementation of a Multi-Layer Perceptron (MLP) built using only NumPy. The goal was to solve the non-linear XOR problem in under 2 hours without using high-level frameworks like PyTorch or TensorFlow.

## Project Overview
The XOR (Exclusive OR) problem is a classic hurdle in AI history. Because the data is not linearly separable, it requires at least one hidden layer with non-linear activation functions to solve.

## Architecture

Input Layer: 2 Neurons (representing the binary inputs).

Hidden Layer: 3 Neurons (to capture non-linear patterns).

Output Layer: 1 Neuron (the final prediction).

Activation: Sigmoid Function.

## Features
Forward Propagation: Manual matrix multiplication (Z=XW+b) and activation.

Backpropagation: Implementation of the Chain Rule to calculate gradients (dW, db).

Gradient Descent: Iterative weight updates to minimize Mean Squared Error (MSE).

## Quick Start
Ensure you have NumPy installed: pip install numpy

Run the script: python xor_nn.py

## Results
The model typically converges within 10,000 epochs with a learning rate of 0.5, achieving a loss near 0.001.
