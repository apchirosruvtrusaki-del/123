#!/bin/bash

echo "=== Pascal LLM Demonstration ==="
echo

echo "This demonstration shows three different implementations of a simple LLM in Pascal:"
echo "1. Basic version - Simple neural network with basic training"
echo "2. Improved version - Better activation functions and weight initialization"
echo "3. Final version - Simplified architecture for better learning"
echo

echo "Compiling all versions..."
make clean
make all

echo
echo "=== Running Basic Version ==="
echo "This version uses a simple feedforward neural network with sigmoid activations."
echo "It demonstrates the basic concepts but may not learn effectively."
echo
./simple_llm

echo
echo "=== Running Improved Version ==="
echo "This version uses ReLU activations, Xavier initialization, and learning rate decay."
echo "It should show better learning progress."
echo
./improved_llm

echo
echo "=== Running Final Version ==="
echo "This version uses a simplified architecture with better training."
echo "It should demonstrate the most effective learning."
echo
./final_llm

echo
echo "=== Summary ==="
echo "All three versions demonstrate different approaches to implementing a simple LLM in Pascal:"
echo "- Neural network architecture with multiple layers"
echo "- Forward propagation for text generation"
echo "- Training algorithms to learn from text data"
echo "- Character-level text generation"
echo
echo "For production use, you would need:"
echo "- More sophisticated architectures (transformers, RNNs)"
echo "- Better optimization algorithms (Adam, RMSprop)"
echo "- Larger datasets and longer training times"
echo "- Word-level or subword tokenization"
echo "- Attention mechanisms and positional encoding"