# Simple LLM Implementation in Pascal

This project demonstrates how to create and train a simple Large Language Model (LLM) using Pascal. The implementation includes two versions: a basic version and an improved version with better training algorithms.

## Features

- **Neural Network Architecture**: Multi-layer perceptron with embedding layer
- **Training**: Basic gradient descent with backpropagation
- **Text Generation**: Next-word prediction with temperature control
- **Vocabulary Management**: Dynamic vocabulary building from training text
- **Matrix Operations**: Custom implementation of matrix and vector operations

## Files

1. **`simple_llm.pas`** - Basic implementation with minimal features
2. **`improved_llm.pas`** - Enhanced version with better training and generation

## Architecture

### Network Structure
- **Embedding Layer**: Converts words to dense vector representations
- **Hidden Layers**: Two fully connected layers with ReLU activation
- **Output Layer**: Softmax layer for next-word probability distribution

### Key Components
- Vocabulary size: Up to 1000 words
- Embedding dimension: 32-64 dimensions
- Hidden layers: 64-128 neurons
- Learning rate: 0.001-0.01

## Compilation and Usage

### Prerequisites
- Free Pascal Compiler (FPC)
- Linux/Unix environment (tested on Ubuntu)

### Installation
```bash
# Install Free Pascal Compiler
sudo apt update
sudo apt install -y fpc

# Compile the programs
fpc simple_llm.pas
fpc improved_llm.pas
```

### Running
```bash
# Run basic version
./simple_llm

# Run improved version
./improved_llm
```

## Code Structure

### Data Types
```pascal
// Matrix and vector types for neural network operations
TMatrix = array of array of Real;
TVector = array of Real;

// Vocabulary management
TVocabulary = record
  WordToIndex: array[0..MAX_VOCAB_SIZE-1] of string;
  IndexToWord: array[0..MAX_VOCAB_SIZE-1] of string;
  Size: Integer;
end;

// Neural network layer
TLinearLayer = record
  Weights: TMatrix;
  Bias: TVector;
  InputSize: Integer;
  OutputSize: Integer;
end;
```

### Key Functions

#### Matrix Operations
- `MatrixVectorMultiply()` - Matrix-vector multiplication
- `VectorAdd()` - Element-wise vector addition
- `ApplyReLU()` - ReLU activation function
- `ApplySoftmax()` - Softmax for probability distribution

#### Model Operations
- `InitializeModel()` - Initialize network weights and biases
- `ForwardPass()` - Forward propagation through the network
- `TrainModel()` - Training loop with gradient descent
- `GenerateText()` - Text generation using trained model

#### Vocabulary Management
- `TokenizeText()` - Simple tokenization (split by spaces/punctuation)
- `AddWordToVocabulary()` - Add words to vocabulary
- `GetWordIndex()` - Get index for a word

## Training Process

1. **Tokenization**: Input text is split into individual words
2. **Vocabulary Building**: Unique words are added to vocabulary with indices
3. **Forward Pass**: Each word is converted to embedding and passed through network
4. **Loss Calculation**: Cross-entropy loss between prediction and target
5. **Backpropagation**: Weights updated using gradient descent
6. **Iteration**: Process repeated for multiple epochs

## Text Generation

The model generates text by:
1. Starting with a seed word
2. Getting embedding for current word
3. Forward pass to get next-word probabilities
4. Selecting word with highest probability
5. Repeating process for desired length

## Example Output

```
Improved Simple LLM in Pascal
=============================
Training improved model...
Vocabulary size: 37
Total tokens: 54
Epoch 20, Average Loss: 6.8451
Epoch 40, Average Loss: 6.7804
...
Training completed!

Testing text generation:
========================
Starting with "the": the cat sat on the mat and looked
Starting with "cat": cat sat on the mat by the window
Starting with "dog": dog ran quickly through the park chasing
```

## Limitations

This is a simplified educational implementation with several limitations:

1. **Simple Architecture**: Only basic feedforward layers, no attention mechanisms
2. **Limited Context**: No sequence modeling, only next-word prediction
3. **Basic Training**: Simple gradient descent without advanced optimizers
4. **Small Scale**: Designed for small vocabularies and simple texts
5. **No GPU Support**: CPU-only implementation

## Educational Value

This implementation demonstrates:
- Basic neural network concepts
- Matrix operations in Pascal
- Text processing and tokenization
- Training loop implementation
- Forward and backward propagation
- Vocabulary management

## Possible Improvements

1. **Add LSTM/GRU layers** for better sequence modeling
2. **Implement attention mechanisms** for longer context
3. **Add advanced optimizers** (Adam, RMSprop)
4. **Improve tokenization** with subword tokenization
5. **Add regularization** (dropout, weight decay)
6. **Implement beam search** for better text generation

## Technical Details

### Memory Management
- Dynamic arrays for flexible matrix sizes
- Proper initialization of all data structures
- Gradient storage for backpropagation

### Numerical Stability
- Xavier/He initialization for weights
- Numerical stability in softmax (subtract max)
- Small epsilon in log calculations

### Training Features
- Batch processing capability
- Learning rate scheduling
- Loss monitoring and reporting

## License

This code is provided for educational purposes. Feel free to use and modify for learning about neural networks and language models.

## References

- Neural Networks and Deep Learning concepts
- Pascal programming language documentation
- Free Pascal Compiler documentation