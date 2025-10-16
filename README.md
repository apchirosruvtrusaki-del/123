# Simple LLM in Pascal

This project implements three different versions of a basic Large Language Model (LLM) in Pascal that can learn from text data and generate new text. Each version demonstrates different approaches and improvements in neural network implementation.

## Features

### Version 1: Basic LLM (`simple_llm.pas`)
- **Neural Network Architecture**: Simple feedforward neural network with:
  - Embedding layer for character representation
  - Hidden layer with sigmoid activation
  - Output layer with softmax for probability distribution
- **Training**: Basic gradient descent approach
- **Vocabulary**: Full ASCII character set (256 characters)

### Version 2: Improved LLM (`improved_llm.pas`)
- **Enhanced Architecture**: Uses ReLU activations and Xavier weight initialization
- **Better Training**: Learning rate decay and improved error propagation
- **Optimized Vocabulary**: Reduced to 128 characters for faster learning
- **Advanced Features**: Better weight updates and regularization

### Version 3: Final LLM (`final_llm.pas`)
- **Simplified Architecture**: Streamlined neural network design
- **Efficient Training**: Optimized for better character pattern learning
- **Compact Vocabulary**: 95 printable ASCII characters (32-126)
- **Robust Implementation**: Most stable and effective version

### Common Features
- **Text Generation**: Generates new text character by character based on learned patterns
- **Character-level Processing**: Works with individual characters as tokens
- **Training Progress**: Shows loss reduction during training
- **Multiple Seed Support**: Can generate text from different starting phrases

## Requirements

- Free Pascal Compiler (FPC)
- Linux/Unix environment (or compatible system)

## Installation

1. Install Free Pascal Compiler:
   ```bash
   make install-deps
   ```

   Or install manually:
   - Ubuntu/Debian: `sudo apt-get install fpc`
   - CentOS/RHEL: `sudo yum install fpc`
   - Arch Linux: `sudo pacman -S fpc`

## Usage

### Quick Demo

```bash
# Run the complete demonstration
./demo.sh
```

### Individual Versions

```bash
# Build all versions
make all

# Run specific versions
make run              # Basic version
make run-improved     # Improved version  
make run-final        # Final version

# Or run directly
./simple_llm
./improved_llm
./final_llm
```

### Manual Compilation

```bash
# Basic version
fpc -O2 -Sg -gl -osimple_llm simple_llm.pas
./simple_llm

# Improved version
fpc -O2 -Sg -gl -oimproved_llm improved_llm.pas
./improved_llm

# Final version
fpc -O2 -Sg -gl -ofinal_llm final_llm.pas
./final_llm
```

## How It Works

1. **Initialization**: The model initializes with random weights for three layers:
   - Embedding layer (vocab_size → hidden_size)
   - Hidden layer (hidden_size → hidden_size)
   - Output layer (hidden_size → vocab_size)

2. **Training**: 
   - Processes the training text character by character
   - Uses one-hot encoding for input characters
   - Applies forward propagation through all layers
   - Calculates cross-entropy loss
   - Updates weights using a simplified gradient descent

3. **Text Generation**:
   - Takes a seed text as input
   - Generates one character at a time
   - Uses the character with highest probability from the output layer
   - Continues for the specified length

## Configuration

You can modify these constants in the source code:

```pascal
const
  VOCAB_SIZE = 256;        // ASCII character vocabulary size
  HIDDEN_SIZE = 128;       // Size of hidden layer
  SEQUENCE_LENGTH = 50;    // Maximum sequence length
  LEARNING_RATE = 0.01;    // Learning rate for training
  EPOCHS = 1000;           // Number of training epochs
```

## Example Output

The program will:
1. Display the training text
2. Show training progress every 100 epochs
3. Generate text using different seed phrases
4. Display the generated text

## Limitations

This is a simplified implementation for educational purposes:

- **No Backpropagation**: Uses a simplified weight update instead of proper backpropagation
- **No Attention Mechanism**: Lacks the transformer architecture of modern LLMs
- **Limited Context**: Only considers the previous character for prediction
- **Small Vocabulary**: Limited to ASCII characters
- **Basic Training**: Uses simple gradient descent without advanced optimizers

## Extending the Model

To improve the model, consider:

1. **Implementing proper backpropagation**
2. **Adding more layers or different architectures**
3. **Using word-level tokenization instead of character-level**
4. **Implementing attention mechanisms**
5. **Adding dropout and regularization**
6. **Using better optimization algorithms (Adam, RMSprop)**
7. **Training on larger datasets**

## License

This project is for educational purposes. Feel free to modify and extend it for learning about neural networks and language models.