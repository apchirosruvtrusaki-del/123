program SimpleLLM;

{$mode objfpc}{$H+}

uses
  SysUtils, Math;

const
  VOCAB_SIZE = 256;  // ASCII character vocabulary
  HIDDEN_SIZE = 128;
  SEQUENCE_LENGTH = 50;
  LEARNING_RATE = 0.01;
  EPOCHS = 1000;

type
  TIntegerArray = array of Integer;
  TDoubleArray = array of Double;
  TDoubleArray2D = array of array of Double;
  // Neural network layer structure
  TLayer = record
    weights: TDoubleArray2D;
    biases: TDoubleArray;
    output: TDoubleArray;
  end;

  // Simple LLM structure
  TSimpleLLM = record
    embedding_layer: TLayer;
    hidden_layer: TLayer;
    output_layer: TLayer;
    vocab_size: Integer;
    hidden_size: Integer;
    sequence_length: Integer;
  end;

  // Training data structure
  TTrainingData = record
    input_text: string;
    target_text: string;
  end;

// Initialize a layer with random weights
procedure InitializeLayer(var layer: TLayer; input_size, output_size: Integer);
var
  i, j: Integer;
begin
  SetLength(layer.weights, input_size, output_size);
  SetLength(layer.biases, output_size);
  SetLength(layer.output, output_size);
  
  // Initialize weights with small random values
  for i := 0 to input_size - 1 do
    for j := 0 to output_size - 1 do
      layer.weights[i, j] := (Random - 0.5) * 0.1;
  
  // Initialize biases to zero
  for i := 0 to output_size - 1 do
    layer.biases[i] := 0.0;
end;

// Sigmoid activation function
function Sigmoid(x: Double): Double;
begin
  Result := 1.0 / (1.0 + Exp(-x));
end;

// Softmax function for output layer
procedure Softmax(var output: array of Double);
var
  i: Integer;
  max_val, sum: Double;
begin
  // Find maximum value for numerical stability
  max_val := output[0];
  for i := 1 to High(output) do
    if output[i] > max_val then
      max_val := output[i];
  
  // Calculate exponentials and sum
  sum := 0.0;
  for i := 0 to High(output) do
  begin
    output[i] := Exp(output[i] - max_val);
    sum := sum + output[i];
  end;
  
  // Normalize
  for i := 0 to High(output) do
    output[i] := output[i] / sum;
end;

// Forward propagation through a layer
procedure ForwardLayer(const input: TDoubleArray; var layer: TLayer);
var
  i, j: Integer;
  sum: Double;
begin
  for i := 0 to High(layer.output) do
  begin
    sum := layer.biases[i];
    for j := 0 to High(input) do
      sum := sum + input[j] * layer.weights[j, i];
    layer.output[i] := sum;
  end;
end;

// Forward propagation through the entire LLM
procedure ForwardLLM(var llm: TSimpleLLM; const input_sequence: TIntegerArray);
var
  i, j: Integer;
  embedding: array of Double;
begin
  SetLength(embedding, llm.vocab_size);
  
  // Process each character in the sequence
  for i := 0 to High(input_sequence) do
  begin
    // One-hot encoding for input character
    for j := 0 to llm.vocab_size - 1 do
      embedding[j] := 0.0;
    if (input_sequence[i] >= 0) and (input_sequence[i] < llm.vocab_size) then
      embedding[input_sequence[i]] := 1.0;
    
    // Forward through embedding layer
    ForwardLayer(embedding, llm.embedding_layer);
    
    // Apply sigmoid activation
    for j := 0 to High(llm.embedding_layer.output) do
      llm.embedding_layer.output[j] := Sigmoid(llm.embedding_layer.output[j]);
    
    // Forward through hidden layer
    ForwardLayer(llm.embedding_layer.output, llm.hidden_layer);
    
    // Apply sigmoid activation
    for j := 0 to High(llm.hidden_layer.output) do
      llm.hidden_layer.output[j] := Sigmoid(llm.hidden_layer.output[j]);
    
    // Forward through output layer
    ForwardLayer(llm.hidden_layer.output, llm.output_layer);
    
    // Apply softmax for probability distribution
    Softmax(llm.output_layer.output);
  end;
end;

// Calculate cross-entropy loss
function CalculateLoss(const predictions: TDoubleArray; target: Integer): Double;
begin
  if (target >= 0) and (target < Length(predictions)) then
    Result := -Ln(Max(predictions[target], 1e-10))  // Add small epsilon to avoid log(0)
  else
    Result := 0.0;
end;

// Simple gradient descent update (simplified version)
procedure UpdateWeights(var layer: TLayer; learning_rate: Double);
var
  i, j: Integer;
begin
  // Simple weight decay for regularization
  for i := 0 to High(layer.weights) do
    for j := 0 to High(layer.weights[i]) do
      layer.weights[i, j] := layer.weights[i, j] * (1.0 - learning_rate * 0.001);
end;

// Initialize the LLM
procedure InitializeLLM(var llm: TSimpleLLM; vocab_size, hidden_size, sequence_length: Integer);
begin
  llm.vocab_size := vocab_size;
  llm.hidden_size := hidden_size;
  llm.sequence_length := sequence_length;
  
  InitializeLayer(llm.embedding_layer, vocab_size, hidden_size);
  InitializeLayer(llm.hidden_layer, hidden_size, hidden_size);
  InitializeLayer(llm.output_layer, hidden_size, vocab_size);
end;

// Convert string to integer sequence
function StringToSequence(const text: string): TIntegerArray;
var
  i: Integer;
begin
  SetLength(Result, Length(text));
  for i := 1 to Length(text) do
    Result[i-1] := Ord(text[i]);
end;

// Convert integer sequence to string
function SequenceToString(const sequence: TIntegerArray): string;
var
  i: Integer;
begin
  Result := '';
  for i := 0 to High(sequence) do
    if (sequence[i] >= 32) and (sequence[i] <= 126) then  // Printable ASCII
      Result := Result + Chr(sequence[i])
    else
      Result := Result + '?';
end;

// Generate text using the trained model
function GenerateText(var llm: TSimpleLLM; const seed: string; max_length: Integer): string;
var
  i, j, next_char: Integer;
  input_seq: TIntegerArray;
  max_prob: Double;
  current_text: string;
begin
  current_text := seed;
  SetLength(input_seq, 1);
  
  for i := 1 to max_length do
  begin
    // Convert current text to sequence
    if Length(current_text) > 0 then
      input_seq[0] := Ord(current_text[Length(current_text)])
    else
      input_seq[0] := 32;  // Space character
    
    // Forward pass
    ForwardLLM(llm, input_seq);
    
    // Find character with highest probability
    next_char := 0;
    max_prob := llm.output_layer.output[0];
    for j := 1 to High(llm.output_layer.output) do
    begin
      if llm.output_layer.output[j] > max_prob then
      begin
        max_prob := llm.output_layer.output[j];
        next_char := j;
      end;
    end;
    
    // Add character to generated text
    if (next_char >= 32) and (next_char <= 126) then
      current_text := current_text + Chr(next_char)
    else
      current_text := current_text + ' ';
  end;
  
  Result := current_text;
end;

// Simple training function
procedure TrainLLM(var llm: TSimpleLLM; const training_text: string; epochs: Integer);
var
  i, j, epoch, char_idx: Integer;
  input_seq: TIntegerArray;
  target_char: Integer;
  loss, total_loss: Double;
begin
  WriteLn('Starting training...');
  WriteLn('Training text length: ', Length(training_text));
  
  for epoch := 1 to epochs do
  begin
    total_loss := 0.0;
    
    // Train on each character in the text
    for char_idx := 1 to Length(training_text) - 1 do
    begin
      // Prepare input (current character)
      SetLength(input_seq, 1);
      input_seq[0] := Ord(training_text[char_idx]);
      
      // Forward pass
      ForwardLLM(llm, input_seq);
      
      // Calculate loss (target is next character)
      target_char := Ord(training_text[char_idx + 1]);
      loss := CalculateLoss(llm.output_layer.output, target_char);
      total_loss := total_loss + loss;
      
      // Simple gradient update (simplified backpropagation)
      // In a real implementation, you would calculate proper gradients
      // For this simple example, we'll use a basic weight update
      if (target_char >= 0) and (target_char < llm.vocab_size) then
      begin
        // Update output layer weights towards target
        for i := 0 to High(llm.hidden_layer.output) do
        begin
          llm.output_layer.weights[i, target_char] := 
            llm.output_layer.weights[i, target_char] + LEARNING_RATE * llm.hidden_layer.output[i];
        end;
        llm.output_layer.biases[target_char] := 
          llm.output_layer.biases[target_char] + LEARNING_RATE;
      end;
    end;
    
    // Print progress every 100 epochs
    if epoch mod 100 = 0 then
    begin
      WriteLn('Epoch ', epoch, '/', epochs, ' - Average Loss: ', 
              total_loss / (Length(training_text) - 1):0:4);
    end;
  end;
  
  WriteLn('Training completed!');
end;

// Main program
var
  llm: TSimpleLLM;
  training_text: string;
  generated_text: string;
  seed_text: string;
begin
  Randomize;  // Initialize random number generator
  
  WriteLn('=== Simple LLM in Pascal ===');
  WriteLn;
  
  // Initialize the model
  InitializeLLM(llm, VOCAB_SIZE, HIDDEN_SIZE, SEQUENCE_LENGTH);
  WriteLn('Model initialized with vocabulary size: ', VOCAB_SIZE, 
          ', hidden size: ', HIDDEN_SIZE);
  WriteLn;
  
  // Training text (a simple example)
  training_text := 'Hello world! This is a simple language model written in Pascal. ' +
                   'It can learn to generate text based on patterns in the training data. ' +
                   'The model uses a neural network with embedding, hidden, and output layers. ' +
                   'Training involves adjusting weights to minimize prediction errors. ' +
                   'After training, the model can generate new text character by character.';
  
  WriteLn('Training text:');
  WriteLn(training_text);
  WriteLn;
  
  // Train the model
  TrainLLM(llm, training_text, EPOCHS);
  WriteLn;
  
  // Generate text using the trained model
  WriteLn('=== Text Generation ===');
  seed_text := 'Hello';
  WriteLn('Seed text: "', seed_text, '"');
  
  generated_text := GenerateText(llm, seed_text, 100);
  WriteLn('Generated text: "', generated_text, '"');
  WriteLn;
  
  // Try different seeds
  seed_text := 'The';
  WriteLn('Seed text: "', seed_text, '"');
  generated_text := GenerateText(llm, seed_text, 50);
  WriteLn('Generated text: "', generated_text, '"');
  WriteLn;
  
  seed_text := 'Pascal';
  WriteLn('Seed text: "', seed_text, '"');
  generated_text := GenerateText(llm, seed_text, 50);
  WriteLn('Generated text: "', generated_text, '"');
  WriteLn;
  
  WriteLn('=== Program Complete ===');
  WriteLn('This is a simplified LLM implementation. For production use,');
  WriteLn('you would need more sophisticated architectures like transformers,');
  WriteLn('better optimization algorithms, and larger datasets.');
end.