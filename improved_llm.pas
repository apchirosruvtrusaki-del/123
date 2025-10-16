program ImprovedLLM;

{$mode objfpc}{$H+}

uses
  SysUtils, Math;

const
  VOCAB_SIZE = 128;  // Reduced vocabulary for better learning
  HIDDEN_SIZE = 64;  // Smaller hidden size for faster training
  SEQUENCE_LENGTH = 20;
  LEARNING_RATE = 0.1;
  EPOCHS = 2000;

type
  TIntegerArray = array of Integer;
  TDoubleArray = array of Double;
  TDoubleArray2D = array of array of Double;

  // Neural network layer structure
  TLayer = record
    weights: TDoubleArray2D;
    biases: TDoubleArray;
    output: TDoubleArray;
    input: TDoubleArray;  // Store input for backpropagation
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

// Initialize a layer with random weights
procedure InitializeLayer(var layer: TLayer; input_size, output_size: Integer);
var
  i, j: Integer;
begin
  SetLength(layer.weights, input_size, output_size);
  SetLength(layer.biases, output_size);
  SetLength(layer.output, output_size);
  SetLength(layer.input, input_size);
  
  // Initialize weights with Xavier initialization
  for i := 0 to input_size - 1 do
    for j := 0 to output_size - 1 do
      layer.weights[i, j] := (Random - 0.5) * Sqrt(2.0 / (input_size + output_size));
  
  // Initialize biases to zero
  for i := 0 to output_size - 1 do
    layer.biases[i] := 0.0;
end;

// ReLU activation function
function ReLU(x: Double): Double;
begin
  if x > 0 then
    Result := x
  else
    Result := 0.0;
end;

// ReLU derivative
function ReLUDerivative(x: Double): Double;
begin
  if x > 0 then
    Result := 1.0
  else
    Result := 0.0;
end;

// Softmax function for output layer
procedure Softmax(var output: TDoubleArray);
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
  // Store input for backpropagation
  for i := 0 to High(input) do
    layer.input[i] := input[i];
  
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
  embedding: TDoubleArray;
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
    
    // Apply ReLU activation
    for j := 0 to High(llm.embedding_layer.output) do
      llm.embedding_layer.output[j] := ReLU(llm.embedding_layer.output[j]);
    
    // Forward through hidden layer
    ForwardLayer(llm.embedding_layer.output, llm.hidden_layer);
    
    // Apply ReLU activation
    for j := 0 to High(llm.hidden_layer.output) do
      llm.hidden_layer.output[j] := ReLU(llm.hidden_layer.output[j]);
    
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

// Convert string to integer sequence (mapping to smaller vocabulary)
function StringToSequence(const text: string): TIntegerArray;
var
  i: Integer;
  char_val: Integer;
begin
  SetLength(Result, Length(text));
  for i := 1 to Length(text) do
  begin
    char_val := Ord(text[i]);
    // Map ASCII to smaller vocabulary (32-127 -> 0-95)
    if (char_val >= 32) and (char_val <= 127) then
      Result[i-1] := char_val - 32
    else
      Result[i-1] := 0;  // Unknown character maps to space
  end;
end;

// Convert integer sequence to string
function SequenceToString(const sequence: TIntegerArray): string;
var
  i: Integer;
begin
  Result := '';
  for i := 0 to High(sequence) do
  begin
    if (sequence[i] >= 0) and (sequence[i] < VOCAB_SIZE) then
      Result := Result + Chr(sequence[i] + 32)
    else
      Result := Result + '?';
  end;
end;

// Generate text using the trained model
function GenerateText(var llm: TSimpleLLM; const seed: string; max_length: Integer): string;
var
  i, j, next_char: Integer;
  input_seq: TIntegerArray;
  max_prob: Double;
  current_text: string;
  seed_seq: TIntegerArray;
begin
  current_text := seed;
  SetLength(input_seq, 1);
  seed_seq := StringToSequence(seed);
  
  for i := 1 to max_length do
  begin
    // Use the last character of current text
    if Length(current_text) > 0 then
    begin
      seed_seq := StringToSequence(current_text);
      input_seq[0] := seed_seq[High(seed_seq)];
    end
    else
      input_seq[0] := 0;  // Space character
    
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
    if (next_char >= 0) and (next_char < VOCAB_SIZE) then
      current_text := current_text + Chr(next_char + 32)
    else
      current_text := current_text + ' ';
  end;
  
  Result := current_text;
end;

// Improved training function with better weight updates
procedure TrainLLM(var llm: TSimpleLLM; const training_text: string; epochs: Integer);
var
  i, j, epoch, char_idx: Integer;
  input_seq: TIntegerArray;
  target_char: Integer;
  loss, total_loss: Double;
  error: Double;
  learning_rate: Double;
begin
  WriteLn('Starting training...');
  WriteLn('Training text length: ', Length(training_text));
  
  for epoch := 1 to epochs do
  begin
    total_loss := 0.0;
    learning_rate := LEARNING_RATE * (1.0 - epoch / epochs);  // Learning rate decay
    
    // Train on each character in the text
    for char_idx := 1 to Length(training_text) - 1 do
    begin
      // Prepare input (current character)
      SetLength(input_seq, 1);
      input_seq[0] := Ord(training_text[char_idx]) - 32;
      if input_seq[0] < 0 then input_seq[0] := 0;
      if input_seq[0] >= VOCAB_SIZE then input_seq[0] := VOCAB_SIZE - 1;
      
      // Forward pass
      ForwardLLM(llm, input_seq);
      
      // Calculate loss (target is next character)
      target_char := Ord(training_text[char_idx + 1]) - 32;
      if target_char < 0 then target_char := 0;
      if target_char >= VOCAB_SIZE then target_char := VOCAB_SIZE - 1;
      
      loss := CalculateLoss(llm.output_layer.output, target_char);
      total_loss := total_loss + loss;
      
      // Improved weight update with error signal
      error := 1.0 - llm.output_layer.output[target_char];
      
      // Update output layer weights
      for i := 0 to High(llm.hidden_layer.output) do
      begin
        llm.output_layer.weights[i, target_char] := 
          llm.output_layer.weights[i, target_char] + learning_rate * error * llm.hidden_layer.output[i];
      end;
      llm.output_layer.biases[target_char] := 
        llm.output_layer.biases[target_char] + learning_rate * error;
      
      // Update hidden layer weights (simplified)
      for i := 0 to High(llm.embedding_layer.output) do
      begin
        for j := 0 to High(llm.hidden_layer.output) do
        begin
          llm.hidden_layer.weights[i, j] := 
            llm.hidden_layer.weights[i, j] + learning_rate * 0.1 * error * llm.embedding_layer.output[i];
        end;
      end;
      
      // Update embedding layer weights (simplified)
      for i := 0 to VOCAB_SIZE - 1 do
      begin
        for j := 0 to High(llm.embedding_layer.output) do
        begin
          if input_seq[0] = i then
            llm.embedding_layer.weights[i, j] := 
              llm.embedding_layer.weights[i, j] + learning_rate * 0.1 * error;
        end;
      end;
    end;
    
    // Print progress every 200 epochs
    if epoch mod 200 = 0 then
    begin
      WriteLn('Epoch ', epoch, '/', epochs, ' - Average Loss: ', 
              total_loss / (Length(training_text) - 1):0:4, ' - LR: ', learning_rate:0:4);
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
  
  WriteLn('=== Improved Simple LLM in Pascal ===');
  WriteLn;
  
  // Initialize the model
  InitializeLLM(llm, VOCAB_SIZE, HIDDEN_SIZE, SEQUENCE_LENGTH);
  WriteLn('Model initialized with vocabulary size: ', VOCAB_SIZE, 
          ', hidden size: ', HIDDEN_SIZE);
  WriteLn;
  
  // Training text (a simple example)
  training_text := 'hello world this is a simple language model written in pascal ' +
                   'it can learn to generate text based on patterns in the training data ' +
                   'the model uses a neural network with embedding hidden and output layers ' +
                   'training involves adjusting weights to minimize prediction errors ' +
                   'after training the model can generate new text character by character ' +
                   'this is a demonstration of machine learning in pascal programming language';
  
  WriteLn('Training text:');
  WriteLn(training_text);
  WriteLn;
  
  // Train the model
  TrainLLM(llm, training_text, EPOCHS);
  WriteLn;
  
  // Generate text using the trained model
  WriteLn('=== Text Generation ===');
  seed_text := 'hello';
  WriteLn('Seed text: "', seed_text, '"');
  
  generated_text := GenerateText(llm, seed_text, 50);
  WriteLn('Generated text: "', generated_text, '"');
  WriteLn;
  
  // Try different seeds
  seed_text := 'the';
  WriteLn('Seed text: "', seed_text, '"');
  generated_text := GenerateText(llm, seed_text, 30);
  WriteLn('Generated text: "', generated_text, '"');
  WriteLn;
  
  seed_text := 'pascal';
  WriteLn('Seed text: "', seed_text, '"');
  generated_text := GenerateText(llm, seed_text, 30);
  WriteLn('Generated text: "', generated_text, '"');
  WriteLn;
  
  seed_text := 'model';
  WriteLn('Seed text: "', seed_text, '"');
  generated_text := GenerateText(llm, seed_text, 30);
  WriteLn('Generated text: "', generated_text, '"');
  WriteLn;
  
  WriteLn('=== Program Complete ===');
  WriteLn('This improved version uses:');
  WriteLn('- ReLU activation functions');
  WriteLn('- Xavier weight initialization');
  WriteLn('- Learning rate decay');
  WriteLn('- Better error propagation');
  WriteLn('- Smaller vocabulary for faster learning');
end.