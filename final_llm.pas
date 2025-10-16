program FinalLLM;

{$mode objfpc}{$H+}

uses
  SysUtils, Math;

const
  VOCAB_SIZE = 95;   // Printable ASCII characters (32-126)
  HIDDEN_SIZE = 32;  // Smaller for faster training
  LEARNING_RATE = 0.5;
  EPOCHS = 5000;

type
  TIntegerArray = array of Integer;
  TDoubleArray = array of Double;
  TDoubleArray2D = array of array of Double;

  // Simple neural network
  TNeuralNetwork = record
    input_size: Integer;
    hidden_size: Integer;
    output_size: Integer;
    w1: TDoubleArray2D;  // input to hidden weights
    w2: TDoubleArray2D;  // hidden to output weights
    b1: TDoubleArray;    // hidden biases
    b2: TDoubleArray;    // output biases
  end;

// Initialize neural network
procedure InitializeNetwork(var nn: TNeuralNetwork; input_size, hidden_size, output_size: Integer);
var
  i, j: Integer;
begin
  nn.input_size := input_size;
  nn.hidden_size := hidden_size;
  nn.output_size := output_size;
  
  // Initialize weights and biases
  SetLength(nn.w1, input_size, hidden_size);
  SetLength(nn.w2, hidden_size, output_size);
  SetLength(nn.b1, hidden_size);
  SetLength(nn.b2, output_size);
  
  // Xavier initialization
  for i := 0 to input_size - 1 do
    for j := 0 to hidden_size - 1 do
      nn.w1[i, j] := (Random - 0.5) * Sqrt(2.0 / (input_size + hidden_size));
  
  for i := 0 to hidden_size - 1 do
    for j := 0 to output_size - 1 do
      nn.w2[i, j] := (Random - 0.5) * Sqrt(2.0 / (hidden_size + output_size));
  
  // Initialize biases to zero
  for i := 0 to hidden_size - 1 do
    nn.b1[i] := 0.0;
  for i := 0 to output_size - 1 do
    nn.b2[i] := 0.0;
end;

// Sigmoid activation
function Sigmoid(x: Double): Double;
begin
  Result := 1.0 / (1.0 + Exp(-x));
end;

// Softmax function
procedure Softmax(var output: TDoubleArray);
var
  i: Integer;
  max_val, sum: Double;
begin
  max_val := output[0];
  for i := 1 to High(output) do
    if output[i] > max_val then
      max_val := output[i];
  
  sum := 0.0;
  for i := 0 to High(output) do
  begin
    output[i] := Exp(output[i] - max_val);
    sum := sum + output[i];
  end;
  
  for i := 0 to High(output) do
    output[i] := output[i] / sum;
end;

// Forward pass
procedure ForwardPass(var nn: TNeuralNetwork; const input: TDoubleArray; var hidden, output: TDoubleArray);
var
  i, j: Integer;
  sum: Double;
begin
  SetLength(hidden, nn.hidden_size);
  SetLength(output, nn.output_size);
  
  // Input to hidden
  for i := 0 to nn.hidden_size - 1 do
  begin
    sum := nn.b1[i];
    for j := 0 to nn.input_size - 1 do
      sum := sum + input[j] * nn.w1[j, i];
    hidden[i] := Sigmoid(sum);
  end;
  
  // Hidden to output
  for i := 0 to nn.output_size - 1 do
  begin
    sum := nn.b2[i];
    for j := 0 to nn.hidden_size - 1 do
      sum := sum + hidden[j] * nn.w2[j, i];
    output[i] := sum;
  end;
  
  Softmax(output);
end;

// Convert character to one-hot vector
procedure CharToVector(ch: Char; var vector: TDoubleArray);
var
  i: Integer;
  char_val: Integer;
begin
  SetLength(vector, VOCAB_SIZE);
  for i := 0 to VOCAB_SIZE - 1 do
    vector[i] := 0.0;
  
  char_val := Ord(ch) - 32;
  if (char_val >= 0) and (char_val < VOCAB_SIZE) then
    vector[char_val] := 1.0;
end;

// Convert vector to character
function VectorToChar(const vector: TDoubleArray): Char;
var
  i, max_idx: Integer;
  max_val: Double;
begin
  max_idx := 0;
  max_val := vector[0];
  for i := 1 to High(vector) do
  begin
    if vector[i] > max_val then
    begin
      max_val := vector[i];
      max_idx := i;
    end;
  end;
  
  if (max_idx >= 0) and (max_idx < VOCAB_SIZE) then
    Result := Chr(max_idx + 32)
  else
    Result := ' ';
end;

// Train the network
procedure TrainNetwork(var nn: TNeuralNetwork; const text: string; epochs: Integer);
var
  i, j, k, epoch, char_idx: Integer;
  input_vec, hidden, output: TDoubleArray;
  target_char: Integer;
  error: Double;
  learning_rate: Double;
  total_loss: Double;
begin
  WriteLn('Training network...');
  WriteLn('Text length: ', Length(text));
  
  for epoch := 1 to epochs do
  begin
    total_loss := 0.0;
    learning_rate := LEARNING_RATE * (1.0 - epoch / epochs);
    
    for char_idx := 1 to Length(text) - 1 do
    begin
      // Prepare input and target
      CharToVector(text[char_idx], input_vec);
      target_char := Ord(text[char_idx + 1]) - 32;
      if target_char < 0 then target_char := 0;
      if target_char >= VOCAB_SIZE then target_char := VOCAB_SIZE - 1;
      
      // Forward pass
      ForwardPass(nn, input_vec, hidden, output);
      
      // Calculate loss
      total_loss := total_loss + -Ln(Max(output[target_char], 1e-10));
      
      // Simple gradient update
      error := 1.0 - output[target_char];
      
      // Update output layer
      for i := 0 to nn.hidden_size - 1 do
        nn.w2[i, target_char] := nn.w2[i, target_char] + learning_rate * error * hidden[i];
      nn.b2[target_char] := nn.b2[target_char] + learning_rate * error;
      
      // Update hidden layer (simplified)
      for i := 0 to nn.input_size - 1 do
      begin
        for j := 0 to nn.hidden_size - 1 do
        begin
          nn.w1[i, j] := nn.w1[i, j] + learning_rate * 0.1 * error * input_vec[i];
        end;
      end;
      
      for i := 0 to nn.hidden_size - 1 do
        nn.b1[i] := nn.b1[i] + learning_rate * 0.1 * error;
    end;
    
    if epoch mod 500 = 0 then
    begin
      WriteLn('Epoch ', epoch, '/', epochs, ' - Loss: ', 
              total_loss / (Length(text) - 1):0:4, ' - LR: ', learning_rate:0:4);
    end;
  end;
  
  WriteLn('Training completed!');
end;

// Generate text
function GenerateText(var nn: TNeuralNetwork; const seed: string; max_length: Integer): string;
var
  i: Integer;
  input_vec, hidden, output: TDoubleArray;
  current_char: Char;
begin
  Result := seed;
  
  for i := 1 to max_length do
  begin
    // Use last character as input
    if Length(Result) > 0 then
      current_char := Result[Length(Result)]
    else
      current_char := ' ';
    
    // Forward pass
    CharToVector(current_char, input_vec);
    ForwardPass(nn, input_vec, hidden, output);
    
    // Get next character
    current_char := VectorToChar(output);
    Result := Result + current_char;
  end;
end;

// Main program
var
  nn: TNeuralNetwork;
  training_text: string;
  generated_text: string;
  seed_text: string;
begin
  Randomize;
  
  WriteLn('=== Final Simple LLM in Pascal ===');
  WriteLn;
  
  // Initialize network
  InitializeNetwork(nn, VOCAB_SIZE, HIDDEN_SIZE, VOCAB_SIZE);
  WriteLn('Network initialized: ', VOCAB_SIZE, ' input -> ', HIDDEN_SIZE, ' hidden -> ', VOCAB_SIZE, ' output');
  WriteLn;
  
  // Training text
  training_text := 'hello world this is a simple language model written in pascal ' +
                   'it can learn to generate text based on patterns in the training data ' +
                   'the model uses a neural network with input hidden and output layers ' +
                   'training involves adjusting weights to minimize prediction errors ' +
                   'after training the model can generate new text character by character ' +
                   'this is a demonstration of machine learning in pascal programming language ' +
                   'neural networks are powerful tools for pattern recognition and generation ' +
                   'they can learn complex relationships between input and output data ' +
                   'backpropagation is used to update the weights during training ' +
                   'the goal is to minimize the difference between predicted and actual output';
  
  WriteLn('Training text:');
  WriteLn(training_text);
  WriteLn;
  
  // Train the network
  TrainNetwork(nn, training_text, EPOCHS);
  WriteLn;
  
  // Generate text
  WriteLn('=== Text Generation ===');
  
  seed_text := 'hello';
  WriteLn('Seed: "', seed_text, '"');
  generated_text := GenerateText(nn, seed_text, 50);
  WriteLn('Generated: "', generated_text, '"');
  WriteLn;
  
  seed_text := 'the';
  WriteLn('Seed: "', seed_text, '"');
  generated_text := GenerateText(nn, seed_text, 30);
  WriteLn('Generated: "', generated_text, '"');
  WriteLn;
  
  seed_text := 'pascal';
  WriteLn('Seed: "', seed_text, '"');
  generated_text := GenerateText(nn, seed_text, 30);
  WriteLn('Generated: "', generated_text, '"');
  WriteLn;
  
  seed_text := 'neural';
  WriteLn('Seed: "', seed_text, '"');
  generated_text := GenerateText(nn, seed_text, 30);
  WriteLn('Generated: "', generated_text, '"');
  WriteLn;
  
  WriteLn('=== Program Complete ===');
  WriteLn('This final version uses a simpler architecture for better learning.');
end.