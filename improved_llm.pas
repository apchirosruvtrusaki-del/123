program ImprovedLLM;

{$mode objfpc}{$H+}

uses
  SysUtils, Math, Classes;

const
  MAX_VOCAB_SIZE = 1000;
  MAX_SEQ_LENGTH = 50;
  EMBEDDING_DIM = 32;
  HIDDEN_DIM = 64;
  LEARNING_RATE = 0.001;
  MAX_EPOCHS = 200;
  BATCH_SIZE = 4;

type
  // Basic matrix type for neural network operations
  TMatrix = array of array of Real;
  TVector = array of Real;
  TIntArray = array of Integer;
  
  // Vocabulary management
  TVocabulary = record
    WordToIndex: array[0..MAX_VOCAB_SIZE-1] of string;
    IndexToWord: array[0..MAX_VOCAB_SIZE-1] of string;
    Size: Integer;
  end;
  
  // Simple neural network layer with gradients
  TLinearLayer = record
    Weights: TMatrix;
    Bias: TVector;
    WeightGradients: TMatrix;
    BiasGradients: TVector;
    InputSize: Integer;
    OutputSize: Integer;
    LastInput: TVector;
    LastOutput: TVector;
  end;
  
  // Simple LLM structure with improved training
  TSimpleLLM = record
    Vocabulary: TVocabulary;
    Embedding: TMatrix;
    EmbeddingGradients: TMatrix;
    Layer1: TLinearLayer;
    Layer2: TLinearLayer;
    OutputLayer: TLinearLayer;
  end;

var
  Model: TSimpleLLM;

// Matrix and vector operations
function CreateMatrix(Rows, Cols: Integer): TMatrix;
var
  i: Integer;
begin
  SetLength(Result, Rows);
  for i := 0 to Rows - 1 do
    SetLength(Result[i], Cols);
end;

function CreateVector(Size: Integer): TVector;
begin
  SetLength(Result, Size);
end;

procedure InitializeMatrix(var Matrix: TMatrix; Rows, Cols: Integer; Scale: Real = 0.1);
var
  i, j: Integer;
begin
  for i := 0 to Rows - 1 do
    for j := 0 to Cols - 1 do
      Matrix[i][j] := (Random - 0.5) * 2 * Scale / Sqrt(Cols);
end;

procedure InitializeVector(var Vector: TVector; Size: Integer; Value: Real = 0.0);
var
  i: Integer;
begin
  for i := 0 to Size - 1 do
    Vector[i] := Value;
end;

procedure ZeroMatrix(var Matrix: TMatrix);
var
  i, j: Integer;
begin
  for i := 0 to Length(Matrix) - 1 do
    for j := 0 to Length(Matrix[0]) - 1 do
      Matrix[i][j] := 0.0;
end;

procedure ZeroVector(var Vector: TVector);
var
  i: Integer;
begin
  for i := 0 to Length(Vector) - 1 do
    Vector[i] := 0.0;
end;

function MatrixVectorMultiply(const Matrix: TMatrix; const Vector: TVector): TVector;
var
  i, j: Integer;
  Rows, Cols: Integer;
begin
  Rows := Length(Matrix);
  Cols := Length(Matrix[0]);
  SetLength(Result, Rows);
  
  for i := 0 to Rows - 1 do
  begin
    Result[i] := 0;
    for j := 0 to Cols - 1 do
      Result[i] := Result[i] + Matrix[i][j] * Vector[j];
  end;
end;

function VectorAdd(const A, B: TVector): TVector;
var
  i: Integer;
begin
  SetLength(Result, Length(A));
  for i := 0 to Length(A) - 1 do
    Result[i] := A[i] + B[i];
end;

function VectorScale(const V: TVector; Scale: Real): TVector;
var
  i: Integer;
begin
  SetLength(Result, Length(V));
  for i := 0 to Length(V) - 1 do
    Result[i] := V[i] * Scale;
end;

function ReLU(x: Real): Real;
begin
  if x > 0 then
    Result := x
  else
    Result := 0;
end;

function ReLUDerivative(x: Real): Real;
begin
  if x > 0 then
    Result := 1.0
  else
    Result := 0.0;
end;

procedure ApplyReLU(var Vector: TVector);
var
  i: Integer;
begin
  for i := 0 to Length(Vector) - 1 do
    Vector[i] := ReLU(Vector[i]);
end;

procedure ApplySoftmax(var Vector: TVector);
var
  i: Integer;
  MaxVal, Sum: Real;
begin
  // Find max for numerical stability
  MaxVal := Vector[0];
  for i := 1 to Length(Vector) - 1 do
    if Vector[i] > MaxVal then
      MaxVal := Vector[i];
  
  // Apply exp and calculate sum
  Sum := 0;
  for i := 0 to Length(Vector) - 1 do
  begin
    Vector[i] := Exp(Vector[i] - MaxVal);
    Sum := Sum + Vector[i];
  end;
  
  // Normalize
  for i := 0 to Length(Vector) - 1 do
    Vector[i] := Vector[i] / Sum;
end;

// Vocabulary management
procedure InitializeVocabulary(var Vocab: TVocabulary);
begin
  Vocab.Size := 0;
  FillChar(Vocab.WordToIndex, SizeOf(Vocab.WordToIndex), 0);
  FillChar(Vocab.IndexToWord, SizeOf(Vocab.IndexToWord), 0);
end;

function AddWordToVocabulary(var Vocab: TVocabulary; const Word: string): Integer;
var
  i: Integer;
begin
  // Check if word already exists
  for i := 0 to Vocab.Size - 1 do
    if Vocab.IndexToWord[i] = Word then
    begin
      Result := i;
      Exit;
    end;
  
  // Add new word
  if Vocab.Size < MAX_VOCAB_SIZE then
  begin
    Vocab.IndexToWord[Vocab.Size] := Word;
    Vocab.WordToIndex[Vocab.Size] := Word;
    Result := Vocab.Size;
    Inc(Vocab.Size);
  end
  else
    Result := -1; // Vocabulary full
end;

function GetWordIndex(const Vocab: TVocabulary; const Word: string): Integer;
var
  i: Integer;
begin
  for i := 0 to Vocab.Size - 1 do
    if Vocab.IndexToWord[i] = Word then
    begin
      Result := i;
      Exit;
    end;
  Result := -1; // Word not found
end;

// Simple tokenization (split by spaces and punctuation)
function TokenizeText(const Text: string): TStringArray;
var
  Words: TStringList;
  i: Integer;
  CleanText: string;
begin
  Words := TStringList.Create;
  try
    // Simple cleanup - convert to lowercase and replace punctuation with spaces
    CleanText := LowerCase(Text);
    for i := 1 to Length(CleanText) do
      if CleanText[i] in ['.', ',', '!', '?', ';', ':'] then
        CleanText[i] := ' ';
    
    Words.Delimiter := ' ';
    Words.DelimitedText := CleanText;
    
    SetLength(Result, 0);
    for i := 0 to Words.Count - 1 do
      if Trim(Words[i]) <> '' then
      begin
        SetLength(Result, Length(Result) + 1);
        Result[Length(Result) - 1] := Trim(Words[i]);
      end;
  finally
    Words.Free;
  end;
end;

// Neural network layer operations
procedure InitializeLinearLayer(var Layer: TLinearLayer; InputSize, OutputSize: Integer);
begin
  Layer.InputSize := InputSize;
  Layer.OutputSize := OutputSize;
  Layer.Weights := CreateMatrix(OutputSize, InputSize);
  Layer.Bias := CreateVector(OutputSize);
  Layer.WeightGradients := CreateMatrix(OutputSize, InputSize);
  Layer.BiasGradients := CreateVector(OutputSize);
  Layer.LastInput := CreateVector(InputSize);
  Layer.LastOutput := CreateVector(OutputSize);
  
  InitializeMatrix(Layer.Weights, OutputSize, InputSize, 0.5);
  InitializeVector(Layer.Bias, OutputSize, 0.0);
  ZeroMatrix(Layer.WeightGradients);
  ZeroVector(Layer.BiasGradients);
end;

function ForwardLinearLayer(var Layer: TLinearLayer; const Input: TVector): TVector;
var
  i: Integer;
begin
  // Store input for backpropagation
  for i := 0 to Length(Input) - 1 do
    Layer.LastInput[i] := Input[i];
  
  Result := MatrixVectorMultiply(Layer.Weights, Input);
  Result := VectorAdd(Result, Layer.Bias);
  
  // Store output for backpropagation
  for i := 0 to Length(Result) - 1 do
    Layer.LastOutput[i] := Result[i];
end;

// Model initialization
procedure InitializeModel(var Model: TSimpleLLM);
begin
  InitializeVocabulary(Model.Vocabulary);
  
  // Initialize embedding matrix
  Model.Embedding := CreateMatrix(MAX_VOCAB_SIZE, EMBEDDING_DIM);
  Model.EmbeddingGradients := CreateMatrix(MAX_VOCAB_SIZE, EMBEDDING_DIM);
  InitializeMatrix(Model.Embedding, MAX_VOCAB_SIZE, EMBEDDING_DIM, 0.5);
  ZeroMatrix(Model.EmbeddingGradients);
  
  // Initialize layers
  InitializeLinearLayer(Model.Layer1, EMBEDDING_DIM, HIDDEN_DIM);
  InitializeLinearLayer(Model.Layer2, HIDDEN_DIM, HIDDEN_DIM);
  InitializeLinearLayer(Model.OutputLayer, HIDDEN_DIM, MAX_VOCAB_SIZE);
end;

// Get embedding for a word index
function GetEmbedding(const Model: TSimpleLLM; WordIndex: Integer): TVector;
var
  i: Integer;
begin
  SetLength(Result, EMBEDDING_DIM);
  if (WordIndex >= 0) and (WordIndex < MAX_VOCAB_SIZE) then
    for i := 0 to EMBEDDING_DIM - 1 do
      Result[i] := Model.Embedding[WordIndex][i]
  else
    InitializeVector(Result, EMBEDDING_DIM, 0.0);
end;

// Forward pass through the model
function ForwardPass(var Model: TSimpleLLM; WordIndex: Integer): TVector;
var
  Embedding: TVector;
  Hidden1, Hidden2: TVector;
begin
  // Get word embedding
  Embedding := GetEmbedding(Model, WordIndex);
  
  // Forward through layers
  Hidden1 := ForwardLinearLayer(Model.Layer1, Embedding);
  ApplyReLU(Hidden1);
  
  Hidden2 := ForwardLinearLayer(Model.Layer2, Hidden1);
  ApplyReLU(Hidden2);
  
  Result := ForwardLinearLayer(Model.OutputLayer, Hidden2);
  ApplySoftmax(Result);
end;

// Calculate cross-entropy loss
function CalculateLoss(const Predictions: TVector; TargetIndex: Integer): Real;
begin
  if (TargetIndex >= 0) and (TargetIndex < Length(Predictions)) then
    Result := -Ln(Predictions[TargetIndex] + 1e-8)
  else
    Result := 10.0; // Large penalty for invalid targets
end;

// Simple gradient update (very basic backpropagation)
procedure UpdateWeights(var Model: TSimpleLLM; const Predictions: TVector; 
                       TargetIndex: Integer; WordIndex: Integer);
var
  i, j: Integer;
  OutputError: TVector;
  LearningRateAdapted: Real;
begin
  LearningRateAdapted := LEARNING_RATE;
  
  // Calculate output layer error (simplified)
  SetLength(OutputError, Length(Predictions));
  for i := 0 to Length(Predictions) - 1 do
  begin
    if i = TargetIndex then
      OutputError[i] := Predictions[i] - 1.0
    else
      OutputError[i] := Predictions[i];
  end;
  
  // Update output layer weights (simplified gradient descent)
  for i := 0 to Model.OutputLayer.OutputSize - 1 do
  begin
    for j := 0 to Model.OutputLayer.InputSize - 1 do
      Model.OutputLayer.Weights[i][j] := Model.OutputLayer.Weights[i][j] - 
        LearningRateAdapted * OutputError[i] * Model.OutputLayer.LastInput[j];
    
    Model.OutputLayer.Bias[i] := Model.OutputLayer.Bias[i] - 
      LearningRateAdapted * OutputError[i];
  end;
  
  // Update embedding (simplified)
  if (WordIndex >= 0) and (WordIndex < MAX_VOCAB_SIZE) then
  begin
    for i := 0 to EMBEDDING_DIM - 1 do
      Model.Embedding[WordIndex][i] := Model.Embedding[WordIndex][i] - 
        LearningRateAdapted * OutputError[0] * 0.01; // Very simplified gradient
  end;
end;

// Improved training function with better gradient descent
procedure TrainModel(var Model: TSimpleLLM; const TrainingTexts: array of string);
var
  AllTokens: TStringArray;
  i, j, k, CurrentIndex, NextIndex: Integer;
  Predictions: TVector;
  TotalLoss, EpochLoss: Real;
  TextTokens: TStringArray;
  TokenCount: Integer;
begin
  WriteLn('Training improved model...');
  
  // Tokenize all training texts and build vocabulary
  SetLength(AllTokens, 0);
  for i := 0 to Length(TrainingTexts) - 1 do
  begin
    TextTokens := TokenizeText(TrainingTexts[i]);
    for j := 0 to Length(TextTokens) - 1 do
    begin
      SetLength(AllTokens, Length(AllTokens) + 1);
      AllTokens[Length(AllTokens) - 1] := TextTokens[j];
      AddWordToVocabulary(Model.Vocabulary, TextTokens[j]);
    end;
  end;
  
  WriteLn('Vocabulary size: ', Model.Vocabulary.Size);
  WriteLn('Total tokens: ', Length(AllTokens));
  
  // Training loop with improved algorithm
  for i := 1 to MAX_EPOCHS do
  begin
    EpochLoss := 0;
    TokenCount := 0;
    
    // Train on each word pair
    for j := 0 to Length(AllTokens) - 2 do
    begin
      CurrentIndex := GetWordIndex(Model.Vocabulary, AllTokens[j]);
      NextIndex := GetWordIndex(Model.Vocabulary, AllTokens[j + 1]);
      
      if (CurrentIndex >= 0) and (NextIndex >= 0) and 
         (CurrentIndex < Model.Vocabulary.Size) and 
         (NextIndex < Model.Vocabulary.Size) then
      begin
        Predictions := ForwardPass(Model, CurrentIndex);
        TotalLoss := CalculateLoss(Predictions, NextIndex);
        EpochLoss := EpochLoss + TotalLoss;
        Inc(TokenCount);
        
        // Update weights
        UpdateWeights(Model, Predictions, NextIndex, CurrentIndex);
      end;
    end;
    
    if TokenCount > 0 then
      EpochLoss := EpochLoss / TokenCount;
    
    if i mod 20 = 0 then
      WriteLn('Epoch ', i, ', Average Loss: ', EpochLoss:0:4);
  end;
  
  WriteLn('Training completed!');
end;

// Improved text generation with temperature
function GenerateText(var Model: TSimpleLLM; const StartWord: string; 
                     MaxLength: Integer; Temperature: Real = 1.0): string;
var
  CurrentWord: string;
  CurrentIndex: Integer;
  Predictions: TVector;
  NextIndex: Integer;
  i, j: Integer;
  MaxProb, Sum, RandomValue: Real;
begin
  Result := StartWord;
  CurrentWord := StartWord;
  
  for i := 1 to MaxLength do
  begin
    CurrentIndex := GetWordIndex(Model.Vocabulary, CurrentWord);
    if CurrentIndex < 0 then
      Break;
    
    Predictions := ForwardPass(Model, CurrentIndex);
    
    // Apply temperature for more diverse generation
    if Temperature <> 1.0 then
    begin
      for j := 0 to Length(Predictions) - 1 do
        Predictions[j] := Predictions[j] / Temperature;
      ApplySoftmax(Predictions);
    end;
    
    // Simple sampling - find word with highest probability
    MaxProb := Predictions[0];
    NextIndex := 0;
    for j := 1 to Length(Predictions) - 1 do
      if (j < Model.Vocabulary.Size) and (Predictions[j] > MaxProb) then
      begin
        MaxProb := Predictions[j];
        NextIndex := j;
      end;
    
    if (NextIndex < Model.Vocabulary.Size) and 
       (Model.Vocabulary.IndexToWord[NextIndex] <> '') then
    begin
      CurrentWord := Model.Vocabulary.IndexToWord[NextIndex];
      Result := Result + ' ' + CurrentWord;
    end
    else
      Break;
  end;
end;

// Test the model with different inputs
procedure TestModel(var Model: TSimpleLLM);
var
  TestWords: array[0..4] of string;
  i: Integer;
begin
  TestWords[0] := 'the';
  TestWords[1] := 'cat';
  TestWords[2] := 'dog';
  TestWords[3] := 'bird';
  TestWords[4] := 'tree';
  WriteLn;
  WriteLn('Testing text generation:');
  WriteLn('========================');
  
  for i := 0 to Length(TestWords) - 1 do
  begin
    if GetWordIndex(Model.Vocabulary, TestWords[i]) >= 0 then
      WriteLn('Starting with "', TestWords[i], '": ', 
              GenerateText(Model, TestWords[i], 8, 0.8));
  end;
end;

// Main program
var
  i: Integer;
  TrainingTexts: array[0..4] of string;
begin
  Randomize;
  
  WriteLn('Improved Simple LLM in Pascal');
  WriteLn('=============================');
  
  // Initialize model
  InitializeModel(Model);
  
  // More comprehensive training data
  TrainingTexts[0] := 'The cat sat on the mat and looked around the room.';
  TrainingTexts[1] := 'A dog ran quickly through the park chasing a ball.';
  TrainingTexts[2] := 'The bird flew over the tall green tree in the garden.';
  TrainingTexts[3] := 'Children played happily in the sunny park near the lake.';
  TrainingTexts[4] := 'The old cat slept peacefully on the warm mat by the window.';
  
  // Train the model
  TrainModel(Model, TrainingTexts);
  
  // Test the model
  TestModel(Model);
  
  WriteLn;
  WriteLn('Vocabulary (first 20 words):');
  for i := 0 to Min(19, Model.Vocabulary.Size - 1) do
    WriteLn(i, ': ', Model.Vocabulary.IndexToWord[i]);
  
  WriteLn;
  WriteLn('Model Statistics:');
  WriteLn('- Vocabulary Size: ', Model.Vocabulary.Size);
  WriteLn('- Embedding Dimension: ', EMBEDDING_DIM);
  WriteLn('- Hidden Dimension: ', HIDDEN_DIM);
  WriteLn('- Learning Rate: ', LEARNING_RATE:0:4);
  WriteLn('- Training Epochs: ', MAX_EPOCHS);
  
  WriteLn;
  WriteLn('Press Enter to exit...');
  ReadLn;
end.