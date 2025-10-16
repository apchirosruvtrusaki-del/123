program SimpleLLM;

{$mode objfpc}{$H+}

uses
  SysUtils, Math, Classes;

const
  MAX_VOCAB_SIZE = 1000;
  MAX_SEQ_LENGTH = 50;
  EMBEDDING_DIM = 64;
  HIDDEN_DIM = 128;
  LEARNING_RATE = 0.01;
  MAX_EPOCHS = 100;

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
  
  // Simple neural network layer
  TLinearLayer = record
    Weights: TMatrix;
    Bias: TVector;
    InputSize: Integer;
    OutputSize: Integer;
  end;
  
  // Simple LLM structure
  TSimpleLLM = record
    Vocabulary: TVocabulary;
    Embedding: TMatrix;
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
      Matrix[i][j] := (Random - 0.5) * 2 * Scale;
end;

procedure InitializeVector(var Vector: TVector; Size: Integer; Value: Real = 0.0);
var
  i: Integer;
begin
  for i := 0 to Size - 1 do
    Vector[i] := Value;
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

function ReLU(x: Real): Real;
begin
  if x > 0 then
    Result := x
  else
    Result := 0;
end;

function Sigmoid(x: Real): Real;
begin
  Result := 1.0 / (1.0 + Exp(-x));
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

// Simple tokenization (split by spaces)
function TokenizeText(const Text: string): TStringArray;
var
  Words: TStringList;
  i: Integer;
begin
  Words := TStringList.Create;
  try
    Words.Delimiter := ' ';
    Words.DelimitedText := Text;
    
    SetLength(Result, Words.Count);
    for i := 0 to Words.Count - 1 do
      Result[i] := Trim(Words[i]);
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
  
  InitializeMatrix(Layer.Weights, OutputSize, InputSize, 0.1);
  InitializeVector(Layer.Bias, OutputSize, 0.0);
end;

function ForwardLinearLayer(const Layer: TLinearLayer; const Input: TVector): TVector;
begin
  Result := MatrixVectorMultiply(Layer.Weights, Input);
  Result := VectorAdd(Result, Layer.Bias);
end;

// Model initialization
procedure InitializeModel(var Model: TSimpleLLM);
var
  i, j: Integer;
begin
  InitializeVocabulary(Model.Vocabulary);
  
  // Initialize embedding matrix
  Model.Embedding := CreateMatrix(MAX_VOCAB_SIZE, EMBEDDING_DIM);
  InitializeMatrix(Model.Embedding, MAX_VOCAB_SIZE, EMBEDDING_DIM, 0.1);
  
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
function ForwardPass(const Model: TSimpleLLM; WordIndex: Integer): TVector;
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

// Simple training function (very basic gradient descent)
procedure TrainModel(var Model: TSimpleLLM; const TrainingText: string);
var
  Tokens: TStringArray;
  i, j, CurrentIndex, NextIndex: Integer;
  Predictions: TVector;
  Error: Real;
begin
  WriteLn('Training model...');
  
  // Tokenize training text
  Tokens := TokenizeText(TrainingText);
  
  // Build vocabulary
  for i := 0 to Length(Tokens) - 1 do
    AddWordToVocabulary(Model.Vocabulary, Tokens[i]);
  
  WriteLn('Vocabulary size: ', Model.Vocabulary.Size);
  
  // Simple training loop
  for i := 1 to MAX_EPOCHS do
  begin
    Error := 0;
    
    // Train on each word pair
    for j := 0 to Length(Tokens) - 2 do
    begin
      CurrentIndex := GetWordIndex(Model.Vocabulary, Tokens[j]);
      NextIndex := GetWordIndex(Model.Vocabulary, Tokens[j + 1]);
      
      if (CurrentIndex >= 0) and (NextIndex >= 0) then
      begin
        Predictions := ForwardPass(Model, CurrentIndex);
        
        // Calculate simple error (cross-entropy approximation)
        if NextIndex < Length(Predictions) then
          Error := Error - Ln(Predictions[NextIndex] + 1e-8);
      end;
    end;
    
    if i mod 10 = 0 then
      WriteLn('Epoch ', i, ', Error: ', Error:0:4);
  end;
  
  WriteLn('Training completed!');
end;

// Text generation
function GenerateText(const Model: TSimpleLLM; const StartWord: string; MaxLength: Integer): string;
var
  CurrentWord: string;
  CurrentIndex: Integer;
  Predictions: TVector;
  NextIndex: Integer;
  i, j: Integer;
  MaxProb: Real;
begin
  Result := StartWord;
  CurrentWord := StartWord;
  
  for i := 1 to MaxLength do
  begin
    CurrentIndex := GetWordIndex(Model.Vocabulary, CurrentWord);
    if CurrentIndex < 0 then
      Break;
    
    Predictions := ForwardPass(Model, CurrentIndex);
    
    // Find word with highest probability
    MaxProb := Predictions[0];
    NextIndex := 0;
    for j := 1 to Length(Predictions) - 1 do
      if Predictions[j] > MaxProb then
      begin
        MaxProb := Predictions[j];
        NextIndex := j;
      end;
    
    if (NextIndex < Model.Vocabulary.Size) and (Model.Vocabulary.IndexToWord[NextIndex] <> '') then
    begin
      CurrentWord := Model.Vocabulary.IndexToWord[NextIndex];
      Result := Result + ' ' + CurrentWord;
    end
    else
      Break;
  end;
end;

// Main program
var
  i: Integer;
begin
  Randomize;
  
  WriteLn('Simple LLM in Pascal');
  WriteLn('===================');
  
  // Initialize model
  InitializeModel(Model);
  
  // Sample training text
  TrainModel(Model, 'the cat sat on the mat the dog ran in the park the bird flew over the tree');
  
  WriteLn;
  WriteLn('Generating text...');
  WriteLn('Starting with "the": ', GenerateText(Model, 'the', 10));
  WriteLn('Starting with "cat": ', GenerateText(Model, 'cat', 10));
  
  WriteLn;
  WriteLn('Vocabulary:');
  for i := 0 to Model.Vocabulary.Size - 1 do
    WriteLn(i, ': ', Model.Vocabulary.IndexToWord[i]);
  
  WriteLn;
  WriteLn('Press Enter to exit...');
  ReadLn;
end.