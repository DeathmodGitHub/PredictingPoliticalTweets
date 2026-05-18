!pip install evaluate
!pip install huggingface_hub
!pip install kaggle
from datasets import load_dataset, Dataset, concatenate_datasets, Value
from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer
from transformers import get_scheduler
from transformers import pipeline
from transformers import Trainer, TrainingArguments
from transformers import RobertaTokenizer, RobertaModel
import pandas as pd
from google.colab import drive
import kagglehub
import evaluate
import numpy as np
import torch
import matplotlib.pyplot as plt
drive.mount('/content/drive', force_remount=True)

!kaggle datasets download -d kapastor/democratvsrepublicantweets
!kaggle datasets download -d leobouts/2024-tweets-from-members-of-the-us-congress
!unzip democratvsrepublicantweets.zip
!unzip 2024-tweets-from-members-of-the-us-congress.zip

labelled_dataset = load_dataset("csv", data_files="ExtractedTweets.csv")
labelled_dataset = labelled_dataset.class_encode_column("Party")
labelled_dataset = labelled_dataset.rename_column("Party", "label")
labelled_dataset = labelled_dataset["train"].train_test_split(test_size=0.2, seed=67)

demfiles = load_dataset("csv", data_files="Democrats_both_chambers.csv" , split="train")
demlab = ["Democrat"] * len(demfiles)
labelled_datasetDem = demfiles.add_column("label", demlab)
repfiles = load_dataset("csv", data_files="Republicans_both_chambers.csv", split="train")
replab = ["Republican"] * len(repfiles)
labelled_datasetRep = repfiles.add_column("label", replab)
labelled_dataset2 = concatenate_datasets([labelled_datasetDem, labelled_datasetRep])
labelled_dataset2 = labelled_dataset2.class_encode_column("label")
labelled_dataset2 = labelled_dataset2.rename_column("tweet_content", "Tweet")
labelled_dataset2 = labelled_dataset2.train_test_split(test_size=0.2, seed=67)

btokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
def tokenize_functionb(examples):
    return btokenizer(examples["Tweet"], padding="max_length", truncation=True)

rtokenizer = AutoTokenizer.from_pretrained("roberta-base")
def tokenize_functionr(examples):
    return rtokenizer(examples["Tweet"], padding="max_length", truncation=True)

tokenized_datasetsa = labelled_dataset.map(tokenize_functionb, batched=True)
small_train_dataseta = tokenized_datasetsa["train"].shuffle(seed=67).select(range(32000))
small_eval_dataseta = tokenized_datasetsa["test"].shuffle(seed=67).select(range(8000))
tokenized_datasetsb = labelled_dataset.map(tokenize_functionr, batched=True)
small_train_datasetb = tokenized_datasetsb["train"].shuffle(seed=67).select(range(32000))
small_eval_datasetb = tokenized_datasetsb["test"].shuffle(seed=67).select(range(8000))

tokenized_datasets2a = labelled_dataset2.map(tokenize_functionb, batched=True)
small_train_dataset2a = tokenized_datasets2a["train"].shuffle(seed=67).select(range(32000))
small_eval_dataset2a = tokenized_datasets2a["test"].shuffle(seed=67).select(range(8000))
tokenized_datasets2b = labelled_dataset2.map(tokenize_functionr, batched=True)
small_train_dataset2b = tokenized_datasets2b["train"].shuffle(seed=67).select(range(32000))
small_eval_dataset2b = tokenized_datasets2b["test"].shuffle(seed=67).select(range(8000))

model = AutoModelForSequenceClassification.from_pretrained("bert-base-cased", num_labels=2)
model3 = AutoModelForSequenceClassification.from_pretrained("bert-base-cased", num_labels=2)
model5 = AutoModelForSequenceClassification.from_pretrained("bert-base-cased", num_labels=2)
model7 = AutoModelForSequenceClassification.from_pretrained("bert-base-cased", num_labels=2)
model9 = AutoModelForSequenceClassification.from_pretrained("bert-base-cased", num_labels=2)

model2 = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=2)
model4 = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=2)
model6 = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=2)
model8 = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=2)
model10 = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=2)

accmetric = evaluate.load("accuracy")
precmetric = evaluate.load("precision")
recmetric = evaluate.load("recall")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracystat = accmetric.compute(predictions=predictions, references=labels)
    precisionstat = precmetric.compute(predictions=predictions, references=labels)
    recallstat = recmetric.compute(predictions=predictions, references=labels)
    return {"Prediction Accuracy": accuracystat["accuracy"], "Prediction Precision": precisionstat["precision"], "Prediction Recall": recallstat["recall"]}

training_args = TrainingArguments(output_dir='/content/drive/MyDrive/checkpoints', eval_strategy="epoch", save_strategy="epoch", weight_decay = 0.01, save_total_limit= 10, num_train_epochs = 2, learning_rate = 2e-5)
training_args2 = TrainingArguments(output_dir='/content/drive/MyDrive/checkpoints2', eval_strategy="epoch", save_strategy="epoch", weight_decay = 0.01, save_total_limit= 10, num_train_epochs = 2, learning_rate = 2e-5)
training_args3 = TrainingArguments(output_dir='/content/drive/MyDrive/checkpoints3', eval_strategy="epoch", save_strategy="epoch", weight_decay = 0.01, save_total_limit= 10, num_train_epochs = 2, learning_rate = 2e-5)
training_args4 = TrainingArguments(output_dir='/content/drive/MyDrive/checkpoints4', eval_strategy="epoch", save_strategy="epoch", weight_decay = 0.01, save_total_limit= 10, num_train_epochs = 3, learning_rate = 2e-5)

trainer = Trainer(
    model=model,
    args=training_args2,
    train_dataset=small_train_dataseta,
    eval_dataset=small_eval_dataseta,
    compute_metrics=compute_metrics,
)
trainer.train(resume_from_checkpoint=True)
bert1 = trainer.evaluate()
prep = trainer.predict(small_eval_dataseta)
predicts = np.argmax(prep.predictions, axis=-1)
answerkey = prep.label_ids
failedtweet = small_eval_dataseta["Tweet"]
TP = 0
FN = 0
TN = 0
FP = 0
for i in range(len(small_eval_dataseta)):
  if predicts[i] == 1:
    if predicts[i] != answerkey[i]:
      FP += 1
    if predicts[i] == answerkey[i]:
      TP += 1
  if predicts[i] == 0:
    if predicts[i] == answerkey[i]:
      TN += 1
    if predicts[i] != answerkey[i]:
      FN += 1;
for i in range(1000):
  if predicts[i] != answerkey[i]:
    print("Prediction: ", predicts[i],", Actual Party: ", answerkey[i],", \nModel failed on this tweet: ", failedtweet[i], "...")
print("True Positives: ", TP, " False Negatives: ", FN, "\nFalse Positives: ", FP, " True Negatives: ", TN)
print(bert1)

trainer2 = Trainer(
    model=model2,
    args=training_args,
    train_dataset=small_train_datasetb,
    eval_dataset=small_eval_datasetb,
    compute_metrics=compute_metrics,
)
trainer2.train(resume_from_checkpoint=True)
roberta1 = trainer2.evaluate()
prep2 = trainer2.predict(small_eval_datasetb)
predicts2 = np.argmax(prep2.predictions, axis=-1)
answerkey2 = prep2.label_ids
failedtweet2 = small_eval_datasetb["Tweet"]
TP2 = 0
FN2 = 0
TN2 = 0
FP2 = 0
for i in range(len(small_eval_datasetb)):
  if predicts2[i] == 1:
    if predicts2[i] != answerkey2[i]:
      FP2 += 1
    if predicts2[i] == answerkey2[i]:
      TP2 += 1
  if predicts2[i] == 0:
    if predicts2[i] == answerkey2[i]:
      TN2 += 1
    if predicts2[i] != answerkey2[i]:
      FN2 += 1;
for i in range(1000):
  if predicts2[i] != answerkey2[i]:
    print("Prediction: ", predicts2[i],", Actual Party: ", answerkey2[i],", \nModel failed on this tweet: ", failedtweet2[i], "...")
print("True Positives: ", TP2, " False Negatives: ", FN2, "\nFalse Positives: ", FP2, " True Negatives: ", TN2)
print(roberta1)

trainer3 = Trainer(
    model=model3,
    args=training_args3,
    train_dataset=small_train_dataset2a,
    eval_dataset=small_eval_dataset2a,
    compute_metrics=compute_metrics,
)
trainer3.train(resume_from_checkpoint=True)
bert2 = trainer3.evaluate()
prep3 = trainer3.predict(small_eval_dataset2a)
predicts3 = np.argmax(prep3.predictions, axis=-1)
answerkey3 = prep3.label_ids
failedtweet3 = small_eval_dataset2a["Tweet"]
TP3 = 0
FN3 = 0
TN3 = 0
FP3 = 0
for i in range(len(small_eval_dataset2a)):
  if predicts3[i] == 1:
    if predicts3[i] != answerkey3[i]:
      FP3 += 1
    if predicts3[i] == answerkey3[i]:
      TP3 += 1
  if predicts3[i] == 0:
    if predicts3[i] == answerkey3[i]:
      TN3 += 1
    if predicts3[i] != answerkey3[i]:
      FN3 += 1;
for i in range(1000):
  if predicts3[i] != answerkey3[i]:
    print("Prediction: ", predicts3[i],", Actual Party: ", answerkey3[i],", \nModel failed on this tweet: ", failedtweet3[i], "...")
print("True Positives: ", TP3, " False Negatives: ", FN3, "\nFalse Positives: ", FP3, " True Negatives: ", TN3)
print(bert2)

trainer4 = Trainer(
    model=model4,
    args=training_args4,
    train_dataset=small_train_dataset2b,
    eval_dataset=small_eval_dataset2b,
    compute_metrics=compute_metrics,
)
trainer4.train(resume_from_checkpoint=True)
roberta2 = trainer4.evaluate()
prep4 = trainer4.predict(small_eval_dataset2b)
predicts4 = np.argmax(prep4.predictions, axis=-1)
answerkey4 = prep4.label_ids
failedtweet4 = small_eval_dataset2b["Tweet"]
TP4 = 0
FN4 = 0
TN4 = 0
FP4 = 0
for i in range(len(small_eval_dataset2b)):
  if predicts4[i] == 1:
    if predicts4[i] != answerkey4[i]:
      FP4 += 1
    if predicts4[i] == answerkey4[i]:
      TP4 += 1
  if predicts4[i] == 0:
    if predicts4[i] == answerkey4[i]:
      TN4 += 1
    if predicts4[i] != answerkey4[i]:
      FN4 += 1;
for i in range(1000):
  if predicts4[i] != answerkey4[i]:
    print("Prediction: ", predicts4[i],", Actual Party: ", answerkey4[i],", \nModel failed on this tweet: ", failedtweet4[i], "...")
print("True Positives: ", TP4, " False Negatives: ", FN4, "\nFalse Positives: ", FP4, " True Negatives: ", TN4)
print(roberta2)

training_args7 = TrainingArguments(output_dir='/content/drive/MyDrive/checkpoints7', eval_strategy="epoch", save_strategy="epoch", weight_decay= 0.01, save_total_limit= 10, num_train_epochs = 1, learning_rate = 2e-5)
training_args8 = TrainingArguments(output_dir='/content/drive/MyDrive/checkpoints8', eval_strategy="epoch", save_strategy="epoch", weight_decay = 0.01, save_total_limit= 10, num_train_epochs = 1, learning_rate = 2e-5)
training_args9 = TrainingArguments(output_dir='/content/drive/MyDrive/checkpoints9', eval_strategy="epoch", save_strategy="epoch", weight_decay = 0.01, save_total_limit= 10, num_train_epochs = 2, learning_rate = 2e-5)
training_args10 = TrainingArguments(output_dir='/content/drive/MyDrive/checkpoints10', eval_strategy="epoch", save_strategy="epoch", weight_decay = 0.01, save_total_limit= 10, num_train_epochs = 2, learning_rate = 2e-5)

trainer7 = Trainer(
    model=model7,
    args=training_args7,
    train_dataset=small_train_dataseta,
    eval_dataset=small_eval_dataset2a,
    compute_metrics=compute_metrics,
)
trainer7.train(resume_from_checkpoint=True)
bert4 = trainer7.evaluate()
prep7 = trainer7.predict(small_eval_dataset2a)
predicts7 = np.argmax(prep7.predictions, axis=-1)
answerkey7 = prep7.label_ids
failedtweet7 = small_eval_dataset2a["Tweet"]
TP7 = 0
FN7 = 0
TN7 = 0
FP7 = 0
for i in range(len(small_eval_dataset2a)):
  if predicts7[i] == 1:
    if predicts7[i] != answerkey7[i]:
      FP7 += 1
    if predicts7[i] == answerkey7[i]:
      TP7 += 1
  if predicts7[i] == 0:
    if predicts7[i] == answerkey7[i]:
      TN7 += 1
    if predicts7[i] != answerkey7[i]:
      FN7 += 1;
for i in range(1000):
  if predicts7[i] != answerkey7[i]:
    print("Prediction: ", predicts7[i],", Actual Party: ", answerkey7[i],", \nModel failed on this tweet: ", failedtweet7[i], "...")
print("True Positives: ", TP7, " False Negatives: ", FN7, "\nFalse Positives: ", FP7, " True Negatives: ", TN7)
print(bert4)

trainer8 = Trainer(
    model=model8,
    args=training_args8,
    train_dataset=small_train_datasetb,
    eval_dataset=small_eval_dataset2b,
    compute_metrics=compute_metrics,
)
trainer8.train(resume_from_checkpoint=True)
roberta4 = trainer8.evaluate()
prep8 = trainer8.predict(small_eval_dataset2b)
predicts8 = np.argmax(prep8.predictions, axis=-1)
answerkey8 = prep8.label_ids
failedtweet8 = small_eval_dataset2b["Tweet"]
TP8 = 0
FN8 = 0
TN8 = 0
FP8 = 0
for i in range(len(small_eval_dataset2b)):
  if predicts8[i] == 1:
    if predicts8[i] != answerkey8[i]:
      FP8 += 1
    if predicts8[i] == answerkey8[i]:
      TP8 += 1
  if predicts8[i] == 0:
    if predicts8[i] == answerkey8[i]:
      TN8 += 1
    if predicts8[i] != answerkey8[i]:
      FN8 += 1;
for i in range(1000):
  if predicts8[i] != answerkey8[i]:
    print("Prediction: ", predicts8[i],", Actual Party: ", answerkey8[i],", \nModel failed on this tweet: ", failedtweet8[i], "...")
print("True Positives: ", TP8, " False Negatives: ", FN8, "\nFalse Positives: ", FP8, " True Negatives: ", TN8)
print(roberta4)

trainer9 = Trainer(
    model=model9,
    args=training_args9,
    train_dataset=small_train_dataset2a,
    eval_dataset=small_eval_dataseta,
    compute_metrics=compute_metrics,
)
trainer9.train(resume_from_checkpoint=True)
bert5 = trainer9.evaluate()
prep9 = trainer9.predict(small_eval_dataseta)
predicts9 = np.argmax(prep9.predictions, axis=-1)
answerkey9 = prep9.label_ids
failedtweet9 = small_eval_dataseta["Tweet"]
TP9 = 0
FN9 = 0
TN9 = 0
FP9 = 0
for i in range(len(small_eval_dataseta)):
  if predicts9[i] == 1:
    if predicts9[i] != answerkey9[i]:
      FP9 += 1
    if predicts9[i] == answerkey9[i]:
      TP9 += 1
  if predicts9[i] == 0:
    if predicts9[i] == answerkey9[i]:
      TN9 += 1
    if predicts9[i] != answerkey9[i]:
      FN9 += 1;
for i in range(1000):
  if predicts9[i] != answerkey9[i]:
    print("Prediction: ", predicts9[i],", Actual Party: ", answerkey9[i],", \nModel failed on this tweet: ", failedtweet9[i], "...")
print("True Positives: ", TP9, " False Negatives: ", FN9, "\nFalse Positives: ", FP9, " True Negatives: ", TN9)
print(bert5)

trainer10 = Trainer(
    model=model10,
    args=training_args10,
    train_dataset=small_train_dataset2b,
    eval_dataset=small_eval_datasetb,
    compute_metrics=compute_metrics,
)
trainer10.train(resume_from_checkpoint=True)
roberta5 = trainer10.evaluate()
prep10 = trainer10.predict(small_eval_datasetb)
predicts10 = np.argmax(prep10.predictions, axis=-1)
answerkey10 = prep10.label_ids
failedtweet10 = small_eval_datasetb["Tweet"]
TP10 = 0
FN10 = 0
TN10 = 0
FP10 = 0
for i in range(len(small_eval_datasetb)):
  if predicts10[i] == 1:
    if predicts10[i] != answerkey10[i]:
      FP10 += 1
    if predicts10[i] == answerkey10[i]:
      TP10 += 1
  if predicts10[i] == 0:
    if predicts10[i] == answerkey10[i]:
      TN10 += 1
    if predicts10[i] != answerkey10[i]:
      FN10 += 1;
for i in range(1000):
  if predicts10[i] != answerkey10[i]:
    print("Prediction: ", predicts10[i],", Actual Party: ", answerkey10[i],", \nModel failed on this tweet: ", failedtweet10[i], "...")
print("True Positives: ", TP10, " False Negatives: ", FN10, "\nFalse Positives: ", FP10, " True Negatives: ", TN10)
print(roberta5)

training_args5 = TrainingArguments(output_dir='/content/drive//MyDrive/checkpoints5', eval_strategy="epoch", save_strategy="epoch", weight_decay=0.01, save_total_limit= 10, num_train_epochs = 2, learning_rate = 2e-5,)
training_args6 = TrainingArguments(output_dir='/content/drive//MyDrive/checkpoints6', eval_strategy="epoch", save_strategy="epoch", weight_decay=0.01, save_total_limit= 10, num_train_epochs = 2, learning_rate = 2e-5)
truelargedataset = concatenate_datasets([labelled_dataset['train'], labelled_dataset['test'], labelled_dataset2['train'], labelled_dataset2['test']])
truelargedataset = truelargedataset.train_test_split(test_size=0.2, seed=67)

largetokenized_datasetsa = truelargedataset.map(tokenize_functionb, batched=True)
small_train_largedataseta = largetokenized_datasetsa["train"].shuffle(seed=67).select(range(40000))
small_eval_largedataseta = largetokenized_datasetsa["test"].shuffle(seed=67).select(range(10000))
largetokenized_datasetsb = truelargedataset.map(tokenize_functionr, batched=True)
small_train_largedatasetb = largetokenized_datasetsb["train"].shuffle(seed=67).select(range(40000))
small_eval_largedatasetb = largetokenized_datasetsb["test"].shuffle(seed=67).select(range(10000))

trainer5 = Trainer(
    model=model5,
    args=training_args5,
    train_dataset=small_train_largedataseta,
    eval_dataset=small_eval_largedataseta,
    compute_metrics=compute_metrics,
)
trainer5.train(resume_from_checkpoint=True)
bert3 = trainer5.evaluate()
prep5 = trainer5.predict(small_eval_largedataseta)
predicts5 = np.argmax(prep5.predictions, axis=-1)
answerkey5 = prep5.label_ids
failedtweet5 = small_eval_largedataseta["Tweet"]
TP5 = 0
FN5 = 0
TN5 = 0
FP5 = 0
for i in range(len(small_eval_largedataseta)):
  if predicts5[i] == 1:
    if predicts5[i] != answerkey5[i]:
      FP5 += 1
    if predicts5[i] == answerkey5[i]:
      TP5 += 1
  if predicts5[i] == 0:
    if predicts5[i] == answerkey5[i]:
      TN5 += 1
    if predicts5[i] != answerkey5[i]:
      FN5 += 1;
for i in range(1000):
  if predicts5[i] != answerkey5[i]:
    print("Prediction: ", predicts5[i],", Actual Party: ", answerkey5[i],", \nModel failed on this tweet: ", failedtweet5[i], "...")
print("True Positives: ", TP5, " False Negatives: ", FN5, "\nFalse Positives: ", FP5, " True Negatives: ", TN5)
print(bert3)

trainer6 = Trainer(
    model=model6,
    args=training_args6,
    train_dataset=small_train_largedatasetb,
    eval_dataset=small_eval_largedatasetb,
    compute_metrics=compute_metrics,
)
trainer6.train(resume_from_checkpoint=True)
roberta3 = trainer6.evaluate()
prep6 = trainer6.predict(small_eval_largedatasetb)
predicts6 = np.argmax(prep6.predictions, axis=-1)
answerkey6 = prep6.label_ids
failedtweet6 = small_eval_largedatasetb["Tweet"]
TP6 = 0
FN6 = 0
TN6 = 0
FP6 = 0
for i in range(len(small_eval_largedatasetb)):
  if predicts6[i] == 1:
    if predicts6[i] != answerkey6[i]:
      FP6 += 1
    if predicts6[i] == answerkey6[i]:
      TP6 += 1
  if predicts6[i] == 0:
    if predicts6[i] == answerkey6[i]:
      TN6 += 1
    if predicts6[i] != answerkey6[i]:
      FN6 += 1;
for i in range(1000):
  if predicts6[i] != answerkey6[i]:
    print("Prediction: ", predicts6[i],", Actual Party: ", answerkey6[i],", \nModel failed on this tweet: ", failedtweet6[i], "...")
print("True Positives: ", TP6, " False Negatives: ", FN6, "\nFalse Positives: ", FP6, " True Negatives: ", TN6)
print(roberta3)