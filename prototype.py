import pandas as pd

#for managin local/remote datasets
#but only local datasets in our scenario
import datasets

#importing the RoBERTa model from hugging face
from transformers import RobertaTokenizerFast, RobertaForSequenceClassification,Trainer, TrainingArguments

#for fine tuning our model we have to use the submodule
#torch.nn provided in pytorch (nn means neural networks)
import torch.nn as nn
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import tqdm
import wandb

import os
import csv

if (os.name == "nt"):
    og_path = ".\\Test_Train\\og_data.csv"
    model_path = ".\\model\\r1"
    tokenizer_path = ".\\model\\r1tokenizer"
    model2_path = ".\\model\\r2"
    tokenizer2_path = ".\\model\\r2tokenizer"
elif (os.name == "posix"):
    og_path = "./Test_Train/og_data.csv"
    model_path = "./model/r1"
    tokenizer_path = "./model/r1tokenizer"
    model2_path = "./model/r2"
    tokenizer2_path = "./model/r2tokenizer"

og_data = datasets.load_dataset("csv", data_files=og_path)["train"]
og_data = og_data.train_test_split(test_size = 0.9999, shuffle = True, seed = 40)
og_data = og_data.rename_column("toxic","labels")
test_set = og_data["test"]
train_set = og_data["train"]

print(train_set, test_set)

roberta_model = RobertaForSequenceClassification.from_pretrained('roberta-base')
roberta_tokenizer = RobertaTokenizerFast.from_pretrained('roberta-base', max_length = 512)

def tokenizer(batched_text):
    return roberta_tokenizer(batched_text['text'], padding = True, truncation = True)

train_set = train_set.map(tokenizer, batched = True, batch_size = len(train_set))
test_set = test_set.map(tokenizer, batched = True, batch_size = len(test_set))

train_set.set_format('torch', columns = ['input_ids', 'attention_mask', 'labels'])
test_set.set_format('torch', columns = ['input_ids', 'attention_mask', 'labels'])

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

training_args = TrainingArguments(
    num_train_epochs=3,
    per_device_train_batch_size = 4,
    gradient_accumulation_steps = 16,
    per_device_eval_batch_size= 8,
    save_strategy="epoch",
    eval_strategy = "epoch",
    disable_tqdm = False, 
    load_best_model_at_end=True,
    warmup_steps=500,
    weight_decay=0.01,
    logging_steps = 8,
    fp16 = True,
    dataloader_num_workers = 0,
    run_name = "toxic_roberta"
)

trainer = Trainer(
    model=roberta_model,
    args=training_args,
    compute_metrics=compute_metrics,
    train_dataset=train_set,
    eval_dataset=train_set,
)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
device

trainer.train()
trainer.evaluate()
trainer.save_model(model_path)
roberta_tokenizer.save_pretrained(tokenizer_path)
