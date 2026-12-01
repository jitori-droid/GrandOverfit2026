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

if (os.name == "nt"):
    test_path = ".\\Test_Train\\test.csv"
    train_path = ".\\Test_Train\\train.csv"
elif (os.name == "posix"):
    test_path = "./Test_Train/test.csv"
    train_path = "./Test_Train/train.csv"

train_set = datasets.load_dataset("csv", data_files = train_path)
test_set = datasets.load_dataset("csv", data_files = {"test": test_path})

train_set = train_set["train"]
test_set = test_set["test"]

roberta_model = RobertaForSequenceClassification.from_pretrained('roberta-base')
roberta_tokenizer = RobertaTokenizerFast.from_pretrained('roberta-base', max_length = 512)

len_w = lambda x: len(x.split())


def tokenizer(batched_text):
    return roberta_tokenizer(batched_text['text'], padding = True, truncation = True)

train_set = train_set.map(tokenizer, batched = True, batch_size = len(train_set))
test_set = test_set.map(tokenizer, batched = True, batch_size = len(test_set))

train_set.set_format('torch', columns = ['input_ids', 'attention_mask', 'toxic'])
test_set.set_format('torch', columns = ['input_ids', 'attention_mask', 'toxic'])

print(train_set[1])

