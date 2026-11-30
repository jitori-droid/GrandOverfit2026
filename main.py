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

import os

if (os.name == "nt"):
    test_path = ".\\Test_Train\\test.csv"
    train_path = ".\\Test_Train\\train.csv"
elif (os.name == "posix"):
    test_path = "./Test_Train/test.csv"
    train_path = "./Test_Train/train.csv"

train_set = datasets.load_dataset("csv", data_files = train_path)
test_set = datasets.load_dataset("csv", data_files = test_path)

print(train_set["train"][45])
