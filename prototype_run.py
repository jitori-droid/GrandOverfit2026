import pandas as pd

import datasets

from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline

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
    test_path = ".\\Test_Train\\test.csv"
    model_path = ".\\model\\r1"
    tokenizer_path = ".\\model\\r1tokenizer"
    model2_path = ".\\model\\r2"
    tokenizer2_path = ".\\model\\r2tokenizer"
    result1_path = ".\\Test_Train\\result1.csv"
elif (os.name == "posix"):
    test_path = "./Test_Train/test.csv"
    model_path = "./model/r1"
    tokenizer_path = "./model/r1tokenizer"
    model2_path = "./model/r2"
    tokenizer2_path = "./model/r2tokenizer"
    result1_path = "./Test_Train/result1.csv"

roberta_model = AutoModelForSequenceClassification.from_pretrained(model_path)
roberta_tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, max_length = 512)

roberta_classifier = TextClassificationPipeline(model = roberta_model, tokenizer = roberta_tokenizer)

fields = ["id", "text", "toxic"]
result_list = []
text_list = []
id_list = []
toxic_list = []

with open(test_path, 'r') as test_file:
    test_data = csv.reader(test_file)
    header_met = False
    score = 0
    for row in test_data:
        if (not header_met):
            print("header met!!")
            header_met = True
            continue
        test_id = row[0]
        test_text = row[1]
        id_list.append(test_id)
        text_list.append(test_text)
        score += 1
        if (score > 100):
            break

toxic_list = [x["score"] for x in roberta_classifier(text_list)]

for i in range(len(text_list)):
    result_list.append({fields[0]:id_list[i], fields[1]:text_list[i], fields[2]:toxic_list[i]})

with open(result1_path, mode = 'w', newline = '') as result_file:
    writer = csv.DictWriter(result_file, fieldnames = fields)
    writer.writeheader()
    writer.writerows(result_list)


