import datasets 
import os

if (os.name == "nt"):
    train_path = ".\\Test_Train\\train.csv"
elif (os.name == "posix"):
    train_path = "./Test_Train/train.csv"

train_data = datasets.load_dataset("csv", data_files = train_path)["train"]


len_w = lambda x: len(x.split())

first_half=train_data[:111999]
second_half=train_data[112000:]

max1=len_w(max(first_half["text"],key=len_w))
max2=len_w(max(second_half["text"],key=len_w))


min1=len_w(min(first_half["text"],key=len_w))
min2=len_w(min(second_half["text"],key=len_w))


avg1=0
avg2=0
t1=0
t2=0
one_word1 = 0
one_word2 = 0

for i in first_half["text"]:
    avg1+=len_w(i)/(112000)
    if (len_w(i) == 1):
        one_word1+=1
        # print(i)

for i in first_half["toxic"]:
        t1+=i/112000
    
for i in second_half["text"]:
    avg2+=len_w(i)/(28000)
    if (len_w(i) == 1):
        one_word2+=1

for i in second_half["toxic"]:
        t2+=i/28000

print("max1",max1)
print("max2",max2)
print("min1",min1)
print("max2",min2)
print("avg1",avg1)
print("avg2",avg2)
print("t1",t1)
print("t2",t2)
print(one_word1)
print(one_word2)