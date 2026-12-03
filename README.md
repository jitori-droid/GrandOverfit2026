# GrandOverfit2026

Making a sentiment analysis model based on fine tuning the RoBERTa model, that gives a probability of the comment being toxic or not

## Installing dependencies

```pip install pandas datasets transformers torch numpy scikit-learn tqdm wandb accelerator kernels```

## Remarks on the data

We analysed the training data by first dividing it into two equal halves and then splitting each half in an 80:20 ratio. We
observed that the maximum number of words in both cases was 207. Interestingly, approximately 329 comments contained only
a single word. These were either comments that completely bypassed our tokenizer due to the use of delimiters or comments
consisting of links. Since such occurrences were relatively sparse, we decided not to introduce additional lines of code
to handle these exceptions.

After running the program we realized that, due to limited resources and time we would not be able to make a submission if we continued with the 80:20 approach
so we decided to make a reasonable tradeoff and to go with the 50:50 train:test split. Though, we know this would reduce the accuracy and consistency of the model
but given the limited time and resources that we have this is the most reasonable tradeoff we could think off.
