import torch
import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, pipeline

dataset = load_dataset("multi_nli")
print(dataset, "\n")
print(f"Labels: {dataset['train'].features['label']}\n")

print("First 5 training examples:\n")
for i in range(5):
	example = dataset['train'][i]
	premise = example['premise']
	hypothesis = example['hypothesis']
	label = example['label']
	options = ['entailment', 'neutral', 'contradiction']
	print(f"{i+1}. '{premise}', '{hypothesis}' -> {options[label]}\n")

model_name = 'bert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)

print(model.num_parameters, "\n")

def tokenize_dataset(example):
	return tokenizer(example['premise'], example['hypothesis'], truncation=True, padding='max_length', max_length=256)

print("Tokenizing dataset\n")
tokenized_dataset = dataset.map(tokenize_dataset, batched=True)

tokenized_dataset = tokenized_dataset.remove_columns(['premise', 'hypothesis'])
tokenized_dataset = tokenized_dataset.rename_column('label', 'labels')
tokenized_dataset.set_format('torch')

small_train_dataset = tokenized_dataset['train'].shuffle(seed=42).select(range(10000))
small_eval_dataset = tokenized_dataset['validation_matched'].shuffle(seed=42).select(range(1000))

def compute_metrics(eval_pred):
	logits, labels = eval_pred
	predictions = np.argmax(logits, axis=-1)
	accuracy = accuracy_score(labels, predictions)
	f1 = f1_score(labels, predictions, average='weighted')
	return {"accuracy": accuracy, "f1": f1}

training_args = TrainingArguments(
		 output_dir="./full_bert_nli",
		 num_train_epochs=4,
		 per_device_train_batch_size=16,
		 per_device_eval_batch_size=32,
		 eval_strategy='epoch',
		 save_strategy='epoch',
		 load_best_model_at_end=True,
		 metric_for_best_model='f1',
		 learning_rate=3e-4,
		 logging_steps=20,
		 report_to='none'
)

trainer = Trainer(
		 model=model,
		 args=training_args,
		 train_dataset=small_train_dataset,
		 eval_dataset=small_eval_dataset,
		 compute_metrics=compute_metrics
)

print("Starting training\n")
trainer.train()

print("Saving model and tokenizer\n")
trainer.save_model="./full_bert_nli"
tokenizer.save_pretrained="./full_bert_nli"

classifier = pipeline(
		 "text-classification",
		 model='./full_bert_nli',
		 tokenizer='./full_bert_nli'
)

pairs = [
    ("A man is riding a bicycle", "Someone is riding a vehicle"),
    ("It's raining outside", "I should bring an umbrella"),
    ("All birds can fly", "Penguins can fly"),
    ("She speaks French fluently", "She does not speak Spanish")
]

print("My bert model says:\n")
for pair in pairs:
	result = classifier(pair)[0]
	label = result['label']
	score = result['score']
	print(f"Pair: {pair[:30]}....\n")
	print(f"-> {label} (Confidence {score:.4f})\n")
