from datasets import load_dataset
from transformers import AutoTokenizer


def tokenize_function(examples, tokenizer):
    src_text = examples['de']
    tgt_text = examples['en']
    # Tokenize Source (Encoder Input)
    tokenized_inputs = tokenizer(
        src_text, 
        padding="max_length", 
        truncation=True, 
        max_length=128
    )
    # attention mask: 1 for real tokens, 0 for padding tokens

    # Tokenize Target (Decoder Input/Labels)
    tokenized_targets = tokenizer(
        tgt_text, 
        padding="max_length", 
        truncation=True, 
        max_length=128
    )

    # We return a dictionary where keys become new columns in the dataset
    return {
        "input_ids": tokenized_inputs["input_ids"],
        "input_attention_mask": tokenized_inputs["attention_mask"],
        "labels": tokenized_targets["input_ids"],
        "labels_attention_mask": tokenized_targets["attention_mask"]    
    }

def preprocess(dataset, tokenizer, save_path):
    tokenized_dataset = dataset.map(tokenize_function, fn_kwargs={"tokenizer": tokenizer}, batched=True, remove_columns=datasets["train"].column_names)
    tokenized_dataset.save_to_disk(save_path)
    print(f"Saved tokenized dataset to: {save_path}")

if __name__ == "__main__":
    model_name = "Geotrend/bert-base-en-de-cased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    datasets = load_dataset("bentrevett/multi30k")
    save_path = "./data/tokenized_multi30k"
    preprocess(datasets, tokenizer, save_path)

