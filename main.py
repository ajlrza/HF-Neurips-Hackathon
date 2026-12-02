# Copy and paste on to the terminal: 
# pip install accelerate==1.10.1 bitsandbytes==0.49.2 datasets==4.0.0 deepspeed==0.17.5 huggingface_hub==0.34.4 human_eval==1.0.3 immutabledict==4.3.1 langdetect==1.0.9 matplotlib==3.10.9 nltk==3.9.4 numpy==2.4.4 peft==0.17.1 safetensors==0.7.0 scipy==1.17.1 torch==2.7.1 tqdm==4.67.1 transformers==4.56.0 vllm==0.10.1.1

import numpy as np
import torch, json
from trl import SFTTrainer
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, peft, set_seed
from peft import LoraConfig, get_peft_model, init_lora_weights

def lora_configurer(method):

    dropout = 0.0

    if method != "LoRA" or method != "PiSSA":

        return #

    return LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
        r=128,
        lora_alpha=128,
        lora_dropout=dropout,
        bias="None",
    )

def train(model, lr, ds, config, epoch):
    adam_optim = torch.optim.AdamW(
        model.parameters(),
        lr=lr
    )
    trainer = SFTTrainer(
        model=model,
        train_dataset=ds,
        peft_config=config,
        num_train_epochs=epoch,
        optimizers=(adam_optim, None)
    )
    trained = trainer.train()
    return trained

def json_logger(results, n_run):

    json_log = {
        "LoRA": {"": ""},
        "DoRA": {"": ""},
        "Init[AB]": {"": ""},
        "MiLoRA": {"": ""},
        "PiSSA": {"": ""}
    }

    for method, result in results.items():
        json_template[method]["Learning Rate"] = result

    with open(f"{n_run} data.json", "w", encoding="utf-8") as f:
        json.dump(json_log, f, indent=4, ensure_ascii=False)
    
    print(json_log)
    return

def csv_logger(results, n_run):
    pass

def np_viz(results, n_run, title):
    pass

from peft import LoraConfig, get_peft_model

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]

LORA_METHODS = ["LoRA", "DoRA", "Init[AB]", "MiLoRA", "PiSSA"]

LEARNING_RATES = [
    2.00e-06, 
    3.56e-06, 
    6.32e-06, 
    1.12e-05, 
    2.00e-05, 
    3.56e-05, 
    6.32e-05, 
    1.12e-04, 
    2.00e-04, 
    3.56e-04, 
    6.32e-04, 
    1.12e-03, 
    2.00e-03
]

METRICS = [""]

MODEL_NAME = "Qwen/Qwen3-0.6B"

MATH_DS = load_dataset("meta-math/MetaMathQA")
GSM_DS = load_dataset("openai/gsm8k")

set_seed(3)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=(
        torch.float16
    ),
    device_map="auto",
)

ds_iter = 0

def pipeline_run(dataset):
    
    for method in LORA_METHODS:
    
        for lr in LEARNING_RATES:
            results = train(model, lr, dataset, lora_configurer(method), epoch=64)
            json_logger(results)
            csv_logger(results)

pipeline_run(MATH_DS)
pipeline_run(GSM_DS)
