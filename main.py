# Copy and paste on to the terminal: 
# pip install accelerate==1.10.1 bitsandbytes==0.49.2 datasets==4.0.0 deepspeed==0.17.5 huggingface_hub==0.34.4 human_eval==1.0.3 immutabledict==4.3.1 langdetect==1.0.9 matplotlib==3.10.9 nltk==3.9.4 numpy==2.4.4 peft==0.17.1 safetensors==0.7.0 scipy==1.17.1 torch==2.7.1 tqdm==4.67.1 transformers==4.56.0 vllm==0.10.1.1



import numpy as np
import torch, json
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, peft, set_seed
from peft import LoraConfig, get_peft_model, init_lora_weights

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


def train(model, epoch):
    optimizer = torch.optim.AdamW(#model's parameters from HF or?)
    pass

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

def lora_configurer(method, init):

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
        init_lora_weights=init
    )

model = None

for method in LORA_METHODS:
    model = get_peft_model(model, lora_configurer(method))
    results = train(model)
    json_logger(results)
    csv_logger(results)
