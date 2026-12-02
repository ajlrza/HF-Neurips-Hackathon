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