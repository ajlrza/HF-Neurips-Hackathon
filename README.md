# Learning Rate (LR) LoRA Methods Evaluation
**HuggingFace Hackathon Nov 30 - December 13 2026** 
<br>
Reproduce with ML Intern: NeurIPS 2026 Papers

A scoped reproducibility of the paper [**"Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning"**](https://arxiv.org/abs/2602.04998v2)
> This is an open-source repository for the HuggingFace ML Intern Reproducibility Hackathon 2026

> The code written here is purely on my own understanding without direct copying

# About

The paper *"Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning"* explores the implication of learning rates in
fine-tuning Large Language Models (LLM) by training with different LoRA methods on MetaMathQA dataset which is a
395,000 math question-and-answer pairs composed of GSM8k & MATH

# Claim 
_Models require different learning rates when training them to ensure efficiency in convergence during training_

The claim above motivates the paper being reproduced in this repository, under the assumption that calibrating the 
learning rates of the training configuration would result in efficient loss calculation and optimization
