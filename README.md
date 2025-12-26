# 🔧 Fine-Tuning a Large Language Model (LLM)

## 1️⃣ What is Fine-Tuning?

Fine-tuning is the process of **adapting a pretrained language model** to behave better on a **specific task or domain** using a **small, labeled dataset**.

* The model is **already trained** on massive text data (pretraining)
* Fine-tuning **does not teach language from scratch**
* It **adjusts pretrained weights slightly** to follow instructions better

In this project, we perform:

> **Supervised Fine-Tuning (SFT)**
> using instruction–response pairs.

---

## 2️⃣ Pretraining vs Fine-Tuning (Critical Concept)

| Stage       | Purpose                                   | Who does it                               |
| ----------- | ----------------------------------------- | ----------------------------------------- |
| Pretraining | Learn language, grammar, facts            | Model creators (OpenAI, Meta, Qwen, etc.) |
| Fine-Tuning | Learn task behavior (instructions, style) | You (this project)                        |

✅ **You are NOT pretraining a model**
✅ You are **loading pretrained weights and refining them**

---

## 3️⃣ Why `AutoModelForCausalLM`?

```python
AutoModelForCausalLM.from_pretrained(...)
```

### What is a Causal Language Model?

A **causal LM** predicts the **next token given previous tokens**:

```
P(token_n | token_1 ... token_{n-1})
```

This is the foundation of:

* Chat models
* Instruction-following models
* Text generation

### Why not other model types?

| Model Type | Used for                   |
| ---------- | -------------------------- |
| CausalLM   | Chat, instruction tuning ✅ |
| Seq2Seq    | Translation, summarization |
| MaskedLM   | BERT-style understanding   |

👉 **Instruction fine-tuning requires CausalLM**

---

## 4️⃣ What is Supervised Fine-Tuning (SFT)?

SFT trains the model on examples like:

```
[INSTRUCTION] → [EXPECTED OUTPUT]
```

Your dataset format:

```json
{
  "instruction": "...",
  "topic": "...",
  "output": "..."
}
```

During training:

* The model **sees the prompt**
* Learns to **generate the correct output**
* Loss is computed on the generated tokens

---

## 5️⃣ What is `trl` and `SFTTrainer`?

### TRL (Transformer Reinforcement Learning)

The **TRL** library provides training utilities specifically designed for:

* Instruction tuning
* Chat fine-tuning
* RLHF / DPO (advanced alignment)

### `SFTTrainer`

`SFTTrainer` is a **wrapper over Hugging Face Trainer** that:

* Automatically formats instruction datasets
* Handles tokenization
* Computes causal LM loss correctly
* Works with PEFT (LoRA)

```python
from trl import SFTTrainer
```

You are using it because:

* It is **simpler and safer** for instruction tuning
* It avoids common tokenization mistakes
* It is **industry-standard**

---

## 6️⃣ What is LoRA (Low-Rank Adaptation)?

### Problem

Full fine-tuning:

* Updates **billions of parameters**
* Requires massive GPU memory

### Solution: LoRA

LoRA:

* Freezes original model weights
* Adds **small trainable matrices**
* Updates only those small parameters

Result:

* 💾 Much lower memory usage
* ⚡ Faster training
* 🔁 Easy to swap adapters

```python
from peft import LoraConfig
```

---

## 7️⃣ What is QLoRA?

**QLoRA = Quantization + LoRA**

* Base model is loaded in **4-bit**
* LoRA adapters are trained in higher precision

This allows:

* Training large models on **single GPUs**
* Minimal quality loss

---

## 8️⃣ What is `bitsandbytes`?

`bitsandbytes` enables **low-bit quantization**:

| Precision | Memory   |
| --------- | -------- |
| FP16      | High     |
| INT8      | Medium   |
| INT4      | Very low |

Used via:

```python
BitsAndBytesConfig(load_in_4bit=True)
```

Benefits:

* Prevents CUDA OOM
* Enables Colab-scale fine-tuning
* Industry standard for QLoRA

---

## 9️⃣ Tokenizer, PAD, EOS, BOS (Why Warnings Appear)

### Special Tokens

| Token | Meaning               |
| ----- | --------------------- |
| BOS   | Beginning of sequence |
| EOS   | End of sequence       |
| PAD   | Padding token         |

When tokenizer tokens differ from model config:

* Hugging Face **automatically aligns them**
* Warning is **normal and safe**

---

## 🔟 TrainingArguments (Most Important Ones)

```python
TrainingArguments(
  per_device_train_batch_size=2,
  gradient_accumulation_steps=4,
  num_train_epochs=3,
  fp16=True,
  eval_strategy="no",
  save_strategy="epoch",
  logging_steps=10,
  report_to="none"
)
```

### Key Parameters Explained

| Parameter             | Purpose                     |
| --------------------- | --------------------------- |
| batch_size            | Tokens per GPU step         |
| gradient_accumulation | Simulates larger batch      |
| epochs                | How many passes over data   |
| fp16                  | Reduce memory usage         |
| eval_strategy         | Disable eval if no eval set |
| save_strategy         | When to save checkpoints    |

---

## 1️⃣1️⃣ What Happens During Training?

1. Tokenizer converts text → tokens
2. Model generates next tokens
3. Loss is computed vs expected output
4. Gradients update **LoRA weights only**
5. Base model remains frozen

---

## 1️⃣2️⃣ Why CUDA OOM Happens

Common reasons:

* Model too large
* Batch size too high
* FP16/BF16 mismatch
* No quantization

Fixes:

* Smaller model (0.5B–1B)
* 4-bit quantization
* Reduce batch size
* Disable bf16 on unsupported GPUs

---

## 1️⃣3️⃣ Is 50 Samples Enough?

✅ **Yes — for learning**
❌ **No — for production**

This dataset is perfect for:

* Understanding fine-tuning
* Debugging pipelines
* Demonstrating concepts
* GitHub portfolio projects

---

## 🔚 Summary

You are performing:

> **Supervised Fine-Tuning of a pretrained Causal Language Model using QLoRA**

Using:

* `AutoModelForCausalLM`
* `SFTTrainer` (TRL)
* `LoRA` (PEFT)
* `bitsandbytes` (4-bit quantization)

This is **exactly how modern LLM fine-tuning works in practice**.
