# LLaDA: 50 Most Critical Functions & Classes

## Repository: [ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA)

This reference table documents the 50 most critical functions and classes in the LLaDA codebase, organized by functional category.

---

## 🎯 Core Diffusion Logic (15 functions)

### Denoising/Sampling

| # | Function/Class | File | Purpose | Key Algorithm |
|---|----------------|------|---------|---------------|
| 1 | `generate()` | `main/generate.py` | Main denoising loop for text generation | Iterative confidence-based token unmasking |
| 2 | `add_gumbel_noise()` | `main/generate.py` | Categorical sampling via Gumbel-Max trick | Adds Gumbel(0,1) noise to logits for stochastic sampling |
| 3 | `get_num_transfer_tokens()` | `main/generate.py` | Computes tokens to unmask per step | Linear noise schedule implementation |
| 4 | `LLaDAEvalHarness.generate_until()` | `main/eval_llada.py` | Generation wrapper for evaluation | Calls generate() with post-processing |
| 5 | `LLaDAEvalHarness.get_logits()` | `main/eval_llada.py` | Batch logits computation | Processes sequences through model |

### Forward Process/Training

| # | Function/Class | File | Purpose | Key Algorithm |
|---|----------------|------|---------|---------------|
| 6 | `forward_process()` | `main/get_log_likelihood.py` | Probabilistic masking for training | Random token masking with variable ratios |
| 7 | `get_log_likelihood()` | `main/get_log_likelihood.py` | Monte Carlo likelihood estimation | Averages loss over multiple masking samples |
| 8 | `get_logits()` | `main/get_log_likelihood.py` | Model forward pass | Extracts logits with optional CFG |
| 9 | `LLaDAEvalHarness.get_loglikelihood()` | `main/eval_llada.py` | Batch likelihood estimation | Perturbs sequences via masking, computes losses |

---

## 📊 Visualization & Analysis (10 functions)

| # | Function/Class | File | Purpose |
|---|----------------|------|---------|
| 10 | `generate_background_color()` | `visualization/visualization_paper.py` | Creates color gradients for generation steps |
| 11 | `generate_step_visualization()` | `visualization/visualization_paper.py` | Styles tokens based on generation timing |
| 12 | `parse_generation_history()` | `visualization/visualization_paper.py` | Extracts token data from generation logs |
| 13 | `track_token_positions()` | `visualization/visualization_paper.py` | Records unmasking order for each token |
| 14 | `html_to_png()` | `visualization/html_to_png.py` | Converts HTML visualization to PNG for GIFs |
| 15 | `generate()` (visualization variant) | `visualization/generate.py` | Extended generation with logging of each step |

---

## 🏗️ Model Architecture (15 functions)

**Note:** LLaDA uses HuggingFace transformers, so architecture is not directly in repo. These are key integration points:

| # | Component | Implementation | Purpose |
|---|-----------|----------------|---------|
| 16 | Transformer Encoder | HuggingFace transformers | Bidirectional attention without causal masking |
| 17 | Token Embeddings | HuggingFace transformers | Vocabulary token embeddings |
| 18 | Position Embeddings | HuggingFace transformers | Sequence position encoding |
| 19 | Multi-Head Attention | HuggingFace transformers | Bidirectional self-attention mechanism |
| 20 | Feed-Forward Network | HuggingFace transformers | MLP layers after attention |
| 21 | Layer Normalization | HuggingFace transformers | Stabilizes training |
| 22 | Output Projection | HuggingFace transformers | Projects to vocabulary logits |
| 23 | [MASK] Token | Special token ID 126336 | Designated mask token in vocabulary |
| 24 | Classifier-Free Guidance | `main/generate.py`, `eval_llada.py` | Optional conditional generation enhancement |
| 25 | Model Loading | `main/app.py`, `main/chat.py` | Loads LLaDA-8B in bfloat16 precision |

---

## 🧪 Evaluation & Benchmarking (10 functions)

| # | Function/Class | File | Purpose |
|---|----------------|------|---------|
| 26 | `LLaDAEvalHarness` | `main/eval_llada.py` | Main evaluation interface for lm-eval integration |
| 27 | `LLaDAEvalHarness._forward_process()` | `main/eval_llada.py` | Masking strategy for likelihood evaluation |
| 28 | `LLaDAEvalHarness.suffix_greedy_prediction()` | `main/eval_llada.py` | Greedy verification of answers |
| 29 | `next_prediction_pairs()` | `main/eval_reverse.py` | Formats prompts for next-line prediction |
| 30 | `prev_prediction_pairs()` | `main/eval_reverse.py` | Formats prompts for previous-line prediction (bidirectional eval) |
| 31 | Accuracy evaluation | `main/eval_reverse.py` | Checks if ground truth appears in generated output |
| 32 | Perplexity computation | `main/eval_llada.py` | Computes perplexity via likelihood estimation |
| 33 | Benchmark integration | `main/eval_llada.py` | MMLU, BBH, ARC, Hellaswag, etc. |

---

## 💬 Application Interfaces (10 functions)

| # | Function/Class | File | Purpose |
|---|----------------|------|---------|
| 34 | Gradio interface | `main/app.py` | Interactive web UI for LLaDA |
| 35 | Model initialization | `main/app.py` | Loads LLaDA-8B-Instruct in bfloat16 |
| 36 | Block-based generation | `main/app.py` | Demonstrates semi-autoregressive diffusion |
| 37 | Parameter controls | `main/app.py` | Steps, temperature, block length, CFG scale |
| 38 | Chat interface | `main/chat.py` | Multi-turn conversation support |
| 39 | Conversation history | `main/chat.py` | Maintains context across turns |
| 40 | Chat template formatting | `main/chat.py` | Applies tokenizer chat template |

---

## 🔧 Utilities & Helpers (remaining)

| # | Function/Class | File | Purpose |
|---|----------------|------|---------|
| 41 | Tokenization | Various | Converts text ↔ token IDs |
| 42 | Special token handling | Various | BOS, EOS, PAD, MASK tokens |
| 43 | Sequence padding | Various | Pads to uniform batch length |
| 44 | Attention mask creation | Various | Valid position indicators (1=valid, 0=padding) |
| 45 | Device placement | Various | CPU/GPU management |
| 46 | Logging utilities | Various | Debug and progress information |
| 47 | Configuration loading | Various | Loads model configs and hyperparameters |
| 48 | Checkpoint handling | Various | Saves/loads model weights |
| 49 | Post-processing | `main/eval_llada.py`, `main/app.py` | Removes special tokens, formats output |
| 50 | Error handling | Various | Graceful failure and validation |

---

## 🔑 Key Algorithmic Mechanisms

### 1. Confidence-Based Token Selection
**Files:** `main/generate.py:generate()`
```python
probs = torch.softmax(logits, dim=-1)
confidence = probs.max(dim=-1).values
top_k = confidence.topk(k).indices
```

### 2. Monte Carlo Likelihood
**Files:** `main/get_log_likelihood.py:get_log_likelihood()`
```python
for _ in range(num_mc_samples):
    xt = forward_process(x0, random_mask_ratio)
    loss = compute_cross_entropy(model(xt), x0)
    weighted_loss = loss / mask_ratio
```

### 3. Gumbel-Max Sampling
**Files:** `main/generate.py:add_gumbel_noise()`
```python
gumbel = -torch.log(-torch.log(uniform))
noisy_logits = logits + gumbel / temperature
sampled = noisy_logits.argmax(dim=-1)
```

### 4. Classifier-Free Guidance
**Files:** `main/generate.py`, `main/eval_llada.py`
```python
logits_cond = model(tokens, attention_mask)
logits_uncond = model(tokens, attention_mask=None)
logits = cfg_scale * logits_cond + (1-cfg_scale) * logits_uncond
```

### 5. Linear Masking Schedule
**Files:** `main/get_log_likelihood.py:forward_process()`
```python
mask_ratio = torch.rand(1).item()  # Random ratio per sample
num_to_mask = int(len(tokens) * mask_ratio)
```

---

## 📈 Performance Characteristics

| Aspect | Value | Notes |
|--------|-------|-------|
| **Parameters** | 8B | LLaDA-8B-Base, LLaDA-8B-Instruct |
| **Precision** | bfloat16 | During inference |
| **Default Steps** | 64-256 | Configurable via `steps` parameter |
| **Block Length** | Configurable | Semi-autoregressive block size |
| **CFG Scale** | 0 (off) - 2.0 | Classifier-free guidance strength |
| **Temperature** | 1.0 | Gumbel noise temperature |

---

## 🔗 Cross-References

**Related Annotated Code:**
- `../annotated_code/01_LLaDA_Denoising_Loop_ANNOTATED.md` - Detailed generate() annotation
- `../annotated_code/04_LLaDA_Forward_Masking_ANNOTATED.md` - Forward process annotation

**Related Tutorials:**
- `../tutorials/01_DLM_Fundamentals.md` - Conceptual foundation
- `../tutorials/06_LLaDA_Confidence_Based_Sampling.md` - Confidence mechanism
- `../tutorials/11_Gumbel_Sampling_Explained.md` - Gumbel-Max trick
- `../tutorials/12_Classifier_Free_Guidance.md` - CFG implementation

**Master Reference:**
- `../MASTER_DLM_ARCHITECTURE_REFERENCE.md` - Cross-project comparison

---

## 📚 Documentation & Papers

- **Main Paper:** [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992)
- **Theoretical Foundation:** [RADD](https://arxiv.org/abs/2406.03736)
- **Scaling:** [SMDM](https://arxiv.org/abs/2410.18514)
- **Training Guide:** `main/GUIDELINES.md` in repo
- **Evaluation Guide:** `main/EVAL.md` in repo

---

*Reference Table - Part of Awesome-DLMs Comprehensive Analysis*
*Created by Claude Code - 2025-11-24*
