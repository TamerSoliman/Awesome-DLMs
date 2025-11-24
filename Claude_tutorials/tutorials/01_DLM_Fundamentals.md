# Tutorial 1: Diffusion Language Model Fundamentals

## Introduction

This tutorial explains the core concepts behind Diffusion Language Models (DLMs) and how they differ from traditional autoregressive (AR) language models.

## What is a Diffusion Language Model?

**Diffusion Language Models** are generative models that produce text through an iterative **denoising process**, rather than sequentially predicting one token at a time like autoregressive models.

### Key Concepts

#### 1. Forward Process (Training)
- **What:** Gradually corrupt clean text by replacing tokens with `[MASK]`
- **How:** Apply noise according to a schedule over T timesteps
- **Result:** Text → Partially masked → Fully masked

**Example:**
```
t=0:  "The quick brown fox jumps"
t=T/2: "The [MASK] brown [MASK] jumps"
t=T:  "[MASK] [MASK] [MASK] [MASK] [MASK]"
```

#### 2. Reverse Process (Inference)
- **What:** Start with fully masked sequence, iteratively unmask to generate text
- **How:** Use trained model to predict tokens at masked positions
- **Result:** Fully masked → Partially masked → Clean text

**Example:**
```
t=T:  "[MASK] [MASK] [MASK] [MASK] [MASK]"
t=T/2: "The [MASK] brown [MASK] jumps"
t=0:  "The quick brown fox jumps"
```

## Autoregressive vs. Diffusion: Core Difference

### Autoregressive (GPT-style)
```python
# Sequential generation (left to right)
tokens = [BOS]
for position in range(max_length):
    next_token = model.predict(tokens)
    tokens.append(next_token)
# Result: [BOS, "The", "quick", "brown", "fox", "jumps"]
```

**Characteristics:**
- ✅ Fast per token
- ✅ Simple training (next-token prediction)
- ❌ No bidirectional context
- ❌ Sequential (can't parallelize generation)
- ❌ Can't revise early tokens

### Diffusion (LLaDA/MDLM-style)
```python
# Parallel generation (all positions simultaneously)
tokens = ["[MASK]"] * max_length
for timestep in range(T, 0, -1):
    logits = model.predict_all(tokens)  # Predicts ALL positions
    tokens = unmask_confident_positions(logits, tokens)
# Result: ["The", "quick", "brown", "fox", "jumps"]
```

**Characteristics:**
- ✅ Bidirectional context (sees full sequence)
- ✅ Parallel prediction (all tokens at once)
- ✅ Iterative refinement (can correct errors)
- ❌ Slower (needs T forward passes)
- ❌ More complex training

## The Diffusion Process Visualized

```
TRAINING (Forward Process):
───────────────────────────
Original:  [The] [quick] [brown] [fox] [jumps]
    ↓ Add noise (random masking)
Step 1:    [The] [quick] [MASK] [fox] [jumps]
    ↓ Add more noise
Step 2:    [The] [MASK]  [MASK] [fox] [MASK]
    ↓ Continue masking
...
Step T:    [MASK] [MASK] [MASK] [MASK] [MASK]

Model learns: p(original | noisy)


INFERENCE (Reverse Process):
─────────────────────────────
Start:     [MASK] [MASK] [MASK] [MASK] [MASK]
    ↓ Model predicts all positions
Step T:    [The]  [MASK] [brown] [MASK] [MASK]  (unmask 2 most confident)
    ↓ Predict again with more context
Step T-1:  [The]  [quick] [brown] [MASK] [jumps] (unmask 2 more)
    ↓ Final prediction
...
Step 0:    [The]  [quick] [brown] [fox]  [jumps]
```

## Why Use Diffusion for Language?

### Advantages

1. **Bidirectional Context**
   - Model sees entire sequence context when predicting each token
   - Better coherence and consistency

2. **Parallel Generation**
   - Predicts all tokens simultaneously (within each diffusion step)
   - Potential for faster generation with optimizations

3. **Iterative Refinement**
   - Multiple passes allow error correction
   - Can revise earlier predictions based on later context

4. **Flexible Generation**
   - Easy to condition on arbitrary patterns (e.g., infilling)
   - Can handle bidirectional tasks naturally

### Challenges

1. **Slower Inference**
   - Requires T forward passes (typically 64-256 steps)
   - vs. Autoregressive: max_length forward passes

2. **Training Complexity**
   - More complex loss functions
   - Requires careful noise schedule design

3. **Quality Trade-offs**
   - Needs sufficient steps for good quality
   - Too few steps → poor quality

## Mathematical Foundation (Simplified)

### Forward Process (Training)
```
q(xt | x0) = Categorical(xt; p_mask[t])

where:
  x0 = original token
  xt = noised token at timestep t
  p_mask[t] = probability of masking at time t
```

### Reverse Process (Inference)
```
p(x0 | xt) = Model prediction of original token given noised version

Goal: Sample from p(x0 | xT) where xT is fully masked
```

### Training Objective
```
Minimize: E[- log p(x0 | xt)]

Meaning: Train model to predict original tokens from masked versions
```

## Discrete vs. Continuous Diffusion

### Discrete (LLaDA, MDLM, Block Diffusion)
- **Tokens:** Stay in discrete token space (IDs)
- **Noise:** Replace tokens with `[MASK]` token
- **Prediction:** Predict token IDs directly

### Continuous (DiffuSeq, Diffusion-LM)
- **Embeddings:** Work in continuous embedding space
- **Noise:** Add Gaussian noise to embeddings
- **Prediction:** Predict clean embeddings, then map to tokens

## Code Example: Simplified Diffusion Generation

```python
def diffusion_generate(model, prompt, steps=64, gen_length=20):
    """Simplified diffusion text generation"""
    
    # Initialize with all masks
    tokens = torch.full((1, gen_length), MASK_ID)
    
    # Iterative denoising
    for t in range(steps, 0, -1):
        # Compute noise level at this timestep
        sigma = t / steps
        
        # Model predicts ALL positions simultaneously
        logits = model(tokens)
        
        # Compute confidence for each masked position
        probs = torch.softmax(logits, dim=-1)
        confidence = probs.max(dim=-1).values
        
        # Unmask top-k most confident positions
        k = gen_length // steps
        top_k_positions = confidence.topk(k).indices
        
        # Sample tokens for top-k positions
        sampled_tokens = logits[top_k_positions].argmax(dim=-1)
        tokens[top_k_positions] = sampled_tokens
    
    return tokens
```

## Key Takeaways

1. **Diffusion = Iterative Denoising**: Start noisy, gradually refine to clean text
2. **Parallel Prediction**: Model predicts all tokens simultaneously (unlike AR)
3. **Bidirectional Context**: Leverages full sequence context
4. **Trade-off**: Better quality vs. slower generation
5. **Flexibility**: Natural for infilling, editing, and conditional generation

## Next Steps

- **Tutorial 2:** Deep dive into AR vs. Diffusion comparison
- **Tutorial 3:** Understanding parallel sampling mechanics
- **Tutorial 4:** Masking schedule design
- **Tutorial 6-8:** Project-specific implementations (LLaDA, Block Diffusion, MDLM)

## References

- LLaDA: https://arxiv.org/abs/2502.09992
- MDLM: https://arxiv.org/abs/2406.07524
- Block Diffusion: https://arxiv.org/abs/2503.09573

---

*Part of the Awesome-DLMs Comprehensive Analysis*
*Created by Claude Code - 2025-11-24*
