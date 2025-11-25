# Tutorial 3: Parallel Sampling in Diffusion LLMs

## The Core Innovation: Predicting All Tokens Simultaneously

Unlike autoregressive models that predict one token at a time, diffusion LLMs predict **all positions in parallel** at each diffusion step.

## How Parallel Prediction Works

### Step-by-Step Breakdown

**Initial State (t=T):**
```
Sequence: [MASK] [MASK] [MASK] [MASK] [MASK]
```

**Model Forward Pass:**
```python
# Single forward pass predicts ALL 5 positions
logits = model(tokens)  # Shape: (batch, 5, vocab_size)

# Each position gets a full vocabulary distribution
Position 0: [0.02, 0.31, 0.05, ..., 0.12]  (vocab_size probabilities)
Position 1: [0.15, 0.08, 0.42, ..., 0.03]
Position 2: [0.07, 0.23, 0.11, ..., 0.28]
Position 3: [0.19, 0.05, 0.33, ..., 0.07]
Position 4: [0.04, 0.18, 0.09, ..., 0.41]
```

**Confidence Scoring:**
```python
# For each position, find max probability
confidence = logits.softmax(dim=-1).max(dim=-1).values

Position 0: 0.31  (most likely: "The")
Position 1: 0.42  (most likely: "quick") ✓ Highest
Position 2: 0.28  (most likely: "brown")
Position 3: 0.33  (most likely: "fox")   ✓ 2nd highest
Position 4: 0.41  (most likely: "jumps") ✓ 3rd highest
```

**Selective Unmasking:**
```python
# Unmask top-3 most confident
# Result: [MASK] [quick] [MASK] [fox] [jumps]
```

## Why This is Faster Than Sequential

### Token Generation Complexity

**Autoregressive:**
```
Generate 100 tokens:
  - 100 forward passes (sequential)
  - Each pass: O(seq_length²) attention
  - Total time: 100 × forward_pass_time
```

**Diffusion (64 steps):**
```
Generate 100 tokens:
  - 64 forward passes (iterative refinement)
  - Each pass: O(seq_length²) attention on full sequence
  - Total time: 64 × forward_pass_time
  
64 < 100 → Potentially faster!
```

### Parallelization Benefits

**Autoregressive:**
- GPU must wait for each token before next
- Batch size limited by memory
- Cannot parallelize within sequence

**Diffusion:**
- All positions computed in parallel within step
- Better GPU utilization (larger matrix operations)
- Can process multiple positions simultaneously

## Confidence-Based Unmasking (LLaDA)

### Algorithm

```python
def confidence_based_unmask(logits, tokens, num_to_unmask):
    """
    Unmask positions with highest prediction confidence
    
    Code reference: main/generate.py (LLaDA repository)
    """
    # 1. Identify currently masked positions
    is_masked = (tokens == MASK_ID)
    
    # 2. Extract logits for masked positions only
    masked_logits = logits[is_masked]  # Shape: (num_masked, vocab_size)
    
    # 3. Compute confidence: max probability per position
    probs = torch.softmax(masked_logits, dim=-1)
    confidence = probs.max(dim=-1).values  # Shape: (num_masked,)
    
    # 4. Select top-k most confident positions
    _, top_k_indices = torch.topk(confidence, k=num_to_unmask)
    
    # 5. Sample tokens for top-k positions
    sampled_tokens = sample_categorical(masked_logits[top_k_indices])
    
    # 6. Update tokens at top-k positions
    tokens[is_masked][top_k_indices] = sampled_tokens
    
    return tokens
```

### Example Execution

**Iteration 1:**
```
Input:    [M M M M M]
Logits:   [0.3, 0.8, 0.5, 0.7, 0.6]  (max probs)
Top-2:    Position 1 (0.8), Position 3 (0.7)
Output:   [M quick M fox M]
```

**Iteration 2:**
```
Input:    [M quick M fox M]
          (Model sees "quick" and "fox" as context!)
Logits:   [0.7, -, 0.6, -, 0.8]  (- = already unmasked)
Top-2:    Position 4 (0.8), Position 0 (0.7)
Output:   [The quick M fox jumps]
```

**Iteration 3:**
```
Input:    [The quick M fox jumps]
Logits:   [-, -, 0.9, -, -]
Top-1:    Position 2 (0.9)
Output:   [The quick brown fox jumps]
```

## Parallel Prediction with Bidirectional Context

### Key Advantage: Future Context

Autoregressive must predict position 2 without seeing positions 3, 4, 5.

Diffusion can use positions 3, 4, 5 to help predict position 2!

**Example:**
```
Predicting position 2:

AR (t=2):  [The quick ???]
           ↑ Only sees left context

Diffusion: [The quick ??? fox jumps]
           ↑ Sees BOTH left AND right context!
           
Result: "brown" is more obvious with "fox" context
```

### Code Illustration

```python
# Autoregressive: Causal attention
def ar_predict_position_2(tokens):
    # Can only attend to [The, quick]
    context = tokens[:2]  # Left context only
    return model(context, causal_mask=True)

# Diffusion: Bidirectional attention
def diffusion_predict_position_2(tokens):
    # Can attend to [The, quick, MASK, fox, jumps]
    context = tokens  # Full sequence context
    return model(context, causal_mask=False)
    # "fox jumps" helps predict "brown"!
```

## Noise Schedule Impact on Parallelism

### Linear Schedule (LLaDA default)

```
Step 0:   Unmask 20% of tokens → [A M M M M]
Step 1:   Unmask 20% more      → [A B M M M]
Step 2:   Unmask 20% more      → [A B C M M]
Step 3:   Unmask 20% more      → [A B C D M]
Step 4:   Unmask 20% more      → [A B C D E]

Advantage: Smooth, predictable progression
```

### Cosine Schedule

```
Step 0:   Unmask 10% → [A M M M M]
Step 1:   Unmask 30% → [A B C M M]  (More aggressive)
Step 2:   Unmask 40% → [A B C D M]
Step 3:   Unmask 20% → [A B C D E]  (Final refinement)

Advantage: Fast early generation, careful late refinement
```

## Optimization: Block-Wise Parallel Generation

### Semi-Autoregressive (Block Diffusion)

Instead of full parallelism, process in blocks:

```
Block 1 (parallel):    [M M M] → [A B C]
Block 2 (parallel):    [M M]   → [D E]
Block 3 (parallel):    [M M M] → [F G H]

Within block: Parallel diffusion
Across blocks: Sequential (can cache previous blocks)
```

**Benefit:** Faster than full diffusion, better quality than pure AR

See: `tutorials/07_Block_Diffusion_Interpolation.md`

## Performance Analysis

### Theoretical Speedup

Assume:
- Sequence length: N = 100
- Diffusion steps: T = 64
- Forward pass time: F

**Autoregressive:**
```
Time = N × F = 100F
```

**Diffusion:**
```
Time = T × F = 64F
Speedup = 100/64 = 1.56x
```

**But:** Diffusion forward passes are more expensive (bidirectional attention on full sequence)

Actual speedup: ~0.8x - 1.2x depending on optimization

### Practical Optimization Techniques

1. **KV Caching (Block Diffusion)**
   - Cache attention keys/values for already-generated blocks
   - Avoid recomputation
   - See: `tutorials/10_KV_Cache_Optimization.md`

2. **DDPM Caching (MDLM)**
   - Pre-compute categorical distributions
   - 3-4x speedup
   - See: `tutorials/09_DDPM_Caching_Efficiency.md`

3. **Early Stopping**
   - Stop when no masks remain
   - Reduces unnecessary iterations

4. **First-Hitting Time Sampling**
   - Sample tokens as soon as they reach high confidence
   - Don't wait for all T steps

## Code Example: Full Parallel Sampling

```python
def parallel_diffusion_sample(model, steps=64, length=100):
    # Initialize all masks
    tokens = torch.full((1, length), MASK_ID)
    
    for t in range(steps, 0, -1):
        # === PARALLEL PREDICTION ===
        # Single forward pass predicts ALL 100 positions
        with torch.no_grad():
            logits = model(tokens)  # Shape: (1, 100, vocab_size)
        
        # Compute confidence for all positions
        is_masked = (tokens == MASK_ID)
        masked_logits = logits[0, is_masked]
        confidence = torch.softmax(masked_logits, dim=-1).max(dim=-1).values
        
        # Unmask top-k positions
        num_to_unmask = is_masked.sum() // steps
        top_k = confidence.topk(num_to_unmask).indices
        
        # Sample tokens
        sampled = torch.multinomial(
            torch.softmax(masked_logits[top_k], dim=-1),
            num_samples=1
        ).squeeze(-1)
        
        # Update sequence
        masked_indices = torch.where(is_masked)[0]
        tokens[0, masked_indices[top_k]] = sampled
        
        # Early stop if no masks
        if not is_masked.any():
            break
    
    return tokens
```

---

*Part of Awesome-DLMs Comprehensive Analysis*
*Related: Tutorial 1 (Fundamentals), Tutorial 6 (LLaDA Confidence Sampling)*
