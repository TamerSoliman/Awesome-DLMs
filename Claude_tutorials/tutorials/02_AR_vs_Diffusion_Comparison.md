# Tutorial 2: Autoregressive vs. Diffusion - Detailed Comparison

## Side-by-Side Generation Comparison

### Generating "The quick brown fox jumps"

#### Autoregressive (GPT-style)
```
Pass 1: [BOS]              → Predict: "The"
Pass 2: [BOS The]          → Predict: "quick"
Pass 3: [BOS The quick]    → Predict: "brown"
Pass 4: [BOS The quick brown] → Predict: "fox"
Pass 5: [BOS The quick brown fox] → Predict: "jumps"

Total: 5 forward passes (sequential)
Context: Causal (left-to-right only)
```

#### Diffusion (LLaDA-style, 4 steps)
```
Pass 1: [M M M M M]        → Predict all 5 → Unmask top 2
        → [The M M M jumps]

Pass 2: [The M M M jumps]  → Predict all 5 → Unmask top 2
        → [The quick M fox jumps]

Pass 3: [The quick M fox jumps] → Predict all 5 → Unmask top 1
        → [The quick brown fox jumps]

Pass 4: [The quick brown fox jumps] → Final refinement
        → [The quick brown fox jumps]

Total: 4 forward passes (parallel predictions)
Context: Bidirectional (sees full sequence)
```

## Performance Trade-offs

| Aspect | Autoregressive | Diffusion |
|--------|---------------|-----------|
| **Forward Passes** | N (sequence length) | T (diffusion steps) |
| **Typical Values** | 100-1000 | 64-256 |
| **Generation Speed** | Fast for short sequences | Can be faster for long sequences |
| **Parallelism** | None (sequential) | Within each step (all tokens) |
| **Context** | Causal (past only) | Bidirectional (past + future) |
| **Quality** | Good | Comparable or better |
| **Sampling Control** | Temperature, top-k, top-p | Steps, schedules, guidance |

## When to Use Each Approach

### Use Autoregressive When:
- ✅ Generating short sequences (< 100 tokens)
- ✅ Need fast single-token latency
- ✅ Streaming output is important
- ✅ Causal structure is natural (e.g., dialogue)
- ✅ Well-established infrastructure (GPT, LLaMA)

### Use Diffusion When:
- ✅ Generating with bidirectional constraints
- ✅ Need to revise/refine output iteratively
- ✅ Infilling or editing tasks
- ✅ Parallel hardware utilization important
- ✅ Quality more important than speed

## Code Comparison

### Autoregressive Sampling
```python
def ar_generate(model, prompt_ids, max_length=100):
    tokens = prompt_ids.clone()
    
    for i in range(max_length):
        # Forward pass: predict next token only
        logits = model(tokens)[:, -1, :]
        
        # Sample next token
        next_token = sample_categorical(logits, temperature=1.0)
        
        # Append to sequence
        tokens = torch.cat([tokens, next_token.unsqueeze(-1)], dim=-1)
        
        # Stop if EOS
        if next_token == EOS_TOKEN:
            break
    
    return tokens
```

### Diffusion Sampling (Simplified)
```python
def diffusion_generate(model, prompt_ids, gen_length=100, steps=64):
    # Initialize with masks
    tokens = torch.cat([
        prompt_ids,
        torch.full((1, gen_length), MASK_ID)
    ], dim=-1)
    
    for t in range(steps, 0, -1):
        # Forward pass: predict ALL positions
        logits = model(tokens)
        
        # Identify masked positions
        is_masked = (tokens == MASK_ID)
        
        # Compute confidence
        probs = torch.softmax(logits[is_masked], dim=-1)
        confidence = probs.max(dim=-1).values
        
        # Unmask top-k positions
        k = is_masked.sum() // steps
        top_k = confidence.topk(k).indices
        
        # Sample and update
        sampled = sample_categorical(logits[is_masked][top_k])
        tokens[is_masked][top_k] = sampled
    
    return tokens
```

## Real-World Example: Sentence Completion

**Prompt:** "The cat sat on the"

### AR Generation
```
t=0: "The cat sat on the"
t=1: "The cat sat on the mat"
t=2: "The cat sat on the mat."

Advantages:
- Simple, fast
- Natural left-to-right flow

Limitations:
- Cannot revise "mat" based on sentence ending
- Must commit to each token immediately
```

### Diffusion Generation
```
t=T:   "The cat sat on the [MASK] [MASK]"
t=T/2: "The cat sat on the mat [MASK]"
       (Predicts "mat" is likely, but keeps refining)
t=0:   "The cat sat on the mat."
       (Final check confirms "mat" + "." is coherent)

Advantages:
- Can revise "mat" if later context suggests otherwise
- Bidirectional coherence check

Limitations:
- Slower (multiple passes)
```

## Attention Mechanism Differences

### Autoregressive Attention (Causal Mask)
```
     T  h  e     c  a  t
T  [✓  ✗  ✗     ✗  ✗  ✗]  ← Can only see "T"
h  [✓  ✓  ✗     ✗  ✗  ✗]  ← Can see "T", "h"
e  [✓  ✓  ✓     ✗  ✗  ✗]  ← Can see "T", "h", "e"
   [✓  ✓  ✓     ✓  ✗  ✗]  
c  [✓  ✓  ✓     ✓  ✓  ✗]
a  [✓  ✓  ✓     ✓  ✓  ✓]  ← Can see all previous
t  [✓  ✓  ✓     ✓  ✓  ✓]
```

### Diffusion Attention (Bidirectional)
```
     T  h  e     c  a  t
T  [✓  ✓  ✓     ✓  ✓  ✓]  ← Can see ALL tokens
h  [✓  ✓  ✓     ✓  ✓  ✓]
e  [✓  ✓  ✓     ✓  ✓  ✓]
   [✓  ✓  ✓     ✓  ✓  ✓]
c  [✓  ✓  ✓     ✓  ✓  ✓]
a  [✓  ✓  ✓     ✓  ✓  ✓]
t  [✓  ✓  ✓     ✓  ✓  ✓]
```

## Hybrid: Block Diffusion

Block Diffusion (BD3LM) interpolates between AR and full diffusion:

```
Block 1: [M M]     → Diffusion → [The quick]
         ↓ (AR transition to next block)
Block 2: [M M]     → Diffusion → [brown fox]
         ↓
Block 3: [M]       → Diffusion → [jumps]

Within blocks: Bidirectional (diffusion)
Across blocks: Causal (autoregressive)
```

**Parameters:**
- `block_size = 1`: Pure AR
- `block_size = 4`: Block Diffusion
- `block_size = seq_len`: Pure Diffusion

---

*See Tutorial 7 for Block Diffusion deep dive*
*Part of Awesome-DLMs Analysis - 2025-11-24*
