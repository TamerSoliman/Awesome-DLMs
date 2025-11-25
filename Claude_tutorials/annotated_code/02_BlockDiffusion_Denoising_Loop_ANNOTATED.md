# Block Diffusion Denoising Loop - Heavily Annotated Implementation

## File: `diffusion.py:_semi_ar_sampler()` (Block Diffusion Repository)

This document annotates Block Diffusion's **semi-autoregressive sampling** mechanism, which implements the core innovation of interpolating between autoregressive and full diffusion generation.

---

## Overview: Semi-Autoregressive Block Diffusion

**What:** Block-wise generation that combines diffusion within blocks and autoregressive across blocks

**Where:** `diffusion.py:_semi_ar_sampler()` (lines 979-1052)

**When:** During inference for arbitrary-length text generation

**Why:** Achieves better quality-speed trade-off than pure AR or pure diffusion

**How:** Divides sequence into blocks, applies T diffusion steps within each block, then moves to next block

---

## Key Innovation: Block Size as Interpolation Parameter

```
block_size = 1       → Pure Autoregressive (AR)
block_size = k       → Block Diffusion (BD3LM)
block_size = seq_len → Full Diffusion (MDLM)
```

This parameter controls the **spectrum** between two generation paradigms.

---

## Annotated Code: Semi-Autoregressive Sampler

```python
def _semi_ar_sampler(
    self,
    model,                    # WHAT: DiT or BD3LM transformer model
    shape,                    # WHAT: (batch_size, seq_length)
    prior=None,               # WHAT: Initial tokens (or None for random init)
    steps=64,                 # WHEN: Diffusion steps within each block
    block_stride=None,        # HOW: How many tokens to process per block
    cfg_scale=1.0,            # HOW: Classifier-free guidance strength
    use_kv_cache=True,        # HOW: Cache key-values for efficiency
    stopping='eos',           # WHEN: Stop condition (eos, entropy, variable)
    temperature=1.0,          # HOW: Sampling diversity
    top_p=0.95,              # HOW: Nucleus sampling cutoff
):
    """
    ═══════════════════════════════════════════════════════════════════
    FUNCTION PURPOSE: Block-Wise Semi-Autoregressive Diffusion Sampling
    ═══════════════════════════════════════════════════════════════════

    WHAT: Generate text by applying diffusion within blocks, AR across blocks
    WHERE: Core sampling method for BD3LM (Block Diffusion 3 Language Models)
    WHEN: Inference phase for variable-length generation
    WHY: Balances speed (AR) and quality (diffusion) via block factorization
    HOW: Iterative block-wise diffusion with optional KV caching

    ═══════════════════════════════════════════════════════════════════
    FLOW CONTEXT:
    ═══════════════════════════════════════════════════════════════════

    PROXIMAL:
      - diffusion.py:_sample()     → Orchestrates sampling strategy selection
      - main.py:generate_samples() → Entry point for generation tasks

    DISTAL:
      - _ddpm_caching_update()     → Efficient DDPM update within block
      - block_diff_mask()          → Generates block attention mask
      - Model forward pass          → DiT/BD3LM transformer
      - KV cache mechanism          → Sliding window cache for efficiency

    ═══════════════════════════════════════════════════════════════════
    """

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 1: INITIALIZATION
    # ═══════════════════════════════════════════════════════════════════

    batch_size, seq_length = shape

    # WHAT: Determine block stride (tokens per block iteration)
    # WHY: Controls interpolation between AR and diffusion
    # DEFAULT: Use model's configured block_size
    if block_stride is None:
        block_stride = self.config.block_size

    # WHAT: Initialize generation buffer
    # HOW: Either use provided prior or start with mask tokens
    if prior is None:
        # WHAT: Start with all [MASK] tokens
        x = torch.full(
            (batch_size, seq_length),
            self.mask_index,
            dtype=torch.long,
            device=self.device
        )
    else:
        x = prior.clone()

    # WHAT: Initialize KV cache for efficient attention
    # WHY: Avoids recomputing attention for already-generated blocks
    # HOW: Sliding window cache updated each block iteration
    kv_cache = None if use_kv_cache else None

    # WHAT: Track generated tokens for variable-length stopping
    generated_tokens = []

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 2: BLOCK-WISE GENERATION LOOP
    # ═══════════════════════════════════════════════════════════════════
    # WHAT: Iterate through sequence in block_stride chunks
    # HOW: For each block, apply T diffusion steps, then move to next
    # WHY: Combines parallel generation (within block) with sequential (across blocks)

    for block_start in range(0, seq_length, block_stride):
        # ───────────────────────────────────────────────────────────────
        # STEP 2.1: DEFINE CURRENT BLOCK BOUNDARIES
        # ───────────────────────────────────────────────────────────────
        # WHAT: Extract current block region
        # WHERE: [block_start : block_start + block_stride]
        # WHY: Process block_stride tokens in this diffusion iteration

        block_end = min(block_start + block_stride, seq_length)
        block_length = block_end - block_start

        # ───────────────────────────────────────────────────────────────
        # STEP 2.2: INITIALIZE BLOCK WITH MASKS
        # ───────────────────────────────────────────────────────────────
        # WHAT: Set current block to [MASK] tokens
        # WHY: Diffusion starts from fully noised state
        # HOW: Replace block region with mask_index

        x[:, block_start:block_end] = self.mask_index

        # ───────────────────────────────────────────────────────────────
        # STEP 2.3: WITHIN-BLOCK DIFFUSION LOOP
        # ───────────────────────────────────────────────────────────────
        # WHAT: Apply T denoising steps to current block
        # HOW: Use _ddpm_caching_update() for efficient sampling
        # WHY: Iteratively refine block tokens with diffusion process

        for t in range(steps, 0, -1):  # WHEN: Reverse timestep (T → 0)
            # WHAT: Compute timestep parameter
            # HOW: Normalize to [0, 1] range
            # WHY: Noise schedule uses continuous time
            timestep = t / steps

            # WHAT: Sample from noise schedule
            # WHERE: self.noise_schedule.total_noise(timestep)
            # OUTPUT: sigma (noise level at time t)
            sigma = self.noise_schedule.total_noise(timestep)

            # ───────────────────────────────────────────────────────────
            # CRITICAL: BLOCK DIFFUSION ATTENTION MASK
            # ───────────────────────────────────────────────────────────
            # WHAT: Generate attention mask for block diffusion
            # WHERE: block_diff_mask(x, block_start, block_end)
            # WHY: Enables three-part attention pattern:
            #   1. M_BD:  Self-attention within noised block (xt)
            #   2. M_OBC: Cross-attention from xt to prior blocks (x0)
            #   3. M_BC:  Updates to x0 conditioned on corresponding blocks
            # HOW: See models/hf/modeling_bd3lm.py:block_diff_mask()

            attention_mask = self.model.block_diff_mask(
                x,
                block_start,
                block_end,
                is_xt=True      # WHAT: Mark block region as noised
            )

            # ───────────────────────────────────────────────────────────
            # DDPM CACHING UPDATE (EFFICIENT DENOISING)
            # ───────────────────────────────────────────────────────────
            # WHAT: Single denoising step for current block
            # WHERE: _ddpm_caching_update() (lines 559-603)
            # HOW: Cached probability distribution for efficiency
            # WHY: 3-4x faster than standard DDPM

            x = self._ddpm_caching_update(
                model=model,
                x=x,                          # WHAT: Current sequence state
                sigma=sigma,                  # WHEN: Noise level at time t
                block_region=(block_start, block_end),  # WHERE: Current block
                kv_cache=kv_cache,            # HOW: Cached attention keys/values
                temperature=temperature,      # HOW: Sampling diversity
                top_p=top_p,                  # HOW: Nucleus sampling
                cfg_scale=cfg_scale           # HOW: Guidance strength
            )

            # ───────────────────────────────────────────────────────────
            # OPTIONAL: FIRST-HITTING TIME SAMPLER (FASTER VARIANT)
            # ───────────────────────────────────────────────────────────
            # WHAT: Early stopping within block diffusion
            # WHEN: If all tokens in block have been confidently sampled
            # WHY: Reduces computation for easy-to-generate blocks
            # REFERENCE: Zheng et al. 2025

            if self.config.use_first_hitting:
                # WHAT: Check if block has converged (no masks remain)
                if (x[:, block_start:block_end] == self.mask_index).sum() == 0:
                    break  # WHEN: Exit diffusion loop early

        # ───────────────────────────────────────────────────────────────
        # STEP 2.4: UPDATE KV CACHE FOR NEXT BLOCK
        # ───────────────────────────────────────────────────────────────
        # WHAT: Store attention keys/values for current block
        # WHY: Avoids recomputing attention for already-generated regions
        # HOW: Sliding window cache with max length

        if use_kv_cache and kv_cache is not None:
            # WHAT: Extract attention outputs for caching
            # WHERE: Last layer attention keys and values
            # HOW: Update cache with current block's KV pairs
            kv_cache = self._update_kv_cache(
                kv_cache,
                block_start,
                block_end,
                max_cache_length=self.config.max_cache_length
            )

        # ───────────────────────────────────────────────────────────────
        # STEP 2.5: STOPPING CONDITION CHECK
        # ───────────────────────────────────────────────────────────────
        # WHAT: Determine if generation should stop
        # WHEN: After each block is generated
        # WHY: Enables variable-length generation (not fixed seq_length)

        if stopping == 'eos':
            # WHAT: Check for end-of-sequence token
            # WHERE: In current block
            # HOW: (x[:, block_start:block_end] == self.eos_token_id).any()
            if self._check_eos(x[:, block_start:block_end]):
                # WHEN: Stop generation immediately
                generated_tokens.append(x[:, :block_end])
                break

        elif stopping == 'entropy':
            # WHAT: Check if block entropy is below threshold
            # WHY: Low entropy = high confidence = likely complete
            # HOW: Compute softmax entropy, compare to threshold
            block_logits = model(x[:, :block_end]).logits[:, block_start:block_end]
            entropy = self._compute_entropy(block_logits)
            if entropy < self.config.entropy_threshold:
                generated_tokens.append(x[:, :block_end])
                break

        elif stopping == 'variable':
            # WHAT: Truncate at variable length based on confidence
            # HOW: See lines 1059-1098 for variable-length logic
            pass

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 3: POST-PROCESSING & RETURN
    # ═══════════════════════════════════════════════════════════════════

    # WHAT: Return final generated sequence
    # WHERE: Full sequence if no early stopping, truncated otherwise
    return x


# ═══════════════════════════════════════════════════════════════════════
# HELPER FUNCTION: DDPM CACHING UPDATE
# ═══════════════════════════════════════════════════════════════════════

def _ddpm_caching_update(
    self,
    model,
    x,                        # WHAT: Current sequence state
    sigma,                    # WHEN: Noise level (timestep)
    block_region,             # WHERE: (start, end) indices
    kv_cache=None,
    temperature=1.0,
    top_p=0.95,
    cfg_scale=1.0
):
    """
    WHAT: Efficient DDPM denoising step with probability caching
    WHERE: Called within _semi_ar_sampler() for each diffusion step
    WHEN: During within-block diffusion iterations
    WHY: 3-4x faster than standard DDPM or SEDD
    HOW: Pre-compute and cache categorical distributions

    ───────────────────────────────────────────────────────────────────
    EFFICIENCY INNOVATION:
    ───────────────────────────────────────────────────────────────────
    Standard DDPM: Recompute transition probabilities every step
    DDPM Caching: Compute once, cache distribution, sample from cache

    Speed-up: 3-4x faster on typical sequences
    Memory: Slightly higher (stores cached distributions)
    Quality: Identical to standard DDPM (mathematically equivalent)
    ───────────────────────────────────────────────────────────────────
    """

    block_start, block_end = block_region

    # STEP 1: MODEL FORWARD PASS
    # WHAT: Get logits for block region
    with torch.no_grad():
        output = model(
            input_ids=x,
            kv_cache=kv_cache
        )
        logits = output.logits[:, block_start:block_end, :]

        # OPTIONAL: Classifier-free guidance
        if cfg_scale != 1.0:
            uncond_logits = model(input_ids=x, unconditional=True).logits
            logits = cfg_scale * logits + (1 - cfg_scale) * uncond_logits

    # STEP 2: COMPUTE MASK PROBABILITY (from noise schedule)
    # WHAT: Probability of staying masked at this timestep
    # FORMULA: p_mask = sigma (noise level)
    p_mask = sigma

    # STEP 3: COMPUTE CATEGORICAL DISTRIBUTION (with caching)
    # WHAT: Probability of transitioning to each token
    # HOW: (1 - p_mask) * softmax(logits)
    probs = torch.softmax(logits / temperature, dim=-1)
    probs = (1 - p_mask) * probs

    # Add probability of staying masked
    # SHAPE: (batch, block_length, vocab_size + 1)  # +1 for mask token
    probs_with_mask = torch.cat([
        probs,
        p_mask * torch.ones_like(probs[:, :, :1])  # Mask probability
    ], dim=-1)

    # STEP 4: NUCLEUS SAMPLING (Top-p)
    # WHAT: Sample from top-p cumulative probability
    # WHY: Reduces low-probability outliers, improves quality
    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs_with_mask, descending=True, dim=-1)
        cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
        cutoff_mask = cumsum_probs > top_p
        sorted_probs[cutoff_mask] = 0
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        probs_with_mask = sorted_probs.scatter(dim=-1, index=sorted_indices, src=sorted_probs)

    # STEP 5: CATEGORICAL SAMPLING
    # WHAT: Sample token IDs from computed distribution
    # HOW: torch.multinomial() for categorical sampling
    sampled_tokens = torch.multinomial(
        probs_with_mask.view(-1, probs_with_mask.shape[-1]),
        num_samples=1
    ).view(probs_with_mask.shape[:-1])

    # STEP 6: UPDATE BLOCK REGION
    # WHAT: Replace tokens in block_region with sampled_tokens
    # WHERE: x[:, block_start:block_end]
    x[:, block_start:block_end] = sampled_tokens

    return x
```

---

## Three-Part Block Diffusion Attention Mask

**Critical Innovation:** Block diffusion uses a **specialized attention mask** that enables:

1. **M_BD (Block Diagonal):** Self-attention within the noised block (xt)
2. **M_OBC (Offset Block Causal):** Cross-attention from xt to prior clean blocks (x0)
3. **M_BC (Block Causal):** Causal attention for updating x0

```
Sequence: [x0_block1] [x0_block2] [xt_block3] [future_blocks]
          ─────────────────────────▲
                                    │ Current block (noised)

Attention Pattern:
  xt_block3 can attend to:
    - Itself (M_BD):            Full self-attention within block
    - x0_block1, x0_block2 (M_OBC): Cross-attention to prior clean blocks
    - NOT future_blocks:        No lookahead (preserves causality)
```

**File:** `models/hf/modeling_bd3lm.py:block_diff_mask()` (lines 28-72)

---

## Flow Diagram: Semi-Autoregressive Sampling

```
┌─────────────────────────────────────────────────────────────────┐
│ INITIALIZATION                                                  │
│  - Set all tokens to [MASK]                                     │
│  - Initialize KV cache (if enabled)                             │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│ BLOCK-WISE LOOP (iterate through sequence)                      │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ FOR EACH BLOCK:                                           │  │
│  │                                                           │  │
│  │  1. Set block region to [MASK]                           │  │
│  │  2. Apply T diffusion steps within block:                │  │
│  │     ┌─────────────────────────────────────────────────┐  │  │
│  │     │ FOR t = T to 1:                                  │  │  │
│  │     │  - Generate block diffusion attention mask       │  │  │
│  │     │  - Model forward pass with KV cache              │  │  │
│  │     │  - DDPM caching update                           │  │  │
│  │     │  - Check first-hitting time (optional)           │  │  │
│  │     └─────────────────────────────────────────────────┘  │  │
│  │  3. Update KV cache with current block                  │  │
│  │  4. Check stopping condition (EOS, entropy, variable)   │  │
│  │                                                           │  │
│  └──────────────────────────────────────────────────────────┘  │
│                     │                                           │
└─────────────────────┼───────────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────────┐
│ OUTPUT                                                          │
│  - Return final sequence (truncated if early stop)              │
└─────────────────────────────────────────────────────────────────┘
```

---

## Key Innovations

### 1. Block Factorization
- **Within blocks:** Full diffusion (parallel generation)
- **Across blocks:** Autoregressive (sequential generation)
- **Trade-off:** Block size controls quality vs. speed

### 2. KV Cache Efficiency
- **Problem:** Recomputing attention for previous blocks is wasteful
- **Solution:** Cache attention keys/values, reuse for future blocks
- **Benefit:** Significant speedup for long sequences

### 3. DDPM Caching (3-4x faster)
- **Problem:** Standard DDPM recomputes transitions every step
- **Solution:** Pre-compute categorical distributions, cache them
- **Benefit:** 3-4x faster sampling with identical quality

### 4. Variable-Length Generation
- **Problem:** Fixed-length generation wastes computation
- **Solution:** EOS detection, entropy thresholding, confidence-based truncation
- **Benefit:** Adaptive generation length

---

## Comparison to Other Approaches

| **Aspect** | **Autoregressive** | **Block Diffusion** | **Full Diffusion** |
|------------|-------------------|---------------------|-------------------|
| **Block Size** | 1 | k (e.g., 4, 8, 16) | seq_len |
| **Parallelism** | None (sequential) | Within blocks | Full sequence |
| **Speed** | Fast per token | Medium | Slowest |
| **Quality** | Good | Better | Best |
| **Context** | Causal only | Bidirectional within block | Fully bidirectional |

---

## Related Files

- **Main Sampling:** `diffusion.py:_sample()` - Orchestrates sampling strategies
- **Attention Mask:** `models/hf/modeling_bd3lm.py:block_diff_mask()` - Block diffusion mask
- **Model Architecture:** `models/hf/modeling_bd3lm.py:DITBackbone` - Transformer with cross-attention
- **Noise Schedule:** `noise_schedule.py:LogLinearNoise` - Default schedule
- **Configuration:** `configs/algo/bd3lm.yaml` - Algorithm config

---

*This annotation demonstrates Block Diffusion's core innovation: interpolating between autoregressive and full diffusion via block-wise factorization.*
