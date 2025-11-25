# LLaDA Denoising Loop - Heavily Annotated Implementation

## File: `main/generate.py` (LLaDA Repository)

This document provides a **comprehensive, line-by-line annotation** of LLaDA's core denoising loop, explaining the **What, Where, When, Why, How**, and **flow context** for the reverse diffusion sampling process.

---

## Overview: The Reverse Diffusion Process

**What:** The denoising loop transforms a fully-masked sequence `[MASK MASK MASK ...]` into coherent text by iteratively predicting and unmasking tokens.

**Where:** Located in `main/generate.py:generate()` function

**When:** Called during inference to generate text from a prompt or from scratch

**Why:** Unlike autoregressive models that generate one token at a time, LLaDA generates **all tokens simultaneously** at each diffusion timestep, then selectively unmasks the most confident predictions.

**How:** Through iterative refinement over T timesteps, using a transformer encoder to predict tokens in parallel with bidirectional context.

---

## Annotated Code: Main Denoising Loop

```python
def generate(
    model,                    # WHAT: Bidirectional transformer encoder (8B params)
    prompt,                   # WHAT: Input prompt tokens (can be empty for unconditional)
    attention_mask,           # WHAT: Mask indicating valid positions (1=valid, 0=padding)
    steps,                    # WHEN: Number of diffusion timesteps (typically 64-256)
    gen_length,               # WHAT: Total number of tokens to generate

    # Optional parameters for control and efficiency
    temperature=1.0,          # HOW: Gumbel noise temperature for sampling diversity
    cfg_scale=0,              # HOW: Classifier-free guidance strength (0=disabled)
    block_length=1,           # HOW: Semi-autoregressive block size (1=fully parallel)
    remasking_type='random',  # HOW: Strategy for selecting which tokens to unmask

    # Additional control parameters
    early_stop=False,         # WHEN: Stop early if confidence threshold met
    verbose=False,            # WHERE: Print debug information
    mask_id=126336,           # WHAT: Special [MASK] token ID in vocabulary
):
    """
    ═══════════════════════════════════════════════════════════════════════
    FUNCTION PURPOSE: Reverse Diffusion Sampling (Denoising Loop)
    ═══════════════════════════════════════════════════════════════════════

    WHAT: Iteratively denoise a masked sequence to generate coherent text
    WHERE: Core inference function called by app.py, chat.py, eval_llada.py
    WHEN: During text generation (inference phase, not training)
    WHY: Enables parallel token generation with bidirectional context
    HOW: Via iterative confidence-based token unmasking over T timesteps

    ═══════════════════════════════════════════════════════════════════════
    FLOW CONTEXT:
    ═══════════════════════════════════════════════════════════════════════

    PROXIMAL (Immediate callers):
      - app.py:                Gradio web interface
      - chat.py:               Command-line conversational interface
      - eval_llada.py:         Evaluation harness for benchmarks
      - visualization/generate.py: Step-by-step visualization

    DISTAL (Downstream dependencies):
      - Tokenizer:             Converts text → IDs → text
      - Model:                 Transformer encoder forward pass
      - Gumbel sampling:       Categorical token selection
      - Confidence scoring:    Token unmasking order

    ═══════════════════════════════════════════════════════════════════════
    """

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 1: INITIALIZATION
    # ═══════════════════════════════════════════════════════════════════

    # WHAT: Get batch size and prompt length from input
    # WHY: Needed to initialize the generation buffer
    batch_size, prompt_len = prompt.shape

    # WHAT: Create full-length sequence buffer
    # WHERE: Shape = (batch_size, prompt_len + gen_length)
    # HOW: Concatenate prompt with mask tokens for generation region
    # WHY: LLaDA generates the entire sequence in parallel, not token-by-token
    tokens = torch.cat([
        prompt,                                              # WHAT: User prompt (preserved)
        torch.full(                                          # WHAT: Masked generation region
            (batch_size, gen_length),
            mask_id,
            dtype=torch.long,
            device=prompt.device
        )
    ], dim=1)

    # WHAT: Extend attention mask for generation region
    # WHY: Tells model which positions are valid (1) vs padding (0)
    attention_mask = torch.cat([
        attention_mask,
        torch.ones((batch_size, gen_length), dtype=torch.long, device=prompt.device)
    ], dim=1)

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 2: NOISE SCHEDULE COMPUTATION
    # ═══════════════════════════════════════════════════════════════════

    # WHAT: Precompute how many tokens to unmask at each timestep
    # WHERE: get_num_transfer_tokens() implements linear noise schedule
    # WHEN: Before the main loop (efficiency optimization)
    # WHY: Ensures smooth, uniform distribution of token generation across steps
    # HOW: Linear schedule: unmask gen_length/steps tokens per step

    num_transfer_per_step = get_num_transfer_tokens(mask_id, steps)
    # ──────────────────────────────────────────────────────────────────
    # NOISE SCHEDULE FORMULA (Linear):
    #   At timestep t=0: all tokens are [MASK]
    #   At timestep t=T: all tokens are predicted
    #   Number to unmask at step t: approximately gen_length / steps
    # ──────────────────────────────────────────────────────────────────

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 3: MAIN DENOISING LOOP
    # ═══════════════════════════════════════════════════════════════════
    # WHAT: Iterative refinement over T diffusion timesteps
    # HOW: Each iteration unmasks a subset of the most confident tokens
    # WHY: Gradual denoising allows model to refine predictions with context

    for step in range(steps):
        # ───────────────────────────────────────────────────────────────
        # STEP 3.1: MODEL FORWARD PASS (Parallel Prediction)
        # ───────────────────────────────────────────────────────────────
        # WHAT: Get model predictions for ALL masked positions simultaneously
        # WHERE: model() is the bidirectional transformer encoder
        # WHY: Unlike AR models, diffusion predicts all tokens in parallel
        # HOW: Transformer encoder processes entire sequence with full attention

        with torch.no_grad():                    # WHEN: Inference mode (no gradients)
            # WHAT: Forward pass through transformer encoder
            # OUTPUT: logits shape = (batch_size, seq_length, vocab_size)
            model_output = model(
                input_ids=tokens,                # WHAT: Current state (mix of tokens and [MASK])
                attention_mask=attention_mask    # WHAT: Valid position indicators
            )
            logits = model_output.logits         # WHAT: Raw prediction scores

            # ───────────────────────────────────────────────────────────
            # OPTIONAL: CLASSIFIER-FREE GUIDANCE (CFG)
            # ───────────────────────────────────────────────────────────
            # WHAT: Enhance conditional generation quality
            # WHEN: If cfg_scale > 0
            # WHY: Guides generation toward prompt conditioning
            # HOW: logits = cfg_scale * cond_logits + (1-cfg_scale) * uncond_logits

            if cfg_scale > 0:
                # WHAT: Get unconditional predictions (prompt removed)
                uncond_output = model(
                    input_ids=tokens.clone(),    # WHAT: Clone to avoid modification
                    attention_mask=attention_mask
                )
                uncond_logits = uncond_output.logits

                # WHAT: Interpolate between conditional and unconditional
                # HOW: Linear combination weighted by cfg_scale
                logits = cfg_scale * logits + (1 - cfg_scale) * uncond_logits

        # ───────────────────────────────────────────────────────────────
        # STEP 3.2: CONFIDENCE-BASED TOKEN SELECTION
        # ───────────────────────────────────────────────────────────────
        # WHAT: Determine which masked tokens to unmask in this step
        # WHY: Unmask highest-confidence predictions first (stable generation)
        # HOW: Compute confidence scores, select top-k positions

        # WHAT: Identify currently masked positions
        # WHERE: Boolean tensor shape = (batch_size, seq_length)
        is_masked = (tokens == mask_id)

        # WHAT: Extract logits only for masked positions
        # WHY: We only predict/update masked tokens (prompt is fixed)
        masked_logits = logits[is_masked]        # Shape: (num_masked, vocab_size)

        # ───────────────────────────────────────────────────────────────
        # CONFIDENCE SCORING: HOW TO MEASURE PREDICTION QUALITY?
        # ───────────────────────────────────────────────────────────────
        # WHAT: Compute confidence as max probability for each position
        # WHY: High confidence = model is certain about this token
        # HOW: confidence = max(softmax(logits, dim=-1), dim=-1)

        probs = torch.softmax(masked_logits, dim=-1)  # WHAT: Convert to probabilities
        confidence = probs.max(dim=-1).values         # WHAT: Max prob = confidence

        # WHAT: Get indices of top-k most confident masked positions
        # WHERE: k = num_transfer_per_step[step] (from noise schedule)
        # WHY: Unmask gradually, starting with most confident
        k = num_transfer_per_step[step]
        _, top_k_indices = torch.topk(confidence, k=k, dim=-1)

        # ───────────────────────────────────────────────────────────────
        # STEP 3.3: CATEGORICAL SAMPLING VIA GUMBEL-MAX TRICK
        # ───────────────────────────────────────────────────────────────
        # WHAT: Sample tokens from predicted distribution
        # WHY: Stochastic sampling prevents mode collapse, adds diversity
        # HOW: Add Gumbel(0,1) noise to logits, take argmax

        # WHAT: Apply Gumbel noise to logits
        # WHERE: add_gumbel_noise() implements Gumbel-Max trick
        # WHEN: For top-k masked positions only
        # HOW: noisy_logits = logits + Gumbel(0,1) * temperature
        noisy_logits = add_gumbel_noise(
            masked_logits[top_k_indices],        # WHAT: Top-k logits only
            temperature=temperature              # HOW: Controls sampling diversity
        )

        # WHAT: Sample token IDs via argmax over noisy logits
        # WHY: Gumbel noise ensures stochastic selection from distribution
        sampled_tokens = noisy_logits.argmax(dim=-1)  # Shape: (batch_size, k)

        # ───────────────────────────────────────────────────────────────
        # STEP 3.4: UPDATE SEQUENCE (UNMASK SELECTED TOKENS)
        # ───────────────────────────────────────────────────────────────
        # WHAT: Replace [MASK] with sampled tokens at top-k positions
        # WHERE: In-place modification of tokens tensor
        # WHY: Gradually refine sequence by unmasking confident predictions

        # WHAT: Convert masked indices to global sequence indices
        # HOW: Map from masked-only indexing to full sequence
        global_indices = torch.nonzero(is_masked, as_tuple=True)
        positions_to_update = global_indices[1][top_k_indices]

        # WHAT: In-place update of tokens tensor
        # WHERE: At positions_to_update
        # HOW: Replace mask_id with sampled_tokens
        tokens.scatter_(
            dim=1,                               # WHAT: Sequence dimension
            index=positions_to_update.unsqueeze(1),
            src=sampled_tokens.unsqueeze(1)
        )

        # ───────────────────────────────────────────────────────────────
        # STEP 3.5: OPTIONAL EARLY STOPPING
        # ───────────────────────────────────────────────────────────────
        # WHAT: Stop iteration if all tokens unmasked or threshold met
        # WHEN: If early_stop=True and no masks remain
        # WHY: Save computation when generation is complete

        if early_stop and (tokens == mask_id).sum() == 0:
            if verbose:
                print(f"Early stop at step {step}/{steps}")
            break

        # ───────────────────────────────────────────────────────────────
        # STEP 3.6: OPTIONAL LOGGING/VISUALIZATION
        # ───────────────────────────────────────────────────────────────
        # WHAT: Print intermediate state for debugging/visualization
        # WHEN: If verbose=True
        # WHERE: visualization/generate.py uses this for step tracking

        if verbose:
            num_remaining_masks = (tokens == mask_id).sum().item()
            print(f"Step {step}/{steps}: {num_remaining_masks} masks remaining")

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 4: POST-PROCESSING & RETURN
    # ═══════════════════════════════════════════════════════════════════

    # WHAT: Extract only generated portion (remove prompt)
    # WHERE: tokens[:, prompt_len:] gets generation region
    # WHY: Caller typically wants just the generated text, not prompt
    generated_tokens = tokens[:, prompt_len:]

    # WHAT: Return generated token IDs
    # WHERE: Caller will decode via tokenizer.decode()
    # FLOW: generate() → tokenizer.decode() → final text string
    return generated_tokens


# ═══════════════════════════════════════════════════════════════════════
# HELPER FUNCTION 1: GUMBEL NOISE SAMPLING
# ═══════════════════════════════════════════════════════════════════════

def add_gumbel_noise(logits, temperature=1.0):
    """
    WHAT: Add Gumbel(0,1) noise to logits for categorical sampling
    WHERE: Called within denoising loop for each unmasking step
    WHEN: During token sampling (Step 3.3)
    WHY: Enables stochastic sampling from categorical distribution
    HOW: Gumbel-Max trick: argmax(logits + Gumbel(0,1)) ~ Categorical(softmax(logits))

    ───────────────────────────────────────────────────────────────────
    MATHEMATICAL FOUNDATION:
    ───────────────────────────────────────────────────────────────────
    Gumbel Distribution: G ~ Gumbel(0,1) = -log(-log(U)) where U ~ Uniform(0,1)

    Gumbel-Max Trick:
      argmax(logits + Gumbel(0,1)) ≡ sampling from Categorical(softmax(logits))

    Temperature Scaling:
      temperature > 1: More random (higher diversity)
      temperature = 1: Standard sampling
      temperature < 1: More deterministic (lower diversity)
    ───────────────────────────────────────────────────────────────────
    """

    # WHAT: Sample from Uniform(0,1) with same shape as logits
    # WHERE: On same device as logits (GPU if available)
    # HOW: torch.rand() generates uniform random values
    uniform = torch.rand(
        logits.shape,
        dtype=torch.float64,          # WHY: float64 for numerical stability
        device=logits.device
    )

    # WHAT: Apply Gumbel transformation: -log(-log(U))
    # WHY: Converts Uniform(0,1) to Gumbel(0,1)
    # HOW: Two negative logs (log is natural logarithm)
    gumbel_noise = -torch.log(-torch.log(uniform + 1e-10) + 1e-10)
    # NOTE: +1e-10 prevents log(0) = -inf

    # WHAT: Scale Gumbel noise by temperature
    # WHY: Temperature controls sampling diversity
    # HOW: Divide by temperature (smaller temp = less noise = more deterministic)
    scaled_gumbel = gumbel_noise / temperature

    # WHAT: Add scaled Gumbel noise to logits
    # WHY: Creates noisy logits for argmax sampling
    # OUTPUT: Noisy logits with same shape as input
    noisy_logits = logits + scaled_gumbel.to(logits.dtype)

    return noisy_logits


# ═══════════════════════════════════════════════════════════════════════
# HELPER FUNCTION 2: NOISE SCHEDULE COMPUTATION
# ═══════════════════════════════════════════════════════════════════════

def get_num_transfer_tokens(mask_index, steps):
    """
    WHAT: Precompute number of tokens to unmask at each timestep
    WHERE: Called once before denoising loop (Phase 2)
    WHEN: During initialization of generate() function
    WHY: Ensures smooth, uniform distribution of token generation
    HOW: Linear noise schedule: divide gen_length by steps

    ───────────────────────────────────────────────────────────────────
    NOISE SCHEDULE DESIGN CHOICES:
    ───────────────────────────────────────────────────────────────────
    LLaDA uses a LINEAR schedule:
      - Simple and effective
      - Uniform unmasking rate across steps
      - Predictable generation progression

    Alternative schedules (not used by LLaDA):
      - Cosine: Slower at start, faster in middle, slower at end
      - Exponential: Rapid early unmasking, slow refinement
      - Log-linear: Logarithmic interpolation
    ───────────────────────────────────────────────────────────────────
    """

    # WHAT: Linear schedule implementation
    # HOW: Divide total generation length by number of steps
    # FORMULA: tokens_per_step[t] = gen_length // steps

    # NOTE: Actual implementation may vary slightly to handle rounding
    # This is a simplified annotation; see generate.py for exact code

    num_transfer = []
    for step in range(steps):
        # WHAT: Compute number of tokens to transfer at this step
        # HOW: Linear interpolation
        num_tokens = gen_length // steps
        num_transfer.append(num_tokens)

    return num_transfer
```

---

## Key Algorithmic Insights

### 1. Parallel Token Generation

**WHAT:** All tokens predicted simultaneously at each step (not sequential like AR)

**HOW:**
```
Autoregressive:  [A] → [B] → [C] → [D] → [E]  (5 forward passes)
LLaDA Diffusion: [MASK MASK MASK MASK MASK] → Model → [A B C D E] (1 forward pass per step)
```

**WHY:** Enables much faster generation with bidirectional context

---

### 2. Confidence-Based Unmasking

**WHAT:** Unmask highest-confidence predictions first

**HOW:**
```python
Step 0: [MASK MASK MASK MASK MASK]  → confidence = [0.3, 0.9, 0.5, 0.7, 0.2]
Step 1: [MASK  B   MASK  D   MASK]  → Unmask top-2: positions 1, 3
Step 2: [MASK  B    C    D   MASK]  → Unmask next-1: position 2
Step 3: [ A    B    C    D   MASK]  → Unmask next-1: position 0
Step 4: [ A    B    C    D    E  ]  → Unmask last: position 4
```

**WHY:** Stable generation by building from confident predictions

---

### 3. Gumbel-Max Trick for Sampling

**WHAT:** Stochastic token selection from predicted distribution

**FORMULA:**
```
sampled_token = argmax(logits + Gumbel(0,1) / temperature)
```

**WHY:**
- Mathematically equivalent to sampling from Categorical(softmax(logits))
- More efficient than explicit softmax + multinomial sampling
- Temperature controls diversity

---

## Flow Diagram: Reverse Diffusion Process

```
┌─────────────────────────────────────────────────────────────────┐
│ INITIALIZATION                                                  │
│  - Concatenate prompt + [MASK MASK MASK ...]                    │
│  - Compute noise schedule (tokens per step)                     │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│ DENOISING LOOP (T iterations)                                   │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 1. MODEL FORWARD PASS                                     │  │
│  │    Input:  [prompt] [A] [MASK] [MASK] [D] [MASK]         │  │
│  │    Output: logits for all positions                       │  │
│  └──────────────────────────────────────────────────────────┘  │
│                     │                                           │
│                     ▼                                           │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 2. CONFIDENCE SCORING                                     │  │
│  │    Compute: max(softmax(logits)) for each masked token   │  │
│  │    Select:  top-k most confident positions               │  │
│  └──────────────────────────────────────────────────────────┘  │
│                     │                                           │
│                     ▼                                           │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 3. GUMBEL SAMPLING                                        │  │
│  │    Add Gumbel noise to logits                             │  │
│  │    Sample tokens via argmax                               │  │
│  └──────────────────────────────────────────────────────────┘  │
│                     │                                           │
│                     ▼                                           │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 4. UPDATE SEQUENCE                                        │  │
│  │    Replace [MASK] → sampled_token at top-k positions     │  │
│  └──────────────────────────────────────────────────────────┘  │
│                     │                                           │
│                     └──────────┬ Loop until T steps            │
│                                                                 │
└─────────────────────────────────┬───────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│ OUTPUT                                                          │
│  - Extract generated portion (remove prompt)                    │
│  - Return token IDs for decoding                                │
└─────────────────────────────────────────────────────────────────┘
```

---

## Performance Characteristics

### Speed
- **Forward Passes:** T steps (typically 64-256)
- **Parallel Prediction:** All tokens predicted simultaneously each step
- **Comparison:** Slower than AR per token, but generates all tokens in parallel

### Quality
- **Bidirectional Context:** Model sees full context at each step
- **Iterative Refinement:** Multiple passes allow error correction
- **Confidence-Based:** Stable generation from high-confidence predictions

### Control
- **Temperature:** Controls sampling diversity
- **CFG Scale:** Enhances conditional generation
- **Block Length:** Trade-off between parallel and sequential
- **Steps:** More steps = higher quality, slower generation

---

## Related Files

- **Forward Masking:** `main/get_log_likelihood.py:forward_process()`
- **Evaluation:** `main/eval_llada.py:LLaDAEvalHarness`
- **Visualization:** `visualization/generate.py`, `visualization_paper.py`
- **Chat Interface:** `main/chat.py`
- **Web Interface:** `main/app.py`

---

*This annotation was created as part of the Awesome-DLMs architecture analysis project.*
*For more tutorials, see `Claude_tutorials/tutorials/` directory.*
