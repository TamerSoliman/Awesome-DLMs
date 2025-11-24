# Tutorial 5: Diffusion LLM Loss Functions Comparison

## Overview

This tutorial compares the training loss functions used across the three analyzed DLM projects: LLaDA, Block Diffusion, and MDLM.

## Core Training Objective

All diffusion LLMs learn to reverse the masking process:

```
Given: Masked sequence xt (with some tokens replaced by [MASK])
Predict: Original sequence x0
```

## 1. LLaDA: Cross-Entropy with Importance Weighting

### Formula
```
L = E[- log p_θ(x0 | xt) / p(xt | x0)]
```

### Implementation
**File:** `main/get_log_likelihood.py:get_log_likelihood()`

```python
def compute_llada_loss(model, x0, num_mc_samples=10):
    """
    Monte Carlo estimation of masked language model loss
    
    x0: Original clean tokens
    """
    total_loss = 0
    
    for _ in range(num_mc_samples):
        # 1. FORWARD PROCESS: Random masking
        mask_ratio = torch.rand(1).item()  # Random corruption level
        xt = forward_process(x0, mask_ratio, mask_id=MASK_ID)
        
        # 2. MODEL PREDICTION: Get logits for masked positions
        logits = model(xt)
        
        # 3. COMPUTE LOSS: Cross-entropy on masked positions
        is_masked = (xt == MASK_ID)
        loss = F.cross_entropy(
            logits[is_masked],
            x0[is_masked],
            reduction='none'
        )
        
        # 4. IMPORTANCE WEIGHTING: Normalize by mask probability
        weight = 1.0 / mask_ratio
        weighted_loss = loss * weight
        
        total_loss += weighted_loss.mean()
    
    return total_loss / num_mc_samples
```

### Key Features
- **Random masking ratio:** Different corruption levels per sample
- **Monte Carlo sampling:** Average over multiple forward processes
- **Importance weighting:** Corrects for sampling bias
- **Simple:** Direct cross-entropy on masked tokens

---

## 2. Block Diffusion: Unified AR/Diffusion Loss

### Formula
```
L = E_t[- log p_θ(x0 | xt, t)]

where t ~ Uniform(0, 1) (continuous time)
```

### Implementation
**File:** `diffusion.py:_loss()`

```python
def bd3lm_loss(model, x0, parameterization='subs'):
    """
    Unified loss supporting both AR and diffusion
    
    parameterization:
      - 'subs': Substitution (diffusion)
      - 'ar': Autoregressive
    """
    if parameterization == 'ar':
        # Standard next-token prediction
        logits = model(x0[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            x0[:, 1:].reshape(-1)
        )
        return loss
    
    else:  # 'subs' (diffusion)
        # 1. SAMPLE TIMESTEP: Continuous time sampling
        t = torch.rand(batch_size).to(device)  # t ~ U(0,1)
        
        # 2. COMPUTE NOISE LEVEL: From noise schedule
        sigma = noise_schedule.total_noise(t)
        
        # 3. FORWARD PROCESS: Probabilistic masking
        mask_prob = sigma
        xt = q_xt(x0, mask_prob, mask_id=MASK_ID)
        
        # 4. MODEL PREDICTION
        logits = model(xt, sigma=sigma)
        
        # 5. LOSS SCALING: From noise schedule
        loss_scale = noise_schedule.compute_loss_scaling(t)
        
        # 6. COMPUTE LOSS
        is_masked = (xt == MASK_ID)
        loss = F.cross_entropy(
            logits[is_masked],
            x0[is_masked],
            reduction='none'
        )
        
        return (loss * loss_scale).mean()
```

### Key Features
- **Continuous timestep sampling:** t ~ U(0,1), not discrete steps
- **Noise schedule integration:** σ(t) controls masking probability
- **Loss scaling:** Accounts for time-dependent difficulty
- **Variance minimization:** Data-driven noise schedule optimization

---

## 3. MDLM: SUBS (Substitution) Parameterization

### Formula
```
L_SUBS = E_t[- log p_θ(x0[i] | xt, t)]

Simplified: Mixture of classical MLM losses
```

### Implementation
**File:** `diffusion.py:_loss()` (SUBS branch)

```python
def mdlm_subs_loss(model, x0):
    """
    SUBS (Substitution) parameterization
    
    Innovation: Simplifies masked diffusion to MLM mixture
    """
    # 1. SAMPLE TIMESTEP
    t = sample_t(batch_size, sampling_mode='uniform')
    
    # 2. FORWARD PROCESS: Mask tokens
    sigma = noise_schedule.total_noise(t)
    xt = q_xt(x0, sigma)
    
    # 3. MODEL FORWARD PASS
    model_output = model(xt, sigma=sigma)
    
    # 4. GATHER LOG-PROBS FOR TRUE TOKENS
    # KEY INNOVATION: Direct log-probability extraction
    log_p_theta = torch.gather(
        input=model_output,           # Shape: (batch, seq_len, vocab)
        dim=-1,
        index=x0[:, :, None]          # True token indices
    ).squeeze(-1)                     # Shape: (batch, seq_len)
    
    # 5. COMPUTE LOSS (only on masked positions)
    is_masked = (xt == MASK_ID)
    loss = -log_p_theta[is_masked].mean()
    
    return loss
```

### Why SUBS is "Simple and Effective"

**Comparison to D3PM (Alternative):**

```python
# D3PM Loss (Complex):
def d3pm_loss(model_output, x0, xt, t):
    # Requires computing transition matrix terms
    q_xt_to_x0 = compute_transition_probs(xt, x0, t)
    q_xt_to_mask = compute_transition_probs(xt, MASK, t)
    
    # Log-ratio computation
    loss = -torch.log(q_xt_to_x0 / q_xt_to_mask)
    return loss.mean()

# SUBS Loss (Simple):
def subs_loss(model_output, x0, xt):
    # Direct log-probability
    log_p = model_output.gather(dim=-1, index=x0.unsqueeze(-1))
    loss = -log_p.mean()
    return loss
```

**Advantages:**
1. **No discrete timestep quantization** (continuous time)
2. **No transition matrix computations**
3. **Direct optimization** of log-probabilities
4. **Mathematically equivalent** to mixture of MLM losses

---

## Alternative: SEDD (Score-Entropy Discrete Diffusion)

### Formula
```
L_SEDD = E_t[score_entropy(p_θ(x | xt, t))]
```

### Implementation (MDLM)
```python
def sedd_loss(model_output, x0, xt, sigma):
    """
    Score-based entropy loss
    """
    # 1. Compute score (normalized probabilities)
    score = get_score(model_output, xt, sigma)
    
    # 2. Positive term: score mass on true token
    pos_term = score.gather(dim=-1, index=x0.unsqueeze(-1))
    
    # 3. Negative term: total score mass across vocabulary
    neg_term = score[:, :-1].sum(dim=-1)  # Exclude mask token
    
    # 4. Entropy loss
    loss = -(pos_term - neg_term).mean()
    
    return loss
```

---

## Comparison Table

| Loss Type | Project | Complexity | Key Feature | Performance |
|-----------|---------|------------|-------------|-------------|
| **Cross-Entropy + Importance** | LLaDA | Medium | Monte Carlo sampling | Good |
| **Unified AR/Diffusion** | BD3LM | Medium | Continuous time, variance minimization | Good |
| **SUBS** | MDLM | **Low** | Simplest, continuous time | **Best** |
| **D3PM** | MDLM (alt) | High | Transition matrices, discrete time | Good |
| **SEDD** | MDLM (alt), BD3LM (alt) | High | Score-based, entropy | Good |

---

## Variance Reduction Techniques

### 1. Importance Sampling (LLaDA)
```python
# Problem: Different mask ratios have different loss scales
# Solution: Weight by inverse of mask probability

loss = cross_entropy(logits, targets)
weighted_loss = loss / mask_ratio  # Importance weight
```

### 2. Antithetic Sampling (BD3LM, MDLM)
```python
# Problem: High variance in timestep sampling
# Solution: Sample pairs (t, 1-t) for variance reduction

t1 = torch.rand(batch_size // 2)
t2 = 1 - t1
t = torch.cat([t1, t2], dim=0)
```

### 3. Data-Driven Noise Schedule (BD3LM)
```python
# Problem: Uniform timestep sampling may be suboptimal
# Solution: Measure variance, adjust sampling distribution

# 1. Measure loss variance across timesteps
variance = measure_loss_variance_per_timestep()

# 2. Find optimal sampling bounds
eps_min, eps_max = find_min_variance_bounds(variance)

# 3. Sample from optimal range
t = sample_from_range(eps_min, eps_max)
```

---

## Practical Recommendations

### For Training Stability
- Use **SUBS** (MDLM) for simplest, most stable training
- Use **antithetic sampling** for variance reduction
- Use **EMA** (Exponential Moving Average) for better validation

### For Best Performance
- **SUBS** (MDLM): Fastest convergence, simplest code
- **Block Diffusion loss**: If interpolating AR and diffusion
- **LLaDA loss**: If using Monte Carlo estimation

### For Research
- Start with **SUBS** as baseline
- Compare to **D3PM** and **SEDD** as alternatives
- Experiment with noise schedules (cosine, log-linear, etc.)

---

## Code Reference Table

| Loss Type | Project | File | Function |
|-----------|---------|------|----------|
| **Cross-Entropy + MC** | LLaDA | `main/get_log_likelihood.py` | `get_log_likelihood()` |
| **Unified Loss** | BD3LM | `diffusion.py` | `_loss()`, `_forward_pass_diffusion()` |
| **SUBS** | MDLM | `diffusion.py` | `_loss()` (subs branch) |
| **D3PM** | MDLM | `diffusion.py` | `_d3pm_loss()` |
| **SEDD** | MDLM | `diffusion.py` | `_score_entropy()` |

---

*Part of Awesome-DLMs Analysis - See also: Tutorial 17 (Training Loss Deep Dive)*
