# Master DLM Architecture Reference Table

## Overview of Analyzed Projects

This document provides a comprehensive comparison of **3 distinct Diffusion Language Model (DLM) architectures** analyzed from the Awesome-DLMs repository. Each project represents a different approach to applying diffusion processes to text generation.

---

## Quick Comparison Table

| **Project** | **Diffusion Type** | **Primary Mechanism** | **Key Innovation** | **Repository** |
|-------------|-------------------|----------------------|-------------------|---------------|
| **LLaDA** | Discrete Masked | Token Masking & Unmasking | Large-scale masked diffusion with bidirectional context | [ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA) |
| **Block Diffusion (BD3LM)** | Discrete Masked (Hybrid) | Block-wise Diffusion | Interpolates between autoregressive and full diffusion | [kuleshov-group/bd3lms](https://github.com/kuleshov-group/bd3lms) |
| **MDLM** | Discrete Masked | Substitution-based Masking | Simple and effective SUBS parameterization | [kuleshov-group/mdlm](https://github.com/kuleshov-group/mdlm) |

---

## Detailed Project Breakdown

### 1. LLaDA (Large Language Diffusion Models)

#### **Core Characteristics**
- **Type:** Discrete masked diffusion
- **Scale:** 8B parameters (LLaDA-8B-Base, LLaDA-8B-Instruct)
- **Architecture:** Bidirectional Transformer Encoder
- **Masking Strategy:** Random token masking with variable ratios
- **Theoretical Foundation:** RADD (Reveals Absorbing Discrete Diffusion as Bayesian posterior modeling)

#### **Key Files & Mechanisms**

| **Mechanism** | **File Path** | **Key Functions/Classes** | **Description** |
|---------------|---------------|---------------------------|-----------------|
| **Denoising Loop** | `main/generate.py` | `generate()`, `add_gumbel_noise()`, `get_num_transfer_tokens()` | Iterative reverse sampling with confidence-based token unmasking |
| **Forward Masking** | `main/get_log_likelihood.py` | `forward_process()`, `get_log_likelihood()` | Random masking with Monte Carlo likelihood estimation |
| **Masking Schedule** | `main/get_log_likelihood.py` | `forward_process()` | Variable masking ratios with importance weighting |
| **Training Loss** | `main/get_log_likelihood.py` | `get_log_likelihood()` | Cross-entropy loss with importance sampling |
| **Model Architecture** | Not directly in repo (uses HuggingFace) | Transformer Encoder | Bidirectional attention without causal masking |
| **Evaluation** | `main/eval_llada.py` | `LLaDAEvalHarness` | Integration with lm-evaluation-harness |
| **Visualization** | `visualization/generate.py`, `visualization_paper.py` | Token tracking and HTML generation | Step-by-step diffusion process visualization |

#### **Algorithmic Mechanisms**

1. **Discrete Masking Schedule**
   - **File:** `main/get_log_likelihood.py:forward_process()`
   - **Approach:** Random variable masking ratio (x ~ random)
   - **Formula:** Mask count varies per sample, positions shuffled randomly

2. **Parallel Denoising Step**
   - **File:** `main/generate.py:generate()`
   - **Approach:** Confidence-based top-k token selection
   - **Formula:** Select highest confidence masked positions to unmask at each step

3. **Noise Prediction/Score Matching**
   - **File:** `main/generate.py:add_gumbel_noise()`
   - **Approach:** Gumbel-max trick for categorical sampling
   - **Formula:** `logits + Gumbel(0,1) * temperature`

4. **Block Diffusion** (Semi-autoregressive variant)
   - **File:** `main/generate.py:generate()`
   - **Approach:** Process in blocks for efficiency
   - **Formula:** Block-wise iterative refinement

5. **Classifier-Free Guidance**
   - **File:** `main/generate.py`, `main/eval_llada.py`
   - **Approach:** Optional CFG for conditional generation
   - **Formula:** `logits = cfg_scale * logits_cond + (1-cfg_scale) * logits_uncond`

#### **50 Most Critical Classes/Functions**

**Denoising/Sampling:**
1. `generate()` - Main denoising loop
2. `add_gumbel_noise()` - Categorical sampling
3. `get_num_transfer_tokens()` - Noise schedule
4. `LLaDAEvalHarness.generate_until()` - Generation wrapper
5. `LLaDAEvalHarness.get_logits()` - Logits extraction

**Forward Process/Training:**
6. `forward_process()` - Random masking
7. `get_log_likelihood()` - Likelihood estimation
8. `get_logits()` - Model forward pass
9. `LLaDAEvalHarness.get_loglikelihood()` - Batch likelihood

**Visualization:**
10. `generate_background_color()` - Color gradient generation
11. `generate_step_visualization()` - Token styling
12. `parse_generation_history()` - Log parsing
13. `track_token_positions()` - Unmasking order tracking
14. `html_to_png()` - Visualization export

**Architecture:** (Implemented via HuggingFace transformers)
15-30. Transformer encoder layers, attention mechanisms, embeddings

**Utilities:**
31-40. Tokenization, evaluation metrics, conversation handling

**Additional Analysis Tools:**
41. `eval_reverse.py:next_prediction_pairs()` - Forward prediction
42. `eval_reverse.py:prev_prediction_pairs()` - Backward prediction
43. `app.py` - Gradio interface
44. `chat.py` - Conversational interface
45-50. Helper functions for logging, formatting, post-processing

---

### 2. Block Diffusion (BD3LM)

#### **Core Characteristics**
- **Type:** Discrete masked diffusion with block-wise factorization
- **Innovation:** **Interpolates between autoregressive (AR) and full diffusion**
- **Block Size Parameter:** Controls interpolation (1=AR, k=block, seq_len=full diffusion)
- **Architecture:** Diffusion Transformer (DiT) with cross-attention
- **Theoretical Foundation:** Block-wise factorization of diffusion process

#### **Key Files & Mechanisms**

| **Mechanism** | **File Path** | **Key Functions/Classes** | **Description** |
|---------------|---------------|---------------------------|-----------------|
| **Denoising Loop** | `diffusion.py` | `_semi_ar_sampler()`, `_ddpm_update()`, `_ddpm_caching_update()` | Block-wise semi-autoregressive sampling |
| **Forward Masking** | `diffusion.py` | `q_xt()` | Block-level masking with variance bounds |
| **Masking Schedule** | `noise_schedule.py` | `LogLinearNoise`, `CosineNoise`, `ExpNoise` | Multiple schedule options |
| **Training Loss** | `diffusion.py` | `_loss()`, `_forward_pass_diffusion()` | Unified loss for AR and diffusion |
| **Model Architecture** | `models/hf/modeling_bd3lm.py`, `models/dit.py` | `DITBackbone`, `DDiTBlock`, `block_diff_mask()` | DiT with adaptive layer norm |
| **Block Attention** | `models/hf/modeling_bd3lm.py` | `block_diff_mask()` | Three-part attention mask (M_BD, M_OBC, M_BC) |
| **Interpolation** | `configs/algo/*.yaml` | Algorithm configurations | bd3lm.yaml, mdlm.yaml, sedd.yaml, ar.yaml |

#### **Algorithmic Mechanisms**

1. **Block Diffusion Mechanism**
   - **File:** `models/hf/modeling_bd3lm.py:block_diff_mask()` (lines 28-72)
   - **Approach:** Three-part attention mask composition
   - **Components:**
     - **M_BD (Block Diagonal):** Self-attention within noised blocks (xt)
     - **M_OBC (Offset Block Causal):** Cross-attention from xt to prior blocks in x0
     - **M_BC (Block Causal):** Updates to x0 conditioned on corresponding blocks

2. **Semi-Autoregressive Sampling**
   - **File:** `diffusion.py:_semi_ar_sampler()` (lines 979-1052)
   - **Approach:** Block-by-block generation with KV cache
   - **Formula:** Each block undergoes T diffusion steps, then moves to next block

3. **DDPM Caching Update**
   - **File:** `diffusion.py:_ddpm_caching_update()` (lines 559-603)
   - **Approach:** Pre-compute and cache probability distributions
   - **Efficiency:** 3-4x faster than standard DDPM

4. **Variance Minimization**
   - **File:** `diffusion.py` (lines 393-443)
   - **Approach:** Data-driven noise scheduling
   - **Formula:** Selects optimal sampling_eps_min/max bounds

5. **Cross-Attention Configuration**
   - **File:** `diffusion.py` (lines 847-848)
   - **Approach:** Concatenate xt and x0 for local attention
   - **Usage:** Enabled for BD3LM, disabled for pure diffusion

#### **50 Most Critical Classes/Functions**

**Diffusion Logic:**
1. `Diffusion` - Main Lightning module
2. `q_xt()` - Forward noising
3. `_loss()` - Loss computation
4. `_forward_pass_diffusion()` - Forward pass
5. `_sample()` - Sampling orchestrator
6. `_semi_ar_sampler()` - Block-wise sampling
7. `_analytic_sampler()` - Full diffusion sampling
8. `_ar_sampler()` - Autoregressive baseline
9. `_ddpm_update()` - DDPM denoising
10. `_ddpm_caching_update()` - Optimized DDPM

**Noise Schedules:**
11. `LogLinearNoise` - Default schedule
12. `CosineNoise` - Cosine interpolation
13. `ExpNoise` - Power law schedules
14. `LogarithmicNoise` - Log-based schedule
15. `compute_loss_scaling_and_move_chance()` - Schedule computation

**Model Architecture:**
16. `DITBackbone` - Main model
17. `DDiTBlock` - Transformer block
18. `block_diff_mask()` - Attention mask generation
19. `TimestepEmbedder` - Timestep conditioning
20. `BD3LMConfig` - HuggingFace config
21. `Rotary` - Rotary position embeddings
22. `DIT` - Diffusion transformer
23. `DDitFinalLayer` - Output layer

**Data & Utilities:**
24. `get_dataset()` - Dataset loading
25. `get_dataloaders()` - DataLoader creation
26. `NLL` - Negative log-likelihood metric
27. `BPD` - Bits per dimension metric
28. `Perplexity` - Perplexity metric
29. `CosineLRScheduler` - Learning rate scheduling
30. `TopKSampler` - Top-k sampling

**Training:**
31. `_train()` - Training orchestration
32. `_ppl_eval()` - Perplexity evaluation
33. `generate_samples()` - Sample generation
34. `_maybe_sub_sample()` - Variable-length handling
35. `_sample_t()` - Timestep sampling

**EMA & Checkpointing:**
36. `EMA` - Exponential moving average
37. `EMA.update()` - Weight averaging
38. `EMA.copy_to()` - Parameter replacement

**File System & Logging:**
39. `fsspec_exists()` - Cloud-compatible file ops
40. `get_logger()` - Multi-GPU logging
41. `CosineDecayWarmupLRScheduler` - LR scheduler

**Additional Samplers:**
42. `GumbelSampler` - Gumbel-Softmax
43. `BinarySampler` - Binary sampling
44. `GaussianSampler` - Gaussian sampling
45. `DeterministicTopK` - Non-stochastic top-k

**Configuration:**
46-50. Various config classes and utilities for algo, model, data configurations

---

### 3. MDLM (Masked Diffusion Language Models)

#### **Core Characteristics**
- **Type:** Discrete masked diffusion
- **Innovation:** **SUBS (Substitution) parameterization** - simplifies masked diffusion to classical MLM
- **Architecture:** DiT (Diffusion Transformer) or DiMamba (State-Space Model)
- **Key Advantage:** 3-4x faster sampling via ddpm_cache predictor
- **Conference:** NeurIPS 2024

#### **Key Files & Mechanisms**

| **Mechanism** | **File Path** | **Key Functions/Classes** | **Description** |
|---------------|---------------|---------------------------|-----------------|
| **Denoising Loop** | `diffusion.py` | `_ddpm_update()`, `_ddpm_caching_update()`, `_analytic_update()` | Multiple sampling strategies |
| **Forward Masking** | `diffusion.py` | `q_xt()`, `_forward_pass_diffusion()` | Random masking with timestep sampling |
| **Masking Schedule** | `noise_schedule.py` | `GeometricNoise`, `LogLinearNoise`, `CosineNoise` | Multiple schedule implementations |
| **Training Loss** | `diffusion.py` | `_loss()`, `_d3pm_loss()`, `_score_entropy()` | SUBS, D3PM, SEDD, AR losses |
| **Model Architecture** | `models/dit.py` | `DIT`, `DDiTBlock`, `EmbeddingLayer`, `TimestepEmbedder` | Transformer with fused operations |
| **Alternative Arch** | `models/dimamba.py` | `DiMamba`, `BiMamba` | State-space model variant |
| **EMA** | `models/ema.py` | `EMA` | Weight averaging |

#### **Algorithmic Mechanisms**

1. **SUBS Loss (Novel)**
   - **File:** `diffusion.py:_loss()` (SUBS branch)
   - **Formula:** `log_p_theta = torch.gather(input=model_output, dim=-1, index=x0[:, :, None]).squeeze(-1)`
   - **Advantage:** Direct log-probability optimization, continuous time, mixture of MLM losses

2. **D3PM Loss (Baseline)**
   - **File:** `diffusion.py:_d3pm_loss()`
   - **Formula:** Variational lower bound with time-dependent coefficients
   - **Limitation:** Discrete timestep quantization

3. **SEDD Loss (Alternative)**
   - **File:** `diffusion.py:_score_entropy()`
   - **Formula:** `pos_term = score[:, :-1].sum(dim=-1)` - entropy-based

4. **DDPM Caching (Fastest)**
   - **File:** `diffusion.py:_ddpm_caching_update()`
   - **Speed:** 3-4x faster than D3PM/SEDD
   - **Approach:** Pre-compute and cache probability distributions

5. **Noise Schedules**
   - **File:** `noise_schedule.py`
   - **Options:** Geometric, LogLinear, Cosine, CosineSqr, Linear
   - **Methods:** `total_noise(t)`, `rate_noise(t)`

#### **50 Most Critical Classes/Functions**

**Diffusion Module:**
1. `Diffusion` - Main Lightning module
2. `q_xt()` - Forward noising
3. `_loss()` - Loss computation (SUBS/D3PM/SEDD/AR)
4. `_forward_pass_diffusion()` - Forward pass
5. `_sample()` - Sampling orchestrator
6. `_ddpm_update()` - DDPM sampling
7. `_ddpm_caching_update()` - Cached DDPM (fastest)
8. `_analytic_update()` - Analytical sampling
9. `get_score()` - Score extraction
10. `_sample_t()` - Timestep sampling

**Loss Functions:**
11. `_d3pm_loss()` - D3PM variational bound
12. `_score_entropy()` - SEDD entropy loss

**Noise Schedules:**
13. `GeometricNoise` - Exponential interpolation
14. `LogLinearNoise` - Log-linear schedule
15. `CosineNoise` - Cosine-based
16. `CosineSqrNoise` - Squared cosine
17. `Linear` - Linear schedule
18. `total_noise()` - Cumulative noise
19. `rate_noise()` - Instantaneous rate

**DiT Architecture:**
20. `DIT` - Main diffusion transformer
21. `DDiTBlock` - Transformer block
22. `EmbeddingLayer` - Token embeddings
23. `TimestepEmbedder` - Noise level embeddings
24. `LabelEmbedder` - Class conditioning
25. `DDitFinalLayer` - Output logits
26. `Rotary` - Rotary position embeddings
27. `bias_dropout_add_scale_fused_train` - Fused ops (training)
28. `bias_dropout_add_scale_fused_inference` - Fused ops (inference)

**DiMamba Architecture:**
29. `DiMamba` - Mamba wrapper
30. `BiMambaForMaskedLM` - Masked LM variant
31. `BiMamba` - Bidirectional Mamba
32. `BiMambaMixerModel` - Layer stack
33. `BiMambaWrapper` - Bidirectional processing

**EMA:**
34. `EMA` - Exponential moving average
35. `EMA.update()` - Weight averaging
36. `EMA.copy_to()` - Parameter replacement
37. `EMA.store()` - Save parameters
38. `EMA.restore()` - Revert parameters

**Training & Evaluation:**
39. `main()` - Entry point
40. `_train()` - Training workflow
41. `_ppl_eval()` - Perplexity evaluation
42. `generate_samples()` - Sample generation
43. `get_dataset()` - Dataset loading
44. `get_dataloaders()` - DataLoader creation

**Metrics:**
45. `NLL` - Negative log-likelihood
46. `BPD` - Bits per dimension
47. `Perplexity` - Standard perplexity
48. `Loss` - Loss tracking

**Utilities:**
49. `CosineDecayWarmupLRScheduler` - LR scheduler
50. `get_logger()` - Multi-GPU logging

---

## Comparison: Key Diffusion Mechanisms

### Masking Schedule Comparison

| **Project** | **Schedule Type** | **Formula/Approach** | **File Reference** |
|-------------|-------------------|----------------------|-------------------|
| **LLaDA** | Variable ratio random | Random mask count per sample | `get_log_likelihood.py:forward_process()` |
| **Block Diffusion** | Log-linear (default) | σ = (1-ε)·t | `noise_schedule.py:LogLinearNoise` |
| **MDLM** | Multiple options | Geometric, LogLinear, Cosine | `noise_schedule.py` |

### Denoising Strategy Comparison

| **Project** | **Strategy** | **Key Feature** | **File Reference** |
|-------------|--------------|-----------------|-------------------|
| **LLaDA** | Confidence-based | Select high-confidence masked positions | `generate.py:generate()` |
| **Block Diffusion** | Semi-autoregressive | Block-by-block with KV cache | `diffusion.py:_semi_ar_sampler()` |
| **MDLM** | Multiple samplers | DDPM, DDPM_cache (3-4x faster), Analytic | `diffusion.py:_sample()` |

### Loss Function Comparison

| **Project** | **Loss Type** | **Innovation** | **File Reference** |
|-------------|---------------|----------------|-------------------|
| **LLaDA** | Cross-entropy with importance weighting | Monte Carlo likelihood estimation | `get_log_likelihood.py:get_log_likelihood()` |
| **Block Diffusion** | Unified AR/Diffusion | Supports both parameterizations | `diffusion.py:_loss()` |
| **MDLM** | SUBS (novel) | Simplifies to MLM, continuous time | `diffusion.py:_loss()` (SUBS branch) |

### Sampling Speed Comparison

| **Project** | **Speed Optimization** | **Technique** |
|-------------|------------------------|---------------|
| **LLaDA** | Block-wise processing | Semi-autoregressive blocks |
| **Block Diffusion** | KV cache + DDPM caching | 3-4x faster than baseline |
| **MDLM** | DDPM caching predictor | 3-4x faster than D3PM/SEDD |

---

## Architecture Innovation Summary

### LLaDA
- **Innovation:** Large-scale masked diffusion (8B params) with bidirectional context
- **Unique:** Confidence-based token selection, classifier-free guidance
- **Use Case:** General-purpose language modeling, instruction following

### Block Diffusion (BD3LM)
- **Innovation:** Interpolates between AR and diffusion via block size
- **Unique:** Three-part attention mask (M_BD, M_OBC, M_BC)
- **Use Case:** Research on trade-offs between AR and diffusion

### MDLM
- **Innovation:** SUBS parameterization simplifies masked diffusion
- **Unique:** 3-4x faster sampling, multiple architecture options (DiT, DiMamba)
- **Use Case:** Efficient masked diffusion with clean implementation

---

## Practical Usage Guide

### When to Use Each Project

1. **LLaDA**
   - Large-scale production deployments
   - Instruction-following tasks
   - Bidirectional context understanding
   - Vision-language extensions (LLaDA-V)

2. **Block Diffusion (BD3LM)**
   - Research on AR vs. diffusion trade-offs
   - Controlled interpolation between paradigms
   - Block-wise generation tasks

3. **MDLM**
   - Clean baseline implementation
   - Fast prototyping
   - Research on alternative architectures (DiMamba)
   - Efficient training and sampling

---

## Code File Quick Reference

### Critical Files Across Projects

| **File Type** | **LLaDA** | **Block Diffusion** | **MDLM** |
|---------------|-----------|---------------------|----------|
| **Main Training** | External (SMDM framework) | `diffusion.py` | `diffusion.py` |
| **Denoising Loop** | `main/generate.py` | `diffusion.py:_semi_ar_sampler()` | `diffusion.py:_ddpm_caching_update()` |
| **Forward Masking** | `main/get_log_likelihood.py` | `diffusion.py:q_xt()` | `diffusion.py:q_xt()` |
| **Noise Schedule** | Implicit in forward_process | `noise_schedule.py` | `noise_schedule.py` |
| **Model Architecture** | HuggingFace transformers | `models/hf/modeling_bd3lm.py` | `models/dit.py` |
| **Loss Computation** | `main/get_log_likelihood.py` | `diffusion.py:_loss()` | `diffusion.py:_loss()` |
| **Evaluation** | `main/eval_llada.py` | `main.py:_ppl_eval()` | `main.py:_ppl_eval()` |
| **Entry Point** | `main/app.py`, `main/chat.py` | `main.py` | `main.py` |

---

## Theory & Papers

### LLaDA
- **Main Paper:** [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992)
- **Theoretical Foundation:** [RADD - Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions](https://arxiv.org/abs/2406.03736)
- **Scaling:** [SMDM - Scaling up Masked Diffusion Models on Text](https://arxiv.org/abs/2410.18514)

### Block Diffusion
- **Main Paper:** [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2503.09573) (ICLR 2025)
- **Website:** [https://m-arriola.com/bd3lms](https://m-arriola.com/bd3lms)

### MDLM
- **Main Paper:** [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) (NeurIPS 2024)
- **Website:** [https://s-sahoo.com/mdlm/](https://s-sahoo.com/mdlm/)

---

## Repository Links

1. **LLaDA:** [https://github.com/ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA)
2. **Block Diffusion:** [https://github.com/kuleshov-group/bd3lms](https://github.com/kuleshov-group/bd3lms)
3. **MDLM:** [https://github.com/kuleshov-group/mdlm](https://github.com/kuleshov-group/mdlm)

---

## Next Steps

For detailed code walkthroughs, see:
- `annotated_code/` - Heavily annotated implementations
- `tutorials/` - 20-30 step-by-step guides
- `architecture_maps/` - Visual architecture diagrams
- `reference_tables/` - Detailed function/class references

---

*Last Updated: 2025-11-24*
*Analysis conducted via Claude Code on Awesome-DLMs repository*
