# Tutorial 30: Complete DLM Workflow - From Training to Deployment

## End-to-End Pipeline

This tutorial synthesizes all concepts into a complete workflow.

## Phase 1: Model Selection

### Choose Your Architecture

**Decision Tree:**
```
Need large-scale, production-ready model?
  → LLaDA (8B params, bidirectional, confidence-based)

Need to interpolate AR and diffusion?
  → Block Diffusion (flexible block size)

Want simplest, fastest training?
  → MDLM (SUBS parameterization, clean code)
```

## Phase 2: Setup

### Clone and Install
```bash
# Example: MDLM
git clone https://github.com/kuleshov-group/mdlm.git
cd mdlm
pip install -r requirements.txt

# For LLaDA
git clone https://github.com/ML-GSAI/LLaDA.git
cd LLaDA
# Follow GUIDELINES.md for setup

# For Block Diffusion
git clone https://github.com/kuleshov-group/bd3lms.git
cd bd3lms
pip install -e .
```

### Prepare Data
```python
# Example: OpenWebText
from datasets import load_dataset

dataset = load_dataset('openwebtext')

# Tokenize
def tokenize(examples):
    return tokenizer(
        examples['text'],
        truncation=True,
        max_length=1024
    )

tokenized = dataset.map(tokenize, batched=True)
```

## Phase 3: Training

### MDLM Training Script
```bash
python main.py \
  mode=train \
  model=small \
  data=owt \
  parameterization=subs \
  noise=loglinear \
  batch_size=512 \
  lr=3e-4 \
  steps=1000000 \
  eval_every=10000
```

### Training Configuration
```yaml
# configs/config.yaml
model:
  backbone: dit
  hidden_dim: 768
  n_heads: 12
  n_blocks: 12
  
training:
  batch_size: 512
  lr: 3e-4
  precision: bf16
  use_ema: true
  ema_decay: 0.9999
  
diffusion:
  parameterization: subs
  noise_schedule: loglinear
  sampling_steps: 128
```

## Phase 4: Evaluation

### Perplexity Evaluation
```bash
# MDLM
python main.py \
  mode=ppl_eval \
  checkpoint=checkpoints/model-1M.pt \
  data=wikitext103

# LLaDA
python main/eval_llada.py \
  --model path/to/model \
  --tasks wikitext,lambada
```

### Generation Quality
```python
# Sample generation
python main.py \
  mode=sample_eval \
  checkpoint=checkpoints/model-1M.pt \
  num_samples=100 \
  steps=128

# Compute generative perplexity
generative_ppl = compute_gen_ppl(samples)
```

## Phase 5: Inference Optimization

### 1. DDPM Caching (3-4x speedup)
```python
# Use ddpm_cache predictor (MDLM, BD3LM)
config.sampling_predictor = 'ddpm_cache'
```

### 2. KV Caching (Block Diffusion)
```python
# Enable KV cache for block-wise generation
output = model.generate(
    prompt,
    use_kv_cache=True,
    block_stride=8
)
```

### 3. Reduce Steps
```python
# Fewer steps = faster (but lower quality)
# Start with 128, reduce to 64 or 32 if acceptable

output = model.generate(prompt, steps=64)
```

### 4. Early Stopping
```python
# Stop when no masks remain
config.early_stop = True
```

## Phase 6: Fine-Tuning

### Instruction Tuning (LLaDA)
```python
# Mask only response portion (keep prompt clean)
def sft_forward_process(prompt, response):
    # Don't mask prompt
    prompt_masked = prompt  
    
    # Mask response only
    response_masked = apply_masking(response)
    
    return torch.cat([prompt_masked, response_masked])

# Compute loss only on response
loss = compute_loss(
    model_output[:, prompt_len:],
    target_response
)
```

### Preference Optimization (LLaDA 1.5)
```python
# DPO-style optimization for diffusion
# See: LLaDA 1.5 paper (arXiv:2505.19223)

def dpo_loss(model, prompt, chosen, rejected):
    # Compute log-likelihood for both
    log_p_chosen = model.log_likelihood(prompt, chosen)
    log_p_rejected = model.log_likelihood(prompt, rejected)
    
    # DPO loss
    loss = -torch.log(torch.sigmoid(
        log_p_chosen - log_p_rejected
    ))
    return loss.mean()
```

## Phase 7: Deployment

### Model Export
```python
# Save for deployment
torch.save({
    'model_state_dict': model.state_dict(),
    'config': config,
    'tokenizer': tokenizer
}, 'model_final.pt')

# Or use HuggingFace format (Block Diffusion)
model.save_pretrained('path/to/save')
```

### Inference API
```python
# Flask/FastAPI endpoint
from fastapi import FastAPI
app = FastAPI()

@app.post("/generate")
async def generate(prompt: str, steps: int = 128):
    tokens = tokenizer.encode(prompt)
    output = model.generate(
        tokens,
        steps=steps,
        temperature=1.0
    )
    text = tokenizer.decode(output)
    return {"generated": text}
```

### Batched Inference
```python
# Process multiple prompts in parallel
def batch_generate(prompts, steps=128, batch_size=8):
    results = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i+batch_size]
        outputs = model.generate_batch(batch, steps=steps)
        results.extend(outputs)
    return results
```

## Phase 8: Monitoring

### Key Metrics
```python
import wandb

# Training metrics
wandb.log({
    'loss': loss.item(),
    'perplexity': torch.exp(loss).item(),
    'lr': optimizer.param_groups[0]['lr'],
    'grad_norm': grad_norm
})

# Generation metrics
wandb.log({
    'gen_perplexity': gen_ppl,
    'avg_length': avg_length,
    'diversity': diversity_score
})
```

### Performance Monitoring
```python
# Latency tracking
import time

start = time.time()
output = model.generate(prompt, steps=128)
latency = time.time() - start

print(f"Generation time: {latency:.2f}s")
print(f"Tokens/second: {len(output) / latency:.1f}")
```

## Common Issues & Solutions

### Issue 1: Poor Generation Quality
**Symptoms:** Incoherent text, repetition, nonsense

**Solutions:**
- Increase steps: 64 → 128 → 256
- Check masking schedule (use loglinear or cosine)
- Enable EMA during training
- Verify training loss converged

### Issue 2: Slow Inference
**Symptoms:** Generation takes too long

**Solutions:**
- Use DDPM caching (3-4x speedup)
- Enable KV cache (Block Diffusion)
- Reduce steps (128 → 64)
- Use smaller model
- Batch multiple requests

### Issue 3: Out of Memory
**Symptoms:** CUDA OOM during training

**Solutions:**
- Reduce batch size
- Enable gradient checkpointing
- Use mixed precision (bf16)
- Reduce sequence length
- Use gradient accumulation

### Issue 4: Training Instability
**Symptoms:** Loss spikes, NaN gradients

**Solutions:**
- Use SUBS parameterization (most stable)
- Enable EMA (decay=0.9999)
- Reduce learning rate
- Use gradient clipping
- Check for NaNs in data

## Best Practices Checklist

**Training:**
- ✅ Use EMA for better validation performance
- ✅ Start with SUBS parameterization (simplest)
- ✅ Monitor both training loss and generative perplexity
- ✅ Save checkpoints frequently
- ✅ Use wandb/tensorboard for tracking

**Inference:**
- ✅ Enable DDPM caching when possible
- ✅ Start with 128 steps, reduce if acceptable
- ✅ Batch requests for efficiency
- ✅ Monitor latency and throughput
- ✅ Implement early stopping

**Deployment:**
- ✅ Test on diverse prompts before production
- ✅ Set up monitoring and alerting
- ✅ Have fallback to simpler model if needed
- ✅ Document expected latency/quality
- ✅ Version control models and configs

## Quick Reference Commands

```bash
# Training
python main.py mode=train model=small data=owt

# Evaluation
python main.py mode=ppl_eval checkpoint=model.pt

# Generation
python main.py mode=sample_eval checkpoint=model.pt steps=128

# Fine-tuning
python main.py mode=train checkpoint=base_model.pt data=sft_data

# Distributed training
torchrun --nproc_per_node=8 main.py mode=train
```

## Resources

**Code Repositories:**
- LLaDA: https://github.com/ML-GSAI/LLaDA
- Block Diffusion: https://github.com/kuleshov-group/bd3lms
- MDLM: https://github.com/kuleshov-group/mdlm

**Papers:**
- LLaDA: https://arxiv.org/abs/2502.09992
- Block Diffusion: https://arxiv.org/abs/2503.09573
- MDLM: https://arxiv.org/abs/2406.07524

**Documentation:**
- Awesome-DLMs: https://github.com/VILA-Lab/Awesome-DLMs
- This tutorial series: `Claude_tutorials/`

---

*Complete DLM Workflow - End of Tutorial Series*
*Part of Awesome-DLMs Comprehensive Analysis - 2025-11-24*
