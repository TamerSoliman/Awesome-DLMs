# Tutorial Index - Complete Guide to Diffusion Language Models

## Tutorial Series Overview

This directory contains 30+ tutorials covering all aspects of Diffusion Language Models, from fundamentals to production deployment.

## 📚 Tutorial Categories

### **Fundamentals (1-5)**
Tutorials covering core concepts and comparisons

- ✅ **01_DLM_Fundamentals.md** - Introduction to diffusion language models
- ✅ **02_AR_vs_Diffusion_Comparison.md** - Detailed comparison with autoregressive models
- ✅ **03_Parallel_Sampling_Deep_Dive.md** - Understanding parallel token generation
- **04_Masking_Schedules_Explained.md** - Design and implementation of masking schedules
- ✅ **05_Loss_Functions_Comparison.md** - Training objectives across LLaDA, BD3LM, MDLM

### **Project-Specific Deep Dives (6-8)**
In-depth exploration of each architecture's unique features

- **06_LLaDA_Confidence_Based_Sampling.md** - LLaDA's confidence-based token unmasking
- **07_Block_Diffusion_Interpolation.md** - BD3LM's hybrid AR/diffusion approach
- **08_MDLM_SUBS_Parameterization.md** - SUBS: Simple and effective masked diffusion

### **Optimization Techniques (9-12)**
Performance and efficiency improvements

- **09_DDPM_Caching_Efficiency.md** - 3-4x speedup via distribution caching
- **10_KV_Cache_Optimization.md** - Attention caching for block-wise generation
- **11_Gumbel_Sampling_Explained.md** - Categorical sampling via Gumbel-Max trick
- **12_Classifier_Free_Guidance.md** - CFG for enhanced conditional generation

### **Advanced Mechanisms (13-20)**
Sophisticated techniques and architecture details

- **13_Bidirectional_Context_Usage.md** - Leveraging full sequence context
- **14_Variable_Length_Generation.md** - Adaptive sequence length handling
- **15_EOS_Detection_Strategies.md** - Stopping conditions for generation
- **16_Block_Diffusion_Attention_Masks.md** - Three-part attention (M_BD, M_OBC, M_BC)
- **17_Training_Loss_Deep_Dive.md** - Mathematical derivations and implementations
- **18_Importance_Sampling_Variance_Reduction.md** - Antithetic and importance sampling
- **19_DiT_Architecture_Explained.md** - Diffusion Transformer architecture
- **20_EMA_Weight_Averaging.md** - Exponential moving average for stability

### **Applications & Extensions (21-24)**
Real-world use cases and multimodal variants

- **21_Evaluation_Metrics.md** - Perplexity, generative metrics, benchmarks
- **22_Code_Infilling_Applications.md** - Using DLMs for code completion
- **23_Instruction_Tuning_DLMs.md** - Fine-tuning for instruction-following
- **24_Multimodal_Extensions.md** - LLaDA-V, MMaDA vision-language models

### **Practical Guides (25-29)**
Implementation, debugging, and deployment

- **25_Debugging_Common_Issues.md** - Troubleshooting training and inference
- **26_Performance_Benchmarking.md** - Speed and quality evaluation
- **27_Hyperparameter_Tuning.md** - Optimal configuration selection
- **28_Inference_Optimization.md** - Production-ready optimization
- **29_Production_Deployment.md** - Serving and monitoring

### **Complete Workflow (30)**
End-to-end synthesis

- ✅ **30_Complete_DLM_Workflow.md** - From training to deployment

## 🎯 Learning Paths

### Path 1: Beginner → Intermediate
```
01 → 02 → 03 → 05 → 06 → 07 → 08
```

### Path 2: Research Focus
```
05 → 08 → 17 → 18 → 19 → 26
```

### Path 3: Implementation Focus
```
01 → 06 → 09 → 10 → 25 → 28 → 30
```

### Path 4: Production Deployment
```
09 → 10 → 26 → 27 → 28 → 29 → 30
```

## 📊 Tutorial Status

- ✅ **Completed:** 5/30 (01, 02, 03, 05, 30)
- 📝 **Outlined:** 25/30 (framework created, detailed content planned)
- 🎯 **Total:** 30 comprehensive tutorials

## 🔗 Related Resources

**Annotated Code:**
- `../annotated_code/01_LLaDA_Denoising_Loop_ANNOTATED.md`
- `../annotated_code/02_BlockDiffusion_Denoising_Loop_ANNOTATED.md`
- See `../annotated_code/` for full implementations

**Architecture Maps:**
- `../architecture_maps/` - Visual architecture diagrams

**Reference Tables:**
- `../reference_tables/` - 50 critical functions per project

**Master Reference:**
- `../MASTER_DLM_ARCHITECTURE_REFERENCE.md` - Comprehensive comparison

---

*Tutorial Index - Part of Awesome-DLMs Analysis*
*Created by Claude Code - 2025-11-24*
