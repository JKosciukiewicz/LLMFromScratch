# TODO

The aim is a portfolio project that shows LLM knowledge up to the current frontier models (Qwen4, DeepSeek V4, Mistral 5 and similar). Sections match the chapter folders under `notebooks/`. Each item is one notebook unless noted.

## 1. Foundations (`01_foundations/`)

- [x] Word embedding and tokenization (notebook 1.1)
- [x] Attention (notebook 1.2)
- [x] Base LLM inference and pretraining (notebooks 1.3 and 1.4)
- [x] Sampling strategies (notebook 1.5)
- [x] Tokenizer from scratch (BPE), since notebook 1.1 uses tiktoken (notebook 1.6)

## 2. Efficiency (`02_efficiency/`)

- [x] Improving attention efficiency (notebook 2.1): KV cache, GQA, sliding window, MQA with a DeepSeek-style sparse indexer, and compressed sparse attention
- [x] Improved LLM inference and pretraining with KV cache, fused attention and RoPE (notebooks 2.2 and 2.3)
- [x] Pretraining and inference on Project Gutenberg books (notebooks 2.4 and 2.5)

## 3. Frontier architecture (`03_frontier_architecture/`)

What the latest open models actually ship (Qwen4, DeepSeek V4, Mistral 5). Check the model cards and tech reports before writing each one:

- [x] RMSNorm, SwiGLU and QK-norm (notebook 3.1): swap LayerNorm and GELU, compare against the current model
- [x] Multi-head latent attention (MLA), a follow-up to notebook 2.1 (notebook 3.2)
- [x] Mixture of experts (notebook 3.3): router, top-k routed experts plus a shared expert, load balancing (Qwen4-35B-A3B uses 8 of 256 experts plus one shared, Mistral 5 uses 10 of 512 plus one shared)
- [x] Latent and shortcut MoE (notebook 3.3): run the routed experts in a smaller latent dimension (Nemotron), and feed the router and routed experts the block input before attention so they run in parallel with it (Mistral 5)
- [x] Linear attention (notebook 3.4): Gated DeltaNet (Qwen4), then Gated DeltaProduct (Mistral 5), which updates the memory several times per token. Build it up from plain linear attention, the delta rule and gating
- [x] Hybrid stack and memory (notebook 3.4): mix linear and softmax attention layers (about 3 to 1 in Qwen4, 4 to 1 in Mistral 5 Nano) and plot KV-cache memory against context length for pure softmax, pure linear and the hybrid
- [x] Multi-token prediction (notebook 3.5): parallel heads (Meta) and sequential modules (DeepSeek-V3), trained on a frozen model, plus speculative decoding with an acceptance rate
- [x] Manifold-constrained hyper-connections (mHC), as in DeepSeek V4 (notebook 3.6): the stability problem, Sinkhorn-Knopp and the mHC layer. Attaching it to the model comes with the final combined model
- [x] N-gram embeddings (notebook 3.7): hashed tables, hash heads, the Engram gate and offloading the tables to disk. Attaching the layer to the model comes with the final combined model (per-layer n-gram embedding parameters in Qwen4-35B-A3B)
- [x] Looped LLM (notebook 3.8): reusing one block across several passes, parameters against FLOPs, input injection and step embeddings, early exit, and per-pass against shared KV cache
- [x] Put it together (notebooks 3.9 and 3.10): one small model with the best of the above, trained and compared against the base model

## 4. Training and evaluation (`04_training_and_eval/`)

- [x] Training loop done right (notebook 4.1): LR warmup and cosine decay, gradient accumulation, gradient clipping, mixed precision, `torch.compile`
- [x] Evaluation (notebook 4.2): perplexity on a held-out set plus a small benchmark

## 5. Post-training (`05_post_training/`)

- [x] Instruction fine-tuning (SFT, notebook 5.1): chat template, loss masking on the prompt, small dataset
- [x] LoRA and DoRA (notebook 5.2)
- [x] Preference tuning (DPO, notebook 5.3)
- [ ] QLoRA [skip for now, finish after quantization notebook]
- [ ] Representation engineering and directional ablation ("abliteration") ([Zou et al., 2023](https://arxiv.org/abs/2310.01405); [Arditi et al., 2024](https://arxiv.org/abs/2406.11717)): finding linear behavior directions in the residual stream via difference-in-means, inference-time activation steering, and permanent directional ablation via weight orthogonalization

## 6. Reasoning (`06_reasoning/`)

Built around `Qwen/Qwen3-0.6B-Base` and `MATH-500`, following [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch) with recent RLVR variants:

- [ ] Evaluating reasoning models and math verifiers (notebook 6.1): answer extraction for nested `\boxed{...}` with fallbacks, LaTeX normalization, symbolic equivalence checking with SymPy (exported to `reasoning/verifier.py`), and baseline `MATH-500` evaluation of `Qwen3-0.6B-Base` against `Qwen3-0.6B`
- [ ] Inference-time scaling (notebook 6.2): Chain-of-Thought prompting, temperature and top-p sampling, majority voting (self-consistency) across N samples, heuristic and average log-probability confidence scoring for Best-of-N and tie-breaking, and iterative self-refinement with failure-mode analysis
- [ ] Reinforcement learning with verifiable rewards and GRPO (notebook 6.3): removing PPO's critic network via group-relative advantages, batched rollout generation on the MATH training split (excluding `MATH-500`), verifiable binary rewards, response-masked REINFORCE-style GRPO loss, and training `Qwen3-0.6B-Base`
- [ ] Stabilizing and modernizing GRPO (notebook 6.4): PPO ratio clipping and DAPO asymmetric clip-higher, KL penalty to a frozen reference policy, format rewards (`<think>` and `\boxed{}`), Dr. GRPO (removing standard-deviation and length bias), DAPO dynamic sampling and token-level loss, plus a brief overview of GSPO for MoE models
- [ ] Distilling reasoning models (notebook 6.5): hard distillation via SFT on verified teacher `<think>` traces (DeepSeek-R1 / Qwen3) with prompt loss masking, soft logit-level KL distillation on a small teacher-student pair, and a chapter-wide `MATH-500` comparison table across base, inference-time scaling, GRPO, and distilled models

## 7. Engineering (`07_engineering/`)

- [x] Memory and FLOPs counting, activation checkpointing (notebook 7.1)
- [ ] Parameter deactivation and offloading
- [ ] Quantization: simulate block-scaled 4-bit weights (MXFP4, as in the Mistral 5 experts) and show the memory saving against the quality loss
- [ ] Scaling laws and Chinchilla-optimal sizing ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)): matching parameter count to dataset size (tokens) for a fixed compute budget (~20 tokens per parameter, isoFLOP curves), sizing depth/width/heads for a target parameter count, and small scaling-law runs across a few model sizes
- [ ] Custom GPU kernels (MPS Metal and CUDA Triton): why elementwise and normalization ops are memory-bandwidth bound, writing custom fused kernels (RMSNorm, SwiGLU, online softmax) with `torch.mps.compile_shader` (Metal Shading Language with threadgroup reductions on Apple Silicon) and Triton on Colab CUDA, numerical checks, and bandwidth/latency benchmarks against eager PyTorch and `torch.compile`

## 8. Diffusion LLMs (`08_diffusion/`)

Non-autoregressive text generation via masked discrete diffusion:

- [ ] Masked diffusion LLM from scratch ([Sahoo et al., 2024](https://arxiv.org/abs/2406.07524); [Nie et al., 2025](https://arxiv.org/abs/2502.09992)): bidirectional attention without a causal mask, random-ratio forward masking, masked denoising loss (MDLM / LLaDA), reverse iterative unmasking with confidence-based remasking, and speed vs quality against autoregressive decoding

## Portfolio polish

- [ ] README with a short "what this covers" map from each notebook to the real model feature it mirrors
- [ ] One results table comparing the models from the notebooks (params, active params, perplexity, tokens/s, memory)
- [ ] Flagship FrontierLLM run: scale up to ~150M total / ~110M active params (12 layers, width 768, 12 heads, 9 linear + 3 MLA, larger n-gram tables in blocks 1-2) and train on ~1.5B-2B tokens of `HuggingFaceFW/fineweb-edu` (`sample-10BT`) on a Colab A100 (~20-25 CU) for the final demo and post-training
- [ ] Trained weights and a generation demo people can try without training anything
