# TODO

The aim is a portfolio project that shows LLM knowledge up to the current frontier models (Qwen4, DeepSeek V4, Mistral 5 and similar). Ordered roughly in the sequence I'd build them. Each item is one notebook unless noted.

## 1. Modern architecture basics

- [x] RMSNorm, SwiGLU and QK-norm (swap LayerNorm and GELU, compare against the current model)
- [x] Multi-head latent attention (MLA), a follow-up to notebook 06 (notebook 12)

## 2. Frontier architecture

What the latest open models actually ship (Qwen4, DeepSeek V4, Mistral 5). Check the model cards and tech reports before writing each one. Notebooks in this order:

- [x] Mixture of experts (notebook 13): router, top-k routed experts plus a shared expert, load balancing (Qwen4-35B-A3B uses 8 of 256 experts plus one shared, Mistral 5 uses 10 of 512 plus one shared)
- [x] Latent and shortcut MoE (notebook 13): run the routed experts in a smaller latent dimension (Nemotron), and feed the router and routed experts the block input before attention so they run in parallel with it (Mistral 5)
- [x] Linear attention (notebook 14): Gated DeltaNet (Qwen4), then Gated DeltaProduct (Mistral 5), which updates the memory several times per token. Build it up from plain linear attention, the delta rule and gating
- [x] Hybrid stack and memory (notebook 14): mix linear and softmax attention layers (about 3 to 1 in Qwen4, 4 to 1 in Mistral 5 Nano) and plot KV-cache memory against context length for pure softmax, pure linear and the hybrid
- [x] MQA with a sparse indexer (added to notebook 06 as sections 2.1 and 3.3): one KV head for all query heads, and a DeepSeek-style indexer that picks the positions to attend to (check how much notebook 06 already covers first)
- [x] Multi-token prediction (notebook 15): parallel heads (Meta) and sequential modules (DeepSeek-V3), trained on a frozen model, plus speculative decoding with an acceptance rate
- [x] Manifold-constrained hyper-connections (mHC), as in DeepSeek V4 (notebook 16): the stability problem, Sinkhorn-Knopp and the mHC layer. Attaching it to the model comes with the final combined model
- [x] N-gram embeddings (notebook 17): hashed tables, hash heads, the Engram gate and offloading the tables to disk. Attaching the layer to the model comes with the final combined model (per-layer n-gram embedding parameters in Qwen4-35B-A3B)
- [x] Looped LLM (notebook 18): reusing one block across several passes, parameters against FLOPs, input injection and step embeddings, early exit, and per-pass against shared KV cache
- [x] Put it together: one small model with the best of the above, trained and compared against the base model

## 3. Training and evaluation basics

- [x] Training loop done right: LR warmup and cosine decay, gradient accumulation, gradient clipping, mixed precision, `torch.compile` (check what notebooks 03 and 08 already do)
- [x] Evaluation: perplexity on a held-out set plus a small benchmark (the eval notebooks are qualitative so far)
- [x] Tokenizer from scratch (BPE), since notebook 00 uses tiktoken (notebook 05, in `01_foundations/`)

## 4. After pretraining

- [x] Instruction fine-tuning (SFT, notebook 23): chat template, loss masking on the prompt, small dataset
- [x] LoRA and DoRA (notebook 24)
- [ ] QLoRA [skip for now, finish after quantization notebook] 
- [ ] Preference tuning (DPO)
- [ ] Reasoning (GRPO-style training on top of the SFT model)
- [ ] Representation engineering and directional ablation ("abliteration") ([Zou et al., 2023](https://arxiv.org/abs/2310.01405); [Arditi et al., 2024](https://arxiv.org/abs/2406.11717)): finding linear behavior directions in the residual stream via difference-in-means, inference-time activation steering, and permanent directional ablation via weight orthogonalization

## 5. Engineering

- [x] Memory and FLOPs counting, activation checkpointing
- [ ] Parameter deactivation and offloading
- [ ] Quantization: simulate block-scaled 4-bit weights (MXFP4, as in the Mistral 5 experts) and show the memory saving against the quality loss
- [ ] Scaling laws and Chinchilla-optimal sizing ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)): matching parameter count to dataset size (tokens) for a fixed compute budget (~20 tokens per parameter, isoFLOP curves), sizing depth/width/heads for a target parameter count, and small scaling-law runs across a few model sizes

## 6. Diffusion LLMs

Non-autoregressive text generation via masked discrete diffusion:

- [ ] Masked diffusion LLM from scratch ([Sahoo et al., 2024](https://arxiv.org/abs/2406.07524); [Nie et al., 2025](https://arxiv.org/abs/2502.09992)): bidirectional attention without a causal mask, random-ratio forward masking, masked denoising loss (MDLM / LLaDA), reverse iterative unmasking with confidence-based remasking, and speed vs quality against autoregressive decoding

## 7. Portfolio polish

- [ ] README with a short "what this covers" map from each notebook to the real model feature it mirrors
- [ ] One results table comparing the models from the notebooks (params, active params, perplexity, tokens/s, memory)
- [ ] Flagship FrontierLLM run: scale up to ~150M total / ~110M active params (12 layers, width 768, 12 heads, 9 linear + 3 MLA, larger n-gram tables in blocks 1-2) and train on ~1.5B-2B tokens of `HuggingFaceFW/fineweb-edu` (`sample-10BT`) on a Colab A100 (~20-25 CU) for the final demo and post-training
- [ ] Trained weights and a generation demo people can try without training anything
