# LLM from scratch

Notebooks where we build a small GPT-style language model step by step and explain how each part works. They're written for software engineers with some basic ML knowledge.

| Notebook | What's in it |
|---|---|
| [1.1 - Word embedding and tokenization](notebooks/01_foundations/1.01_word_embedding.ipynb) | Turning text into tokens and vectors, and encoding word positions |
| [1.2 - Attention](notebooks/01_foundations/1.02_attention.ipynb) | From simple self-attention to causal and multi-head attention |
| [1.3 - Base LLM inference](notebooks/01_foundations/1.03_base_llm_eval.ipynb) | Loading the model and generating text with it |
| [1.4 - Base LLM pretraining](notebooks/01_foundations/1.04_base_llm_pretraining.ipynb) | Training the model on a slice of Wikipedia |
| [1.5 - Sampling strategies](notebooks/01_foundations/1.05_sampling_strategy.ipynb) | Greedy, temperature, top-k, top-p and min-p |
| [1.6 - Tokenizer from scratch (BPE)](notebooks/01_foundations/1.06_bpe_tokenizer.ipynb) | Byte pair encoding step by step: merging pairs, training on a short story, encoding and decoding, vocabulary size, and a check against `tiktoken` with GPT-2's vocabulary |
| [2.1 - Improving attention mechanism efficiency](notebooks/02_efficiency/2.01_improving_attention.ipynb) | KV cache, grouped-query and multi-query attention, sliding window, sparse attention with a cheap indexer, and compressed sparse attention |
| [2.2 - Improved LLM inference](notebooks/02_efficiency/2.02_improved_llm_eval.ipynb) | Generating text with the improved model: KV cache, fused attention and RoPE |
| [2.3 - Improved LLM pretraining](notebooks/02_efficiency/2.03_improved_llm_pretraining.ipynb) | Training the improved model on the same slice of Wikipedia |
| [2.4 - Pretraining on Project Gutenberg books](notebooks/02_efficiency/2.04_gutenberg_pretraining.ipynb) | Training a bigger version on thousands of books, on a Colab L4 GPU |
| [2.5 - Gutenberg LLM inference](notebooks/02_efficiency/2.05_gutenberg_eval.ipynb) | Next-token guesses and text from the model trained on those books |
| [3.1 - Improving LLM architecture](notebooks/03_frontier_architecture/3.01_improving_architecture.ipynb) | RMSNorm, SwiGLU and QK-norm, the parts recent LLMs changed |
| [3.2 - Multi-head latent attention](notebooks/03_frontier_architecture/3.02_multi_head_latent_attention.ipynb) | Caching a small latent instead of the keys and values, with a memory comparison and decoupled RoPE |
| [3.3 - Mixture of experts](notebooks/03_frontier_architecture/3.03_mixture_of_experts.ipynb) | A router, experts, a shared expert and a load balancing loss, plugged into the transformer block, then a latent version whose routed experts work in a smaller space, and a shortcut block where the router and routed experts read the input before attention |
| [3.4 - Hybrid attention](notebooks/03_frontier_architecture/3.04_hybrid_attention.ipynb) | Linear attention as a fixed-size recurrent state, why the plain version breaks, then the delta rule, gating and Gated DeltaProduct (the Mistral 5 layer) built up step by step, and a hybrid stack of linear and softmax layers with a cache-memory comparison |
| [3.5 - Multi-token prediction](notebooks/03_frontier_architecture/3.05_multi_token_prediction.ipynb) | Extra heads that predict several tokens ahead: independent parallel heads (Meta) and sequential modules (DeepSeek-V3), trained on a frozen model and compared at each offset, then used as the draft model in speculative decoding with an acceptance rate |
| [3.6 - Manifold-constrained hyper-connections](notebooks/03_frontier_architecture/3.06_manifold_constrained_hyper_connections.ipynb) | Why a plain residual stream is stable, how hyper-connections widen it into several streams and lose that stability over depth, and how mHC restores it with doubly stochastic mixing matrices and the Sinkhorn-Knopp algorithm, then the mHC layer |
| [3.7 - N-gram embeddings](notebooks/03_frontier_architecture/3.07_ngram_embeddings.ipynb) | Looking up vectors for short token sequences in hashed tables: table size, collisions and hash heads, the gate from DeepSeek's Engram, parameters against FLOPs, and keeping the tables on disk with a memory-mapped file |
| [3.8 - Looped LLM](notebooks/03_frontier_architecture/3.08_looped_llm.ipynb) | Reusing the same transformer block across several passes: parameters against compute, input injection and step embeddings, early exit, and KV-cache size |
| [3.9 - Frontier LLM pretraining](notebooks/03_frontier_architecture/3.09_frontier_llm_pretraining.ipynb) | Training the combined FrontierLLM (RMSNorm, SwiGLU, QK-norm, hybrid Gated DeltaProduct and MLA, latent MoE, mHC and gated n-gram embeddings) on Project Gutenberg books and English Wikipedia |
| [3.10 - Frontier LLM inference](notebooks/03_frontier_architecture/3.10_frontier_llm_eval.ipynb) | Loading the trained FrontierLLM checkpoint, inspecting next-token probabilities and generating text with the hybrid cache |
| [4.1 - Training loop](notebooks/04_training_and_eval/4.01_training_loop.ipynb) | LR warmup and cosine decay, weight decay groups, gradient accumulation, gradient clipping, mixed precision and `torch.compile` built step by step |
| [4.2 - Evaluation](notebooks/04_training_and_eval/4.02_evaluation.ipynb) | Held-out perplexity, strided sliding-window perplexity, bits per byte, HellaSwag (`acc` and `acc_norm`) and LAMBADA across trained checkpoints |
| [5.1 - Instruction fine-tuning (SFT)](notebooks/05_post_training/5.01_instruction_fine_tuning.ipynb) | Turning pretrained GPT-2 into an instruction-following model: prompt templates, dynamic padding, prompt loss masking with `-100`, fine-tuning and before/after checks |
| [5.2 - LoRA and DoRA](notebooks/05_post_training/5.02_LoRA.ipynb) | Low-rank adaptation (LoRA) and weight-decomposed LoRA (DoRA) from scratch on GPT-2: freezing base weights, adapter training on instructions, zero-overhead merging, and comparison against full SFT |
| [5.3 - Preference tuning (DPO)](notebooks/05_post_training/5.03_preference_tuning_dpo.ipynb) | Direct Preference Optimization from scratch on GPT-2 SFT: preference batching, response-masked log-probabilities, DPO loss, cached reference log-probs, likelihood displacement, and comparisons with DPO + NLL and SimPO |
| [6.1 - Evaluating reasoning models and math verifiers](notebooks/06_reasoning/6.01_reasoning_evaluation.ipynb) | Comparing `Qwen3-0.6B-Base` and `Qwen3-0.6B` on `MATH-500` with a symbolic math verifier built from scratch: nested `\boxed{...}` extraction, LaTeX normalization, and SymPy equivalence checking |
| [7.1 - Memory, FLOPs and activation checkpointing](notebooks/07_engineering/7.01_memory_and_flops.ipynb) | Breaking down training memory (weights, gradients, optimizer states and saved activations), counting forward and backward FLOPs against PyTorch's profiler, and trading compute for memory with activation checkpointing |

Conventions for writing and editing the notebooks are in [AGENTS.md](AGENTS.md). To be taught a topic step by step, ask your coding agent to "explain me" something (the [explain-me skill](.agents/skills/explain-me/SKILL.md)).

## Frontier model architecture

The combined model in [model/frontier_llm.py](model/frontier_llm.py) and [notebook 3.9](notebooks/03_frontier_architecture/3.09_frontier_llm_pretraining.ipynb):

<img src="notebooks/images/frontier_llm.png" alt="FrontierLLM architecture diagram" width="600">

## Sources

- Raschka, Sebastian. [*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch). Manning, 2024. ISBN 978-1633437166.
- [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch), the code repository for the book (Apache 2.0).
- Shazeer, Noam. [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202). 2020. The SwiGLU feed forward block in notebook 3.1.
- Raschka, Sebastian. [MLA chapter of LLMs-from-scratch](https://sebastianraschka.com/llms-from-scratch/ch04/05_mla/), the explanation and KV-cache figure in notebook 3.2.
- [Multi-head Latent Attention](https://planetbanatt.net/articles/mla.html), an article on planetbanatt.net with small experiments, used for the text and numbers in notebook 3.2. Its KV-cache figure comes from NVIDIA's blog post [Mastering LLM Techniques: Inference Optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/).
- Hugging Face. [Mixture of Experts Explained](https://huggingface.co/blog/moe), the explanation and figures in notebook 3.3. The figures come from the Outrageously Large Neural Networks, GShard, Switch Transformers and ST-MoE papers.
- Fedus, Zoph and Shazeer. [*Switch Transformers*](https://arxiv.org/abs/2101.03961). 2021. The load balancing loss in notebook 3.3.
- Dai et al. [*DeepSeekMoE*](https://arxiv.org/abs/2401.06066). 2024. The shared expert in notebook 3.3.
- Shazeer, Noam. [*Fast Transformer Decoding: One Write-Head Is All You Need*](https://arxiv.org/abs/1911.02150). 2019. Multi-query attention in notebook 2.1.
- DeepSeek-AI. [*DeepSeek-V3.2*](https://arxiv.org/abs/2512.02556). 2025. The lightning indexer in notebook 2.1.
- Katharopoulos, Vyas, Pappas and Fleuret. [*Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*](https://arxiv.org/abs/2006.16236). 2020. The recurrent form of linear attention in notebook 3.4.
- Schlag, Irie and Schmidhuber. [*Linear Transformers Are Secretly Fast Weight Programmers*](https://arxiv.org/abs/2102.11174). 2021. The delta rule update in notebook 3.4.
- Yang, Wang, Zhang, Shen and Kim. [*Parallelizing Linear Transformers with the Delta Rule over Sequence Length*](https://arxiv.org/abs/2406.06484). 2024. The DeltaNet layer in notebook 3.4.
- Raschka, Sebastian. [Mistral 5 Architecture Notes](https://sebastianraschka.com/blog/2026/mistral-5-architecture-notes.html). 2026. The shortcut MoE wiring in notebook 3.3, and the Gated DeltaProduct figure, layer description and layer counts in notebook 3.4. His [Gated DeltaNet page](https://sebastianraschka.com/llms-from-scratch/ch04/08_deltanet/) is the source of the cache-memory figure in notebook 3.4.
- Yang, Kautz and Hatamizadeh. [*Gated Delta Networks: Improving Mamba2 with Delta Rule*](https://arxiv.org/abs/2412.06464). 2025. The gate in notebook 3.4.
- Siems et al. [*DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products*](https://arxiv.org/abs/2502.10297). 2025. The multi-step update in notebook 3.4.
- Qwen. [*Qwen3-Next: Towards Ultimate Training & Inference Efficiency*](https://www.alibabacloud.com/blog/602580). 2025. The 3 to 1 layer mix in notebook 3.4.
- Gloeckle et al. [*Better & Faster Large Language Models via Multi-token Prediction*](https://arxiv.org/abs/2404.19737). 2024. The parallel heads in notebook 3.5.
- DeepSeek-AI. [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). 2024. The sequential MTP modules and the loss in notebook 3.5.
- Leviathan, Kalman and Matias. [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192). 2022. The draft and verify scheme in notebook 3.5.
- Zhu et al. [*Hyper-Connections*](https://arxiv.org/abs/2409.19606). 2024. The multi-stream residual in notebook 3.6.
- Xie et al. [*mHC: Manifold-Constrained Hyper-Connections*](https://arxiv.org/abs/2512.24880). 2025. The doubly stochastic constraint, the Sinkhorn-Knopp projection and the gain measure in notebook 3.6, and two of its figures.
- He et al. [*Identity Mappings in Deep Residual Networks*](https://arxiv.org/abs/1603.05027). 2016. The identity mapping property in notebook 3.6.
- Cheng et al. [*Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models*](https://arxiv.org/abs/2601.07372). 2026 (CC BY 4.0). The hashed n-gram tables, the gate and the offloading idea in notebook 3.7, and its three figures.
- Qwen Team. [*On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability*](https://arxiv.org/abs/2608.30320). 2026. The n-gram layer placement and table size quoted in notebook 3.7.
- Dehghani et al. [*Universal Transformers*](https://arxiv.org/abs/1807.03819). 2018. Weight sharing across depth and step embeddings in notebook 3.8.
- Geiping et al. [*Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*](https://arxiv.org/abs/2502.05171). 2025. Input injection, early exit, shared KV caching (Huginn) and Figure 2 in notebook 3.8.
- Zhu et al. [*Scaling Latent Reasoning via Looped Language Models*](https://arxiv.org/abs/2510.25741). 2025. Ouro's adaptive exit gate, real-world notes and Figure 1 in notebook 3.8.
- Mistral. [Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview), `gdp.py` (Apache 2.0). How the layer produces its gates and where the norm sits in notebook 3.4.
- Liu et al. [*MoLAE: Mixture of Latent Experts for Parameter-Efficient Language Models*](https://arxiv.org/abs/2503.23100). 2025. The latent MoE figure in notebook 3.3.
- NVIDIA. [*Nemotron 3 Super*](https://arxiv.org/abs/2604.12374). 2026. The explanation of latent MoE in notebook 3.3.
- [sedthh/gutenberg_english](https://huggingface.co/datasets/sedthh/gutenberg_english), the Project Gutenberg books used to train the model in notebook 2.4.
- [Project Gutenberg](https://www.gutenberg.org), where those books come from.
- [manu/project_gutenberg](https://huggingface.co/datasets/manu/project_gutenberg), a Project Gutenberg dataset on Hugging Face.
- [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), the English Wikipedia dataset used in notebooks 1.4, 2.3 and 3.9.
- Goyal et al. [*Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour*](https://arxiv.org/abs/1706.02677). 2017. Linear learning rate warmup in notebook 4.1.
- Liu et al. [*On the Variance of the Adaptive Learning Rate and Beyond*](https://arxiv.org/abs/1908.03265). 2019. Early Adam variance and warmup justification in notebook 4.1.
- Loshchilov and Hutter. [*SGDR: Stochastic Gradient Descent with Warm Restarts*](https://arxiv.org/abs/1608.03983). 2016. Cosine learning rate decay in notebook 4.1.
- Loshchilov and Hutter. [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101). 2017. AdamW and decoupled weight decay in notebook 4.1.
- McCandlish et al. [*An Empirical Model of Large-Batch Training*](https://arxiv.org/abs/1812.06162). 2018. Critical batch size and gradient accumulation motivation in notebook 4.1.
- Pascanu, Mikolov and Bengio. [*On the Difficulty of Training Recurrent Neural Networks*](https://arxiv.org/abs/1211.5063). 2013. Global gradient norm clipping in notebook 4.1.
- Zhang et al. [*Why Gradient Clipping Accelerates Training: A Theoretical Justification for Adaptivity*](https://arxiv.org/abs/1905.11881). 2019. Relaxed smoothness and why clipping speeds up training in notebook 4.1.
- Micikevicius et al. [*Mixed Precision Training*](https://arxiv.org/abs/1710.03740). 2017. FP16 training, FP32 master weights and loss scaling in notebook 4.1.
- Kalamkar et al. [*A Study of BFLOAT16 for Deep Learning Training*](https://arxiv.org/abs/1905.12322). 2019. Why `bfloat16` avoids loss scaling in notebook 4.1.
- Ansel et al. [*PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*](https://doi.org/10.1145/3620665.3640366). ASPLOS 2024. TorchDynamo and TorchInductor behind `torch.compile` in notebook 4.1.
- Press, Smith and Lewis. [*Shortformer: Better Language Modeling using Shorter Inputs*](https://arxiv.org/abs/2012.15832). ACL 2021. Sliding-window perplexity evaluation in notebook 4.2.
- Gao et al. [*The Pile: An 800GB Dataset of Diverse Text for Language Modeling*](https://arxiv.org/abs/2101.00027). 2020. Bits per byte (BPB) metric in notebook 4.2.
- Zellers et al. [*HellaSwag: Can a Machine Really Finish Your Sentence?*](https://arxiv.org/abs/1905.07830). ACL 2019. Commonsense completion benchmark in notebook 4.2.
- Biderman et al. [*Lessons from the Trenches on Reproducible Evaluation of Language Models*](https://arxiv.org/abs/2405.14782). 2024. Log-likelihood multiple-choice scoring and length normalization (`acc` vs `acc_norm`) in notebook 4.2.
- Paperno et al. [*The LAMBADA dataset: Word prediction requiring a broad discourse context*](https://arxiv.org/abs/1606.06031). ACL 2016. Broad-context final-word prediction benchmark in notebook 4.2.
- Sennrich, Haddow and Birch. [*Neural Machine Translation of Rare Words with Subword Units*](https://arxiv.org/abs/1508.07909). ACL 2016. Byte pair encoding in notebook 1.6.
- Radford et al. [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). 2019. Byte-level BPE in notebook 1.6.
- [openai/tiktoken](https://github.com/openai/tiktoken) (MIT). The GPT-2 split pattern and vocabulary in notebook 1.6.
- Raschka, Sebastian. [Chapter 7 of LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ch07.ipynb). Instruction dataset, Alpaca prompt template and custom collate function in notebook 5.1.
- Liu, Liyuan. [Supervised Fine Tuning From Scratch](https://liyuan24.github.io/writings/supervised_fine_tuning.html). Pretraining vs SFT, ChatML templates and assistant-only loss masking in notebook 5.1.
- Wei et al. [*Finetuned Language Models Are Zero-Shot Learners*](https://arxiv.org/abs/2109.01652). 2021. Instruction tuning (FLAN) in notebook 5.1.
- Ouyang et al. [*Training language models to follow instructions with human feedback*](https://arxiv.org/abs/2203.02155). 2022. Supervised fine-tuning stage of InstructGPT in notebook 5.1.
- Shi et al. [*Instruction Tuning With Loss Over Instructions*](https://arxiv.org/abs/2405.14394). NeurIPS 2024. When masking prompt loss helps vs hurts in notebook 5.1.
- Aghajanyan, Zettlemoyer and Gupta. [*Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*](https://arxiv.org/abs/2012.13255). ACL 2021. Low-intrinsic-dimension motivation for LoRA in notebook 5.2.
- Hu et al. [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685). ICLR 2022. Low-rank adapter formulation, initialization, scaling and weight merging in notebook 5.2.
- Biderman et al. [*LoRA Learns Less and Forgets Less*](https://arxiv.org/abs/2405.09673). TMLR 2024. Target layers and trade-offs between LoRA and full fine-tuning in notebook 5.2.
- Liu et al. [*DoRA: Weight-Decomposed Low-Rank Adaptation*](https://arxiv.org/abs/2402.09353). ICML 2024. Magnitude-direction decomposition and `LinearWithDoRA` in notebook 5.2.
- Raschka, Sebastian. [Parameter-Efficient LLM Finetuning With Low-Rank Adaptation](https://sebastianraschka.com/blog/2023/llm-finetuning-lora.html), [LoRA vs. Full Finetuning FAQ](https://sebastianraschka.com/faq/docs/lora-vs-full-finetuning.html) and [Implementing LoRA and DoRA from Scratch](https://magazine.sebastianraschka.com/p/lora-and-dora-from-scratch). Code structure, practical tuning tips and DoRA implementation in notebook 5.2.
- Kaplan et al. [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361). 2020. Non-embedding parameter counting (`12 L d^2`) in notebook 7.1.
- Rajbhandari et al. [*ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*](https://arxiv.org/abs/1910.02054). 2020. Static AdamW memory breakdown in notebook 7.1.
- Korthikanti et al. [*Reducing Activation Recomputation in Large Transformer Models*](https://arxiv.org/abs/2205.05198). 2022. Transformer activation memory analysis in notebook 7.1.
- Hoffmann et al. [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556). 2022. Appendix F transformer FLOPs derivation (`2N` and `6N` rules) in notebook 7.1.
- Chowdhery et al. [*PaLM: Scaling Language Modeling with Pathways*](https://arxiv.org/abs/2204.02311). 2022. Model FLOPs Utilization (MFU) in notebook 7.1.
- Chen et al. [*Training Deep Nets with Sublinear Memory Cost*](https://arxiv.org/abs/1604.06174). 2016. Activation checkpointing in notebook 7.1.
- Rafailov et al. [*Direct Preference Optimization: Your Language Model is Secretly a Reward Model*](https://arxiv.org/abs/2305.18290). NeurIPS 2023. DPO derivation, loss function and Figure 1 in notebook 5.3.
- Raschka, Sebastian. [Chapter 7 DPO bonus material of LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07/04_preference-tuning-with-dpo). Preference dataset (`instruction-data-with-preference.json`) and annotated DPO figures in notebook 5.3.
- Raschka, Sebastian. [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch) (*Build a Reasoning Model (From Scratch)*, Manning). Math verifier pipeline, `Qwen3-0.6B` evaluation setup, and chapter structure in notebook 6.1.
- Hendrycks et al. [*Measuring Mathematical Problem Solving With the MATH Dataset*](https://arxiv.org/abs/2103.03874). NeurIPS 2021, and Lightman et al. [*Let's Verify Step by Step*](https://arxiv.org/abs/2305.20050). ICLR 2024 (`HuggingFaceH4/MATH-500` test set in notebook 6.1).

Notebook 1.1 is based on chapter 2, with extra material on position embeddings, and notebook 1.2 on chapter 3. The attention figures in notebooks 2.1 and 3.4, the Gated DeltaProduct and cache-memory figures in notebook 3.4 and the KV-cache memory figure in notebook 3.2 are by Sebastian Raschka. They come from the repository's [chapter 4 bonus material](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04) and, for compressed attention, his [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/csa-hca/). The figures in notebook 3.3 are from the Hugging Face blog post [Mixture of Experts Explained](https://huggingface.co/blog/moe), which takes them from the papers named above. The latent MoE figure in notebook 3.3 is from the MoLAE paper. The figures in notebook 3.5 are from the multi-token prediction paper (Gloeckle et al.), the DeepSeek-V3 report and the speculative decoding paper (Leviathan et al.), all named above. The figures in notebook 3.6 are from the mHC paper (Xie et al.). The figures in notebook 3.7 are from the Engram paper (Cheng et al.). The figures in notebook 3.8 are from the Huginn paper (Geiping et al.) and the Ouro paper (Zhu et al.). The LoRA and annotated DoRA figures in notebook 5.2 are by Sebastian Raschka (from his *LLMs-from-scratch* Appendix E FAQ and *Implementing LoRA and DoRA from Scratch*, annotating Liu et al.). The RLHF vs DPO figure in notebook 5.3 is Figure 1 from Rafailov et al. (2023), and the alignment pipeline and annotated DPO loss figures are by Sebastian Raschka (from his *LLMs-from-scratch* chapter 7 DPO bonus material).
