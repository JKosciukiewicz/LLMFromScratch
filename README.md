# LLM from scratch

Notebooks where we build a small GPT-style language model step by step and explain how each part works. They're written for software engineers with some basic ML knowledge.

| Notebook | What's in it |
|---|---|
| [00 - Word embedding and tokenization](notebooks/00_word_embedding.ipynb) | Turning text into tokens and vectors, and encoding word positions |
| [01 - Attention](notebooks/01_attention.ipynb) | From simple self-attention to causal and multi-head attention |
| [02 - Base LLM inference](notebooks/02_base_llm_eval.ipynb) | Loading the model and generating text with it |
| [03 - Base LLM pretraining](notebooks/03_base_llm_pretraining.ipynb) | Training the model on a slice of Wikipedia |
| [04 - Sampling strategies](notebooks/04_sampling_strategy.ipynb) | Greedy, temperature, top-k, top-p and min-p |
| [05 - Improving attention mechanism efficiency](notebooks/05_improving_attention.ipynb) | KV cache, grouped-query, sliding window, sparse and compressed sparse attention |
| [06 - Improved LLM inference](notebooks/06_improved_llm_eval.ipynb) | Generating text with the improved model: KV cache, fused attention and RoPE |
| [07 - Improved LLM pretraining](notebooks/07_improved_llm_pretraining.ipynb) | Training the improved model on the same slice of Wikipedia |
| [08 - Pretraining on Project Gutenberg books](notebooks/08_gutenberg_pretraining.ipynb) | Training a bigger version on thousands of books, on a Colab L4 GPU |
| [09 - Gutenberg LLM inference](notebooks/09_gutenberg_eval.ipynb) | Next-token guesses and text from the model trained on those books |

Conventions for writing and editing the notebooks are in [AGENTS.md](AGENTS.md). To be taught a topic step by step, ask your coding agent to "explain me" something (the [explain-me skill](.agents/skills/explain-me/SKILL.md)).

## Sources

- Raschka, Sebastian. [*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch). Manning, 2024. ISBN 978-1633437166.
- [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch), the code repository for the book (Apache 2.0).
- [sedthh/gutenberg_english](https://huggingface.co/datasets/sedthh/gutenberg_english), the Project Gutenberg books used to train the model in notebook 08.
- [Project Gutenberg](https://www.gutenberg.org), where those books come from.
- [manu/project_gutenberg](https://huggingface.co/datasets/manu/project_gutenberg), a Project Gutenberg dataset on Hugging Face.

Notebook 00 is based on chapter 2, with extra material on position embeddings, and notebook 01 on chapter 3. The attention figures in notebook 05 are by Sebastian Raschka. They come from the repository's [chapter 4 bonus material](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04) and, for compressed attention, his [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/csa-hca/).
