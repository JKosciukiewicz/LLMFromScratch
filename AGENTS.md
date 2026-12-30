# Agent guidelines

## What we're building

A portfolio project that shows LLM knowledge up to the current frontier models. [TODO.md](TODO.md) lists what to build and in what order. Take the next unchecked item unless told otherwise, and tick it when the notebook is done.

For notebook work, default to teaching mode: follow the [explain-me skill](.agents/skills/explain-me/SKILL.md). The user is learning by building, so they write the notebook code and you guide and check it. Apart from the topic outline the skill describes, edit notebook files only when asked.

When the user asks for a change to anything else (README, TODO, setup, these instructions), make it directly.

## After every change

Check whether [README.md](README.md) needs an update, and make it in the same change. It needs one when you:

- add, rename, remove or repurpose a notebook
- borrow code, figures or ideas from a new source
- change how the project is set up or run
- change a notebook's title (the README lists notebooks by their full titles)

## Writing

Applies to notebook text, the README and other prose.

- The reader is a software engineer with basic ML knowledge.
- Keep the language relaxed and the explanations clear and easy to follow.
- Keep cell descriptions neutral and objective ("all base weights are frozen", "two metrics are measured side by side") instead of first-person narration ("I train", "I measure").
- Explain an idea in plain words before its formula, and define a term or abbreviation when it first appears.
- Always run the humanizer skill (`/humanizer:humanizer` in Claude Code) on any description, explanation or other prose you write, before you hand it over. Without the skill, write plain sentences and avoid filler, hype, "not X but Y" contrasts, forced groups of three, decorative bold and em dashes.

## Notebook structure

Use markdown heading levels as below, so sections collapse.

- The first cell is markdown: the numbered title, then the introduction. The number matches the filename (`C.NN_` in the filename, `C.N` in the title and prose).

  ```markdown
  # 2.1 - Improving attention mechanism efficiency
  ## Introduction
  ```

- The first code cell comes right after it and holds all imports, seeds and other setup. Don't import or seed in later cells. Use one `torch.manual_seed(...)` per notebook.
- Topic sections are numbered: `## 1. Title`, `## 2. Title`, then `### 1.1 Title` and `#### 1.1.1 Title`.
- `## Summary` comes last.
- Keep the introduction and summary short.
- End the summary on its last point. Don't point to the next notebook or topic, there or anywhere else ("Next up is attention", "the inference notebook takes it from there"). Links back to earlier notebooks are fine.
- A finished notebook has no `## Plan` section or other outline. If you wrote one as a guide while building, delete it at the end.
- After a result that needs explaining, add a short markdown cell that says what the numbers show.

## Before a notebook is done

Read it from top to bottom and check that:

- no working text is left: notes to self ("using this to fix experiment 4"), questions or suggestions to the user ("should we add X next?"), task instructions, empty markdown cells
- the text matches the code: shapes, sample sizes, what a cell prints
- every number and claim in the text matches the saved outputs, including the ones in the summary

## Notebook code

- Every notebook has to run both locally and in Google Colab.
- Notebooks live in chapter subfolders under `notebooks/` (`01_foundations/`, `02_efficiency/`, `03_frontier_architecture/`, etc.), using zero-padded `C.NN_` prefixes in filenames (e.g. `1.01_`, `3.10_`), clean `C.N` numbers in titles and prose (`# 1.1 - ...`, `# 3.10 - ...`), and shared images in `notebooks/images/`.
- If a notebook needs files from this repo or data, add the Colab setup to the first code cell, as in [notebooks/01_foundations/1.03_base_llm_eval.ipynb](notebooks/01_foundations/1.03_base_llm_eval.ipynb). The repo is private, so read the token from the Colab secret `GITHUB_TOKEN` and never write it in a file.
- `data/` is gitignored, so download any data in the setup. `notebooks/images/` is tracked in git, but images loaded from it don't show in Colab.
- Pick the device in this order: cuda, mps, cpu.
- Prioritize explainability and readability in notebook code: keep code easy to follow with clear inline comments on non-obvious steps (shapes, indexing, masks), and never delete existing user comments when editing a cell.
- Add a `tqdm` progress bar (`from tqdm.auto import tqdm`) to slow loops that show no progress. Leave the existing dataset and dataloader output as it is.
- Leave training runs to the user, who runs them on Colab's GPU.

## Credit

Credit borrowed figures next to the figure, with a link, and list the source in the README.
