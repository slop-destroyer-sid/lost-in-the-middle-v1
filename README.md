# Lost in the Middle — Build Project (V1)

I built this project to test a simple question: **does it matter where the useful document appears in an LLM's context?**

The idea comes from [*Lost in the Middle: How Language Models Use Long Contexts*](https://doi.org/10.1162/tacl_a_00638) by Liu et al. (2024). This is a small, independent experiment inspired by that paper — it is not an exact reproduction of the original study.

## What I tested

I made a synthetic question-answering dataset with 10 questions. Each question has 30 documents, with one document containing the answer. I moved that document to five positions and ran the same question at each position.

| Setting | V1 setup |
|---|---|
| Model | `qwen3.5:4b` |
| Runs | Local inference with Ollama |
| Questions | 10 |
| Documents per question | 30 |
| Relevant-document positions | 1, 8, 15, 23, 30 |
| Total trials | 50 |
| Context setting | 4,096 tokens |
| Temperature | 0 |

The document's position changes between trials. The question and document set stay the same, and the distractors keep their relative order.

## What happened

The model got **50 out of 50 answers correct**. Each of the five positions had 10/10 correct answers.

| Relevant document position | Correct | Accuracy |
|---:|---:|---:|
| 1 | 10/10 | 100% |
| 8 | 10/10 | 100% |
| 15 | 10/10 | 100% |
| 23 | 10/10 | 100% |
| 30 | 10/10 | 100% |

So, I did not reproduce the position effect in this first version. That does **not** show that position never matters. It means this particular test was too easy to reveal a difference.

The two graphs are in [`results/`](results/):

- [`accuracy_by_position.png`](results/accuracy_by_position.png)
- [`response_time_by_position.png`](results/response_time_by_position.png)

Response time is included as a descriptive measurement only. I did not design this experiment to test latency differences.

## What I would change for V2

There are some clear weaknesses in V1:

- The useful document has a descriptive ID (for example, one containing `FINAL`), while distractors use IDs containing `DIST`. Those labels could give the model a clue.
- The useful document starts at position 30 in every source question, before I move it for each trial.
- The original prompt mentions final reports and tells the model to distinguish them from drafts and outdated records.
- The contexts are short: the prompts used about 1,900 tokens on average.
- There are only 10 questions, and each question-position combination was run once.

Because of this, the 50/50 result should be treated as a **V1 pilot result**, not proof that the model is unaffected by document position.

For V2, I plan to use neutral document labels, remove wording that hints at the relevant document, add stronger distractors, increase context length and use more questions. I have included a neutral-ID copy of the current dataset as a starting point, but it has **not** been run yet and does not fix all the issues above.

## Run the project

The scripts use Python's standard library plus Matplotlib for the graphs. The model runs locally through Ollama.

### 1. Set up Python

These commands are for Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Set up Ollama

Install Ollama, then run:

```powershell
ollama pull qwen3.5:4b
ollama serve
```

In another PowerShell window, activate the virtual environment and check the connection:

```powershell
.\.venv\Scripts\Activate.ps1
python src/check_ollama.py --model qwen3.5:4b
```

### 3. Run a new experiment

The runner refuses to overwrite an existing results file unless `--overwrite` is passed. Use a new filename for each run:

```powershell
python src/run_experiment.py `
  --dataset data/questions.json `
  --output results/raw_results_new.json `
  --model qwen3.5:4b `
  --context-size 4096 `
  --temperature 0 `
  --prompt-profile baseline
```

Evaluate the new run:

```powershell
python src/evaluate.py `
  --input results/raw_results_new.json `
  --output results/evaluation_new.csv `
  --summary-output results/position_summary_new.csv
```

Make the graphs:

```powershell
python src/plot_results.py `
  --input results/evaluation_new.csv `
  --output-dir results/figures_new
```

To run the existing V1 dataset with neutral IDs, change the dataset path to `data/questions_neutral_ids.json` and use `--prompt-profile neutral`. Save those results under a different filename. Do not mix them with the original V1 run.

### 4. Run the tests

```powershell
python -m unittest discover -s tests -v
```

## Project files

```text
lost-in-the-middle/
├── data/       # Synthetic question and document datasets
├── src/        # Experiment, evaluation and plotting scripts
├── tests/      # Unit tests
├── results/    # Original V1 outputs and generated graphs
├── paper/      # Short report on the V1 experiment
└── archive/    # Results from an earlier iteration
```

The original V1 dataset and raw model responses are kept in the repository. The evaluation CSV and graphs were regenerated from those raw responses. No new model run was performed while preparing this repository.

## Reference

Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). *Lost in the Middle: How Language Models Use Long Contexts*. Transactions of the Association for Computational Linguistics, 12, 157–173. [https://doi.org/10.1162/tacl_a_00638](https://doi.org/10.1162/tacl_a_00638)

## License

No license has been added yet. The repository is public for viewing, but reuse and redistribution are not granted by a software licence.
