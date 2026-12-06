# GPT-2 Next-Token and Multi-Token Prediction

This project studies next-token prediction (NTP) and multi-token prediction (MTP) by fine-tuning GPT-2 on WikiText-2. Phase 1 implements and evaluates Standard MTP and proposes an improvement. Phase 2 implements and evaluates that improvement. A separate bonus experiment measures how KV caching affects GPT-2 inference.

## Phase 1 — Standard MTP implementation

Phase 1 compares a Base NTP model with a Standard MTP model. Both use the pretrained GPT-2 backbone. Standard MTP adds a future-token head that predicts the token two positions ahead (+2), alongside the main next-token head (+1).

Let $L_1$ denote the cross-entropy loss for the next token and $L_2$ the loss for the token two positions ahead. The objectives are:

$$
\mathcal{L}_{\mathrm{NTP}} = L_1,
\qquad
\mathcal{L}_{\mathrm{MTP}} = L_1 + 0.5L_2.
$$

The notebook includes a fixed-split WikiText-2 data pipeline, shifted-target and masking logic, implementation checks for target alignment and gradient flow, full-split evaluation, a three-seed comparison, and a configuration sweep. The Phase 1 paper documents the setup and proposes the Phase 2 improvement.

## Phase 2 — Learned auxiliary-loss weight

Phase 2 evaluates three models: Base NTP, Standard MTP, and Improved MTP. Improved MTP learns a scalar $s$ that controls the weight on the +2 loss:

$$
\mathcal{L}_{\mathrm{Improved}} = L_1 + e^{-s}L_2 + s.
$$

The learned weight $e^{-s}$ is positive. The regularizing term $+s$ discourages the model from reducing the auxiliary weight to zero and ignoring the +2 task. For a fixed $L_2$, the stationary point with respect to $s$ satisfies:

$$
e^{-s^*} = \frac{1}{L_2}.
$$

The scalar starts at $s=\ln 2$, so the initial auxiliary weight is $0.5$, matching Standard MTP. It uses a separate AdamW parameter group with learning rate `0.05` and no weight decay; the backbone and heads use the standard settings.

Two ablations test the method: **A** fixes the auxiliary weight at the mean final weight learned by Improved MTP, and **B** removes the $+s$ regularizer. The notebook also includes a qualitative greedy-generation demonstration using the main head.

## Bonus — KV-cache reuse for GPT-2 inference

The [bonus notebook](bonus-kv-cache.ipynb) compares two greedy decoding methods on the same fine-tuned Base NTP checkpoint (seed 417, step 600). The baseline recomputes the full context at each step. The KV-cached decoder processes the prompt once, then feeds one new token at a time while reusing the saved attention keys and values. Both methods use the original GPT-2 output head and keep the model weights fixed. [GPT-2 cache documentation](https://huggingface.co/docs/transformers/en/model_doc/gpt2)

The saved run uses one NVIDIA Tesla T4 on Kaggle with FP32 inference. Both methods generate 32 tokens per prompt with the same tokenizer, greedy rule, and stopping policy. Each input length uses three prompts and five timed repeats per prompt, for 15 trials per method. Reported latency is the median, throughput is total generated tokens divided by total timed seconds, and GPU memory is peak PyTorch-allocated memory.

| Prompt tokens | Median latency, uncached → cached (ms) | Speedup | Throughput, uncached → cached (tokens/s) | Peak GPU memory, uncached → cached (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 231.25 → 226.13 | 1.02× | 136.74 → 141.63 | 488.58 → 488.91 |
| 48 | 232.81 → 227.55 | 1.02× | 136.44 → 139.18 | 490.73 → 491.69 |
| 96 | 261.48 → 226.62 | 1.15× | 122.49 → 140.78 | 496.02 → 500.91 |

All nine prompts produced identical generated token IDs. At 96 prompt tokens, KV caching cut median latency by 13.3% and increased peak allocated GPU memory by 4.89 MiB.

## Shared training data and configuration

- **Model:** `openai-community/gpt2` (pretrained 124M-parameter GPT-2) and its tokenizer.
- **Dataset:** raw WikiText-2 with the official train, validation, and test splits.
- **Blocks:** 128 tokens; empty entries are filtered, and split token streams are packed into fixed-length blocks.
- **Batching:** 4 sequences per microbatch and 4 gradient-accumulation steps (2,048 input tokens per optimizer update).
- **Training:** AdamW, learning rate `5e-5`, weight decay `0.01`, and a 600-step training budget per run. Dynamic loss scaling can skip a step if gradients overflow.
- **Seeds:** 417, 418, and 419.
- **Training precision:** FP16 autocasting with gradient scaling.
- **Compute environment:** Kaggle with an NVIDIA Tesla T4 GPU. The notebooks print Python and library versions; the recorded runtime used Python 3.13.16 and PyTorch 2.11.0+cu130.

The notebooks evaluate all validation and test blocks, select checkpoints using validation loss, and score the test split after selection. Training-time measurement excludes evaluation.

## Running the notebooks

1. Open the notebook for the phase you want to run in Kaggle and enable a GPU accelerator.
2. Run the cells in order. The setup cells install or import the required packages, including PyTorch, Hugging Face Transformers, and Datasets.
3. Phase 2 can reuse Phase 1 output artifacts if they are attached as a Kaggle input. If they are unavailable, Phase 2 trains the Base NTP and Standard MTP runs as part of that notebook session.

The notebooks write generated artifacts under `/kaggle/working/phase1_outputs` and `/kaggle/working/phase2_outputs`. Phase 1 artifacts include configurations, logs, checkpoints, evaluation outputs, and sweep data. Phase 2 stores the new model runs and comparison outputs in its output folder; the Base NTP and Standard MTP artifacts are read from or written to `phase1_outputs`.

### Running the bonus benchmark

1. Open `bonus-kv-cache.ipynb` in Kaggle and select a T4 accelerator.
2. Attach the saved project run that contains `phase1_outputs/ntp_seed417/best.pt`. If needed, set `CHECKPOINT_PATH` to the attached file and set `ALLOW_PRETRAINED_FALLBACK = False` to require the fine-tuned checkpoint.
3. Run all cells. The notebook writes the benchmark summary (`summary.csv`), per-trial measurements (`trials.csv`), token comparisons (`correctness.json`), and run metadata (`metadata.json`) to `/kaggle/working/bonus_kv_results`.

## Project files

- [Phase 1 notebook](Phase%201.ipynb) — Standard MTP implementation and experiments.
- [Phase 1 paper](MTP_Phase1.pdf) — Phase 1 methodology, results, and proposed improvement.
- [Phase 2 notebook](Phase%202.ipynb) — Learned auxiliary weighting, comparisons, and ablations.
- [Final paper](MTP_Final_Paper.pdf) — Final project report.
- [KV-cache bonus notebook](bonus-kv-cache.ipynb) — Inference code, output equivalence check, generation demo, and saved Tesla T4 benchmark.
- [Phase 1 per-seed results](per_seed_results-selected-columns.csv) — Selected metrics for Base NTP and Standard MTP.
- [Ranked sweep results](sweep_ranked-selected-columns.csv) — Validation results for the seven matched settings.
- [Sweep configurations](sweep_results-selected-columns.csv) — Configuration columns for all 15 sweep runs.

## Code and data provenance

The notebooks implement the data packing, MTP heads and losses, uncertainty-weighted objective, correctness checks, training and evaluation loops, and result analysis. The GPT-2 initialization and tokenizer come from Hugging Face. WikiText-2 is loaded through Hugging Face Datasets. The KV-cache benchmark uses the project's fine-tuned Base NTP checkpoint.

Project repository: [GPT2-NTP-vs-MTP](https://github.com/NourElb2004/GPT2-NTP-vs-MTP)
