# Next-Token vs. Multi-Token Prediction on WikiText-2

This Phase 1 course project compares two ways to fine-tune GPT-2 on WikiText-2. The research question is whether training a second prediction head helps the model predict the next token under the same training budget.

[Open the Phase 1 notebook in Colab](https://colab.research.google.com/drive/1bxNncLRiNUUSLNCgb69at0XHKMatMFnd?usp=sharing) · [Read the draft paper](paper/MTP_Phase1.pdf)

## Models

- **Base NTP** uses GPT-2’s pretrained language-model head to predict the next token. Its training loss is L₁.
- **Standard MTP** adds a randomly initialized linear head that predicts the token two positions ahead from the same hidden state. Its training loss is L₁ + 0.5 × L₂.
- For example, given **“The cat”** in **“The cat sat on”**, the main head targets **“sat”** and the second head targets **“on”**. Both models use the main head for evaluation.

## Phase 1 results

The initial comparison used 300 optimizer steps, 128-token blocks, a microbatch of 4, 4 gradient accumulation steps, and an AdamW learning rate of 0.00005.

| Model | Test loss ↓ | Test perplexity ↓ | Test top-1 accuracy ↑ |
|---|---:|---:|---:|
| Base NTP | 3.4260 | 30.75 | 38.80% |
| Standard MTP | 3.5302 | 34.13 | 37.77% |

Base NTP led by 1.03 percentage points in test accuracy in this run. It also had lower validation perplexity across all seven matched settings. At 600 steps, validation perplexity reached 29.84 for NTP and 31.67 for MTP. These comparisons use one training seed.

## Results files

| File | Contents |
|---|---|
| [Initial comparison](results/initial_comparison.csv) | Validation and test metrics, training time, and peak GPU memory for the initial two runs |
| [Paired comparison](results/ntp_vs_mtp.csv) | NTP and MTP results side by side for seven matched settings |
| [All runs](results/all_runs.csv) | Fifteen individual experiment records, including the extra MTP run with second-head weight 0.25 |

The CSVs were recovered from saved notebook outputs and the exported ranking table. Accuracy in the CSVs is a fraction. Multiply by 100 to express it as a percentage.

## Running the notebook

1. Open the Colab notebook above and select a GPU runtime. The original experiments used an NVIDIA Tesla T4.
2. Run the setup and data cells to load GPT-2 and prepare the official WikiText-2 train, validation, and test splits.
3. Run the model and correctness-check cells. They check the token offsets, masking at block boundaries, and gradient flow through the weighted loss.
4. To reproduce the experiments, run the training and evaluation cells in order. The final experiment cell pairs NTP and MTP runs and exports the comparison. To inspect existing results, open the CSV links above.

## Proposed Phase 2 improvement

Gradually decrease the second-head loss weight from 0.5 to 0 over training while keeping the main-head weight at 1. Compare this schedule with Standard MTP and a fixed weight of 0.25 to test whether the timing of the auxiliary supervision affects next-token accuracy.
