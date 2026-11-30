# GPT-2 Next-Token and Multi-Token Prediction

This project studies next-token prediction (NTP) and multi-token prediction (MTP) by fine-tuning GPT-2 on WikiText-2. It is organized into two phases: Phase 1 implements and evaluates standard MTP and proposes an improvement; Phase 2 implements and evaluates that improvement.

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

Two ablations test the method: **A** fixes the auxiliary weight at the mean final weight learned by Improved MTP, and **B** removes the $+s$ regularizer. The notebook also includes a greedy-generation demonstration using the main head. This is a qualitative example, not a benchmark of generation quality or inference speed.

## Shared data and configuration

- **Model:** `openai-community/gpt2` (pretrained 124M-parameter GPT-2) and its tokenizer.
- **Dataset:** raw WikiText-2 with the official train, validation, and test splits.
- **Blocks:** 128 tokens; empty entries are filtered, and split token streams are packed into fixed-length blocks.
- **Batching:** 4 sequences per microbatch and 4 gradient-accumulation steps (2,048 input tokens per optimizer update).
- **Training:** AdamW, learning rate `5e-5`, weight decay `0.01`, and a 600-step training budget per run. Dynamic loss scaling can skip a step if gradients overflow.
- **Seeds:** 417, 418, and 419.
- **Precision:** FP16 autocasting with gradient scaling.
- **Compute environment:** Kaggle with an NVIDIA Tesla T4 GPU. The notebooks print Python and library versions; the recorded runtime used Python 3.13.16 and PyTorch 2.11.0+cu130.

The notebooks evaluate all validation and test blocks, select checkpoints using validation loss, and score the test split after selection. Training-time measurement excludes evaluation.

## Running the notebooks

1. Open the notebook for the phase you want to run in kaggle and enable a GPU accelerator.
2. Run the cells in order. The setup cells install or import the required packages, including PyTorch, Hugging Face Transformers, and Datasets.
3. Phase 2 can reuse Phase 1 output artifacts if they are attached as a Kaggle input. If they are unavailable, Phase 2 trains the Base NTP and Standard MTP runs as part of that notebook session.

The notebooks write generated artifacts under `/kaggle/working/phase1_outputs` and `/kaggle/working/phase2_outputs`. Phase 1 artifacts include configurations, logs, checkpoints, evaluation outputs, and sweep data. Phase 2 stores the new model runs and comparison outputs in its output folder; the Base NTP and Standard MTP artifacts are read from or written to `phase1_outputs`.

## Project files

- `Phase 1.ipynb` — Phase 1 implementation and experiments.
- `Phase1_Paper.tex` and `Phase 1/Phase1_Paper.pdf` — Phase 1 paper source and compiled paper.
- `Phase 2.ipynb` — Phase 2 implementation and experiments.
- `Phase2_Paper.tex` and `Phase 2/Phase2_Paper.pdf` — Phase 2 paper source and compiled paper.

## Code and data provenance

The notebooks implement the data packing, MTP heads and losses, uncertainty-weighted objective, correctness checks, training and evaluation loops, and result analysis. The GPT-2 checkpoint and tokenizer are from Hugging Face; WikiText-2 is loaded through Hugging Face Datasets.

Project repository: [GPT2-NTP-vs-MTP](https://github.com/NourElb2004/GPT2-NTP-vs-MTP)
