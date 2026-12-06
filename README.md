# Few-Shot Automatic Speech Recognition for Low-Resource Marathi

**Contents:** [`notebooks/Code_ASR.ipynb`](notebooks/Code_ASR.ipynb) (full experiment code) · [`paper/`](paper/) (the paper and literature review, PDF) · [`DATA.md`](DATA.md) (dataset, checkpoints and results are on Google Drive, too large for Git).

## Overview

This MSc practicum investigates Marathi automatic speech recognition (ASR) under limited labelled-data conditions using the multilingual `facebook/mms-1b-all` model.

The implemented study contains one operational transcription path and four parallel experimental branches:

1. a parameter-efficient MMS–adapter–CTC Marathi ASR baseline;
2. a controlled-budget few-shot ASR sweep;
3. SMILE-inspired acoustic demonstration retrieval;
4. a Prototypical Networks-style speaker-representation probe; and
5. a development-calibrated anomaly gate evaluated through downstream ASR degradation.

The project is a **research prototype**, not a production ASR service. The retrieval, prototype, and anomaly branches analyse whether ideas proposed in the few-shot literature transfer defensibly to a CTC recogniser. They are not presented as serial stages that directly improve CTC decoding.

---

## Research Question

### Primary research question

> To what extent can a frozen multilingual speech encoder with a small Marathi language-specific package provide effective ASR as the labelled-data budget changes, and which retrieval, prototype, and anomaly mechanisms from the few-shot literature transfer defensibly to a CTC-based recogniser?

### Sub-questions

1. How do CER, WER, and degenerate-output behaviour change across controlled labelled-data budgets?
2. Does MMS-embedding retrieval select more transcript-relevant demonstrations than matched random selection after duration and speaker confounds are checked?
3. Do few-shot speaker prototypes and a development-calibrated anomaly gate provide useful diagnostics, including downstream CER effects, without being misrepresented as CTC decoding stages?

---

## Implemented Architecture

```text
Input audio
    ↓
Mono conversion and 16-kHz resampling
    ↓
Frozen MMS-1B encoder
    ↓
Shared multilingual acoustic representation
    ↓
Parallel experimental branches
    ├── Parameter-efficient / controlled-budget CTC ASR
    ├── SMILE-inspired retrieval
    ├── Prototypical Networks-style speaker probe
    └── Development-calibrated anomaly gate
```

### Operational transcription path

```text
Input audio
    ↓
Audio preprocessing
    ↓
Frozen MMS-1B encoder
    ↓
Marathi adapter layers + 75-class CTC head
    ↓
Greedy CTC decoding
    ↓
Marathi transcript
```

A separate matched reference branch loads the pretrained MMS-Marathi language-specific package. Both systems transcribe the same ordered test utterances and use identical reference/hypothesis normalisation before CER, WER, and paired-bootstrap evaluation.

### Architectural scope

- **Few-shot ASR** trains separate adapter/CTC packages under controlled supervision budgets.
- **SMILE-inspired retrieval** retrieves acoustic speech–text demonstrations but the CTC decoder does not consume them as prompts.
- **Prototypical Networks** are evaluated as an episodic speaker-representation probe, not as a character- or phoneme-level ASR decoder.
- **Anomaly detection** acts as a calibrated gate around the recogniser and is evaluated on controlled synthetic acoustic corruption.

A true serial MMS → SMILE → PEFT → ProtoNet → anomaly system would require a prompt-conditioned encoder–decoder, validated token-level alignment/prototypes, and anomaly signals explicitly integrated into decoding or rejection.

---

## Dataset

The experiments use the Marathi portion of Mozilla Common Voice.

### Cleaned split statistics

| Split | Raw rows | Cleaned rows | Speakers | Purpose |
|---|---:|---:|---:|---|
| Train | 1,309 | 1,308 | 6 | Optimisation and support sampling |
| Development | 973 | 972 | 7 | Validation and threshold calibration |
| Test | 1,202 | 1,199 | 48 | Final evaluation |

The notebook verifies:

- no missing `client_id` values in retained rows;
- zero train–development speaker overlap;
- zero train–test speaker overlap; and
- zero development–test speaker overlap.

### Audio processing

- convert to mono;
- resample to 16 kHz;
- apply the baseline `<=20 s` duration filter before few-shot budget sampling; and
- use attention masks during batched processing and temporal embedding pooling.

### Transcript and metric normalisation

- Unicode NFC normalisation;
- removal of zero-width joiners;
- removal/replacement of unsupported symbols;
- exclusion of Roman-script-containing transcripts from the clean ASR splits;
- whitespace collapse; and
- removal of empty cleaned transcripts.

The same metric-normalisation function is applied to references and hypotheses from both matched ASR systems.

---

## Model Configuration

| Component | Configuration |
|---|---|
| Backbone | `facebook/mms-1b-all` |
| Backbone parameters | Approximately 0.96 billion |
| Backbone status | Frozen |
| Trainable package | Marathi adapter layers and 75-class character-level CTC head |
| Trainable parameters | **2.247 million** |
| Trainable proportion | Approximately **0.233%** of the full model |
| Decoder | Greedy CTC |
| External language model | None |

### Parameter breakdown

- Marathi adapter layers: approximately **2.151 million** parameters;
- character-level CTC head: approximately **0.096 million** parameters; and
- total trainable Marathi package: approximately **2.247 million** parameters.

The pretrained MMS-Marathi reference package contains approximately **2.338 million** language-specific parameters.

---

## Executed Full-Data Baseline

### Training configuration

| Setting | Value |
|---|---|
| Per-device batch size | 2 |
| Gradient accumulation | 8 steps |
| Effective batch size | 16 |
| Learning rate | `1e-3` |
| Warm-up steps | 100 |
| Training steps | 1,000 |
| Reported epochs | 12.20 |
| Precision | FP16 |
| Hardware | One NVIDIA T4 |
| Runtime | **5,413.35 seconds** (approximately 90.2 minutes) |

The baseline checkpoint comes from one training run. The paired bootstrap quantifies test-utterance uncertainty; it does not quantify retraining or seed variance.

### Full-test results

Both systems were evaluated on all **1,199 cleaned test utterances**.

| System | Trainable package | CER | WER |
|---|---:|---:|---:|
| In-domain Marathi adapter/CTC package | 2.247M | **7.33%** | **35.66%** |
| Pretrained MMS-Marathi reference | 2.338M | 7.74% | 36.65% |

### Matched improvement

- absolute CER reduction: **0.414 percentage points**;
- relative CER reduction: approximately **5.35%**;
- absolute WER reduction: **0.990 percentage points**; and
- relative WER reduction: approximately **2.70%**.

This is a matched, same-split, same-normalisation comparison. It supports modest corpus-specific improvement, not universal or cross-corpus superiority.

### Paired bootstrap

- bootstrap replicates: **2,000**;
- CER difference: in-domain minus reference;
- point estimate: **-0.00414**; and
- 95% paired-bootstrap interval: **[-0.00574, -0.00250]**.

Negative differences favour the in-domain package. The complete interval is below zero for the evaluated utterances.

---

## Controlled-Budget Few-Shot ASR

The few-shot branch trains newly initialised Marathi adapter/CTC packages using budgets:

```text
5, 10, 25, 50, and 100 labelled utterances
```

Each budget is repeated with seeds:

```text
42, 43, and 44
```

### Sampling and evaluation design

- apply the same `<=20 s` clip filter as the baseline before sampling;
- shuffle both speaker order and within-speaker clip order for each seed;
- use speaker-aware round-robin subset construction;
- save selected utterances and speaker composition for every run;
- use one persisted, deterministic, speaker-stratified **400-utterance fast test subset** for all budget/seed learning-curve runs;
- additionally evaluate the largest budget on all **1,199** test utterances to estimate the fast-to-full offset; and
- record completion JSON immediately after each run so interrupted Colab sessions can resume.

### Few-shot metrics

- CER and WER;
- mean and standard deviation across three seeds;
- confidence intervals where generated;
- empty-hypothesis fraction;
- mean normalised hypothesis length;
- training/evaluation runtime; and
- fast-subset to full-test offset.

The empty-output diagnostics are necessary because tiny CTC budgets may collapse to blank or nearly blank hypotheses even when an aggregate error rate is available.

### Result status

The code and artefact-generation workflow are implemented. Numerical few-shot values must only be reported after the full manifest confirms that every budget–seed run is complete.

---

## SMILE-Inspired Retrieval

The retrieval branch embeds a deterministic training support pool and test-query pool using attention-mask-aware mean pooling of MMS hidden states. It retrieves the top `K ∈ {1, 2, 5}` acoustically similar speech–text demonstrations by cosine similarity.

### Relevance evaluation

Retrieved supports are compared with matched random supports using:

- word-set Jaccard similarity;
- character 3-gram Dice similarity;
- normalised character edit similarity;
- best relevance at `K`;
- Hit@K;
- MRR@K;
- nDCG@K; and
- bootstrap intervals for retrieved-minus-random differences.

### Confound checks

- Pearson correlation between cosine similarity and absolute duration difference;
- raw relevance distributions and zero-value fractions; and
- within-training top-K same-speaker retrieval rate versus random selection.

The primary train-to-test retrieval setting is speaker-disjoint, so same-speaker retrieval in that split is structurally impossible. The separate within-training audit is used to test whether the embedding is dominated by speaker identity.

### Claim boundary

This is **SMILE-inspired retrieval**, not full SMILE inference. Retrieved demonstrations are not passed into the greedy CTC decoder, so retrieval performance cannot be described as an ASR accuracy improvement.

---

## Prototypical Networks-Style Probe

The final protocol is:

- 50 episodes;
- six-way speaker classification;
- five support utterances per speaker;
- five query utterances per speaker; and
- identical episode assignments for adapted and unadapted MMS representations.

### Metrics

- episodic accuracy;
- macro-F1;
- aggregate confusion matrices; and
- paired bootstrap interval for adapted-minus-unadapted accuracy.

### Claim boundary

This experiment measures few-shot speaker information in utterance embeddings. It is not a Marathi phoneme classifier, character classifier, or CTC-decoding component.

The old 20-episode exploratory values must not be reported inside the final 50-episode protocol. Only results generated by the final protocol are eligible for the paper and README.

---

## Anomaly Gate and Selective Transcription

The anomaly branch uses nearest-support cosine distance with a threshold calibrated only on clean development utterances. Assertions prevent test data from influencing threshold selection.

### Evaluation conditions

- clean speech;
- additive noise at **20, 10, 5, and 0 dB SNR**;
- true hard clipping produced by gain followed by clamping; and
- 40% time masking.

The clipping implementation verifies that the corruption remains measurable after feature normalisation.

### Detection metrics

- AUROC;
- AUPRC;
- detection rate;
- precision;
- recall;
- F1;
- specificity;
- balanced accuracy;
- false-positive rate; and
- false-negative rate.

### Downstream ASR metrics

The in-domain recogniser transcribes clean and corrupted versions of the same utterances. The analysis reports:

- CER and WER for each corruption and severity;
- CER for utterances retained by the gate;
- CER for utterances flagged by the gate;
- retained fraction; and
- retained-set CER versus full-set CER.

### Claim boundary

The branch evaluates controlled synthetic acoustic anomalies. It does not establish robustness to dialects, code-switching, OOV words, arbitrary production noise, or real-time deployment conditions.

---

## Published Marathi ASR Context

The following values provide context, not a leaderboard.

| System / benchmark | Reported result | Comparability note |
|---|---:|---|
| This work, Common Voice Marathi (`n=1,199`) | CER/WER **7.33/35.66** | Matched only to the next row |
| Pretrained MMS-Marathi, same split | CER/WER 7.74/36.65 | Direct same-split baseline |
| IndicWav2Vec, MUCS Marathi | WER 11.7 | Different corpus, split, training data, lexicon, and language model |
| MMS, FLEURS Marathi | CER 6.6 | Different corpus, metric, and external language model |

Only the first two rows are directly comparable because they use the same test utterances, ordering, normalisation, and greedy decoding protocol.

---

## Reproducibility and Drive Persistence

The extended notebook includes:

- pinned package versions;
- deterministic seeds and persisted test-subset indices;
- atomic artefact saving through local staging and Drive `.partial` paths;
- per-run completion JSON files;
- resumable few-shot execution;
- local training outputs under `/content/fs_tmp`;
- row-count and combination-aware completeness checks;
- a final results-directory ZIP archive;
- a complete file inventory with sizes; and
- automatic generation of LaTeX tables and a result-token fill map from saved CSV/JSON artefacts.

A summary file existing on Drive is not sufficient: the manifest must verify expected rows, budgets, seeds, episode counts, corruption levels, and ASR conditions before the experiment is marked complete.

---

## Result Artefacts

### Executed baseline

```text
asr_metrics_normalized.json
paired_bootstrap_normalized.json
parameter_counts.json
fresh_adapter_predictions_normalized.csv
mms_mar_reference_predictions_normalized.csv
fig_asr_comparison_normalized.pdf
fig_asr_comparison_normalized.png
```

### Few-shot ASR

```text
few_shot_asr/few_shot_asr_summary.csv
few_shot_asr/few_shot_asr_runs.csv
few_shot_asr/few_shot_full_anchor.csv
few_shot_asr/<per-run completion JSON files>
few_shot_asr/<selected subset CSV files>
few_shot_asr/<prediction CSV files>
```

### SMILE-inspired retrieval

```text
smile_retrieval/smile_retrieval_summary.csv
smile_retrieval/smile_relevance_distribution.csv
smile_retrieval/smile_confound_summary.json
smile_retrieval/smile_speaker_confound_audit.csv
smile_retrieval/smile_paper_wording_templates.json
```

### Prototypical Networks probe

```text
prototypical_networks/prototypical_network_summary.csv
prototypical_networks/prototypical_network_paired_summary.json
prototypical_networks/prototypical_network_config.json
prototypical_networks/<episode-level CSV and confusion matrices>
```

### Anomaly detection and selective transcription

```text
anomaly_detection/anomaly_detection_by_condition.csv
anomaly_detection/anomaly_asr_by_condition.csv
anomaly_detection/anomaly_selective_transcription.csv
anomaly_detection/anomaly_detection_summary.json
```

### Final integrity and reporting

```text
completion_manifest.json
paper_tables_generated.tex
paper_fill_values.json
mms-mar-final-results-<timestamp>.zip
```

---

## Technology Stack

### Core model and training

- Python;
- PyTorch;
- Hugging Face Transformers;
- Hugging Face Datasets;
- Accelerate; and
- MMS `facebook/mms-1b-all`.

### Audio and evaluation

- `torchaudio`;
- `jiwer` for CER/WER;
- NumPy;
- pandas;
- scikit-learn; and
- paired bootstrap resampling.

### Reporting

- Matplotlib;
- IEEEtran LaTeX;
- TikZ/diagram assets;
- CSV/JSON result persistence; and
- automatically generated LaTeX result tables.

### Execution environment

- Google Colab;
- Google Drive; and
- one NVIDIA T4 GPU.

---

## Paper Structure

The final paper follows the university-required structure:

1. Abstract;
2. Introduction;
3. Related Work;
4. Methodology;
5. Performance Evaluation;
6. Conclusion;
7. Generative AI Disclosure; and
8. References.
