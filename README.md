<div align="center">

# Few-Shot Speech Recognition for Marathi

**Freeze a 1-billion-parameter speech model. Train 0.23% of it. Beat the pretrained Marathi package on the same 1,199 test utterances.**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CTC-EE4C2C?logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/backbone-facebook%2Fmms--1b--all-FFD21E?logo=huggingface&logoColor=black)
![Data](https://img.shields.io/badge/data-Common%20Voice%20Marathi-4B8BBE)
![Status](https://img.shields.io/badge/status-research%20prototype-informational)

[Paper (PDF)](paper/Few-Shot-ASR-Marathi-paper.pdf) · [Notebook](notebooks/Code_ASR.ipynb) · [Full protocol](docs/PROTOCOL.md) · [Data and checkpoints](DATA.md)

</div>

---

## The result

Both systems transcribe the **same 1,199 test utterances** from **48 speakers**, with the same normalisation and greedy CTC decoding.

| System | Trainable parameters | CER | WER |
|---|---:|---:|---:|
| **This work**: frozen MMS-1B + in-domain Marathi adapter and CTC head | **2.247 M** (0.233% of the model) | **7.33%** | **35.66%** |
| Pretrained MMS-Marathi package (reference) | 2.338 M | 7.74% | 36.65% |

- CER drops by **0.414 percentage points** (about 5.35% relative); WER by 0.990 points (about 2.70% relative).
- **2,000-resample paired bootstrap** on the CER difference: point estimate **-0.00414**, 95% interval **[-0.00574, -0.00250]**. The whole interval sits below zero.
- Trained on **1,308 utterances from only six speakers**, on one T4 GPU, in about **90 minutes** (1,000 steps, FP16).

> **What this does and does not show.** It is a modest, corpus-specific improvement on one split. The bootstrap measures uncertainty over test utterances, not over retraining: the checkpoint comes from a single run. It is not a claim of cross-corpus or state-of-the-art performance.

---

## The idea

Low-resource languages rarely have the labelled audio that fine-tuning a billion-parameter model needs. Here the encoder stays frozen and only a small Marathi package learns. Around that recogniser sit three experiments that ask whether popular few-shot ideas actually **transfer to a CTC model**, and where they do not.

```mermaid
flowchart TD
    A[Audio: mono, 16 kHz] --> B[Frozen MMS-1B encoder]
    B --> C[Marathi adapter layers + 75-class CTC head<br/>2.247 M trainable]
    C --> D[Greedy CTC decoding]
    D --> E[Marathi transcript]
    B -.shared embeddings.-> F[SMILE-inspired retrieval]
    B -.shared embeddings.-> G[ProtoNet-style speaker probe]
    B -.shared embeddings.-> H[Anomaly gate]
    H -.flags corrupted audio.-> C
```

| Branch | Question it asks | Honest scope |
|---|---|---|
| **Controlled-budget ASR** | How do CER, WER and blank outputs change from 5 to 100 labelled utterances (3 seeds each)? | Code is complete; numbers are only reported once every budget and seed run is verified. |
| **SMILE-inspired retrieval** | Does MMS-embedding retrieval pick more transcript-relevant demonstrations than matched random picks, once duration and speaker confounds are checked? | Retrieved examples are **not** fed to the CTC decoder, so this is not an accuracy gain. |
| **Prototypical Networks-style probe** | How much speaker information do adapted embeddings carry in few-shot episodes? | A speaker probe, not a phoneme or character classifier. |
| **Anomaly gate** | Can a distance gate, calibrated on clean development data only, flag noise, clipping and masking, and does gating help downstream CER? | Synthetic corruption only. No claims about dialects, code-switching or live deployment. |

---

## Why you can trust the numbers

- **No speaker leakage.** Train, development and test speakers are disjoint, checked in code (zero overlap on all three pairs).
- **Matched baseline.** The reference runs on the same ordered utterances with identical reference and hypothesis normalisation.
- **Threshold calibration never touches test data**, enforced with assertions.
- **Degenerate outputs are measured**, not hidden: empty-hypothesis fraction and hypothesis length are reported next to error rates.
- **Claim boundaries are written down** for every branch, including what each experiment cannot show.
- **Resumable and auditable.** Fixed seeds, persisted subset indices, per-run completion files and a completeness manifest, built for interrupted Colab sessions.

## Data

Marathi portion of Mozilla Common Voice, cleaned (NFC normalisation, zero-width joiner removal, Roman-script transcripts excluded).

| Split | Cleaned utterances | Speakers | Purpose |
|---|---:|---:|---|
| Train | 1,308 | 6 | Optimisation and support sampling |
| Development | 972 | 7 | Validation and threshold calibration |
| Test | 1,199 | 48 | Final evaluation |

The dataset, checkpoints and result files are on Google Drive because they are too large for Git. See [DATA.md](DATA.md).

## Published context (not a leaderboard)

Only the first two rows share a test set and protocol.

| System | Reported | Comparable? |
|---|---:|---|
| This work, Common Voice Marathi | CER/WER 7.33/35.66 | Yes, with the next row |
| Pretrained MMS-Marathi, same split | CER/WER 7.74/36.65 | Yes |
| IndicWav2Vec, MUCS Marathi | WER 11.7 | No: different corpus, data and language model |
| MMS, FLEURS Marathi | CER 6.6 | No: different corpus, metric and language model |

## Run it

1. Open [`notebooks/Code_ASR.ipynb`](notebooks/Code_ASR.ipynb) in Google Colab with a GPU runtime (the baseline used one T4).
2. Download the Marathi dataset from the Drive folder in [DATA.md](DATA.md) and point the notebook's paths at it. The notebook reads from a mounted Google Drive (`/content/drive`).
3. Run the cells in order. Each experiment writes a completion file so you can resume after a disconnect.

## Repository map

```text
.
├── README.md                    this page
├── notebooks/Code_ASR.ipynb     all experiments, with outputs
├── paper/
│   ├── Few-Shot-ASR-Marathi-paper.pdf
│   └── Literature-Review.pdf
├── docs/PROTOCOL.md             full experimental protocol and artefact list
└── DATA.md                      dataset, checkpoints, results (Google Drive)
```

## Authors

MSc Computing (Artificial Intelligence), School of Computing, Dublin City University. Equal contribution.

- **Gaurang Kumbhar**: [GitHub](https://github.com/Gaurang-Verse) · [LinkedIn](https://www.linkedin.com/in/gaurangkumbhar/) · [Portfolio](https://gaurang-kumbhar.vercel.app)
- **Asif Ur Rehman Shaik**
