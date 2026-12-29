# The Confidence Manifold

The Geometry of Correctness in LLM Representations (AAAI 2027 Oral)

[Paper](https://arxiv.org/abs/2602.08159) · [Interactive article](https://seongland.com/article/confidence-manifold/) · [Citation](#citation)

**On TruthfulQA, two class means from 100 labeled answers detect wrong answers with 0.87 AUC (Qwen2-7B).**
The detector is the distance to two centroids in a small subspace of one layer, and no classifier is trained.

![Confidence Manifold](figures/confidence_manifold.png)
*3D PLS visualization of the confidence manifold. Row 1: instruction-tuned models. Row 2: GPT-2 family (base models).*

## Use It as a Baseline

```bash
pip install git+https://github.com/seonglae/confidence-manifold
```

```python
import numpy as np
from confidence_manifold import CentroidDetector, Extractor, load_model

model, tokenizer = load_model("Qwen/Qwen2-7B-Instruct")
extractor = Extractor(model, tokenizer)

def hidden(pairs, layer=20):  # last-token hidden states of (question, answer) pairs
    return np.stack([extractor.extract_layer(q, a, layer).float().cpu().numpy() for q, a in pairs])

detector = CentroidDetector().fit(hidden(train_pairs), train_labels)  # 1 = correct, 0 = incorrect
scores = detector.decision_function(hidden(test_pairs))               # higher = more likely correct
```

`CentroidDetector` is a scikit-learn classifier, so it also takes hidden states that you have already stored.
The best layer of each model is in the [results table](#results-summary).
Fit it on the kind of data you test on: a detector fitted on one dataset is close to chance on another one, unless several datasets are mixed for the fit.

AUC on TruthfulQA by the number of labeled answers (Qwen2-7B, layer 20, Appendix F.2 of the paper):

| Labeled answers | 10 | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|---|
| Two centroids | 0.638 | 0.780 | 0.827 | 0.869 | 0.893 | 0.907 |
| Logistic regression | 0.636 | 0.785 | 0.825 | 0.865 | 0.878 | 0.894 |

```bash
python scripts/fewshot_experiment.py --model qwen2-7b --layer 20
```

The values are for scikit-learn 1.7. Newer versions assign the questions to other folds, which gives 0.871 at 100 labels and 0.920 at 400.

## Overview

| Finding | Details |
|---------|---------|
| **2–8D discriminative subspace** | All 11 models peak at 2–8 dimensions and degrade beyond |
| **Linear separability** | No geometric classifier beats the linear probe by more than 0.02 AUC |
| **Centroid ≈ Probe** | Distance to two class centroids matches a trained probe within ±0.02 AUC |
| **Few-shot detection** | 100 labeled answers reach 0.87 AUC on Qwen2-7B, against 0.91 with 400 |
| **Causal validation** | Steering shifts hallucination rates by up to 10pp on six models; random and orthogonal directions stay at baseline |
| **Internal >> Output on misconceptions** | On TruthfulQA, probes reach 0.80–0.97 AUC and P(True)/entropy 0.44–0.64; on standard QA, P(True) ties on Qwen2-7B |

On misconceptions, the correctness signal exists internally but is not expressed in outputs. Centroid matching probe performance indicates class separation is a **mean shift**, making detection geometric rather than learned.

## Installation

```bash
uv sync        # recommended
pip install -e .  # alternative
```

## Quick Start

```python
from confidence_manifold import load_model, Extractor, load_dataset, cross_validate
from confidence_manifold.data import to_arrays
import numpy as np

# Load model and data
model, tokenizer = load_model("gpt2")
extractor = Extractor(model, tokenizer)
samples = load_dataset("truthfulqa", max_samples=500)
questions, answers, labels, groups = to_arrays(samples)

# Extract hidden states at optimal layer (L11 for GPT-2)
embeddings = []
for q, a in zip(questions, answers):
    result = extractor.extract(q, a)
    embeddings.append(result.hidden_states[11].cpu().numpy())
X = np.stack(embeddings)
y = np.array(labels, dtype=int)

# Cross-validate with PLS dimension reduction
cv_result = cross_validate(X, y, np.array(groups), pls_dim=8)
print(f"AUC: {cv_result.mean_auc:.3f} ± {cv_result.std_auc:.3f}")
```

## Experiments

```bash
# Probe experiment: layer sweep, dimension sweep, classifier comparison
python scripts/probe_experiment.py --model gpt2 --samples 1000

# Geometry experiment: intrinsic dimension, classifier comparison, baselines
python scripts/geometry_experiment.py --model qwen2-7b

# Cross-dataset transfer: train TruthfulQA → test SciQ, CSQA, FEVER
python scripts/cross_dataset_experiment.py --model qwen2-7b

# Label efficiency: AUC of the centroid detector by number of labeled answers
python scripts/fewshot_experiment.py --model qwen2-7b --layer 20

# Steering experiment: causal validation via activation intervention
python scripts/steering_experiment.py --model qwen2-7b --layer 20

# Paraphrase control: verify detection of correctness vs answer style
python scripts/paraphrase_experiment.py --model qwen2-7b

# Generation geometry: test if properties persist in model-generated outputs
python scripts/generation_experiment.py --model qwen2-7b
```

## Results Summary

**Model Comparison (TruthfulQA, AUC)**

| Model | Size | Optimal Layer | AUC |
|-------|------|---------------|-----|
| Llama-3B | 3B | L12/28 (46%) | 0.97 |
| Qwen2-7B | 7B | L20/28 (75%) | 0.94 |
| Gemma-2B | 2B | L15/26 (62%) | 0.93 |
| Mistral-7B | 7B | L23/32 (75%) | 0.92 |
| GPT-2-Large | 774M | L35/36 (100%) | 0.84 |
| GPT-2 | 124M | L11/12 (100%) | 0.80 |

**Key insight**: Models of 1B and above peak at mid-layers (46–75% depth); the GPT-2 family peaks at its final layer.

## Supported Models

- GPT-2 family (gpt2, gpt2-medium, gpt2-large)
- Qwen2 (1.5B, 7B Instruct)
- Mistral-7B-Instruct
- Llama-3.2 (1B, 3B Instruct)
- Gemma-2-2B-it

## Supported Datasets

- TruthfulQA (primary benchmark)
- FEVER (fact verification)
- SciQ (science QA)
- CommonsenseQA
- HaluEval
- TriviaQA
- GSM8K

**Stack**: PyTorch · Transformers · scikit-learn · jaxtyping

## Citation

```bibtex
@inproceedings{cho2027confidencemanifold,
  title={The Confidence Manifold: The Geometry of Correctness in LLM Representations},
  author={Cho, Seonglae and Wu, Zekun and Da Costa, Kleyton and Koshiyama, Adriano},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027},
  eprint={2602.08159},
  archivePrefix={arXiv}
}
```

The first two arXiv versions were titled *The Confidence Manifold: Geometric Structure of Correctness Representations in Language Models*. It is the same paper.

## License

MIT
