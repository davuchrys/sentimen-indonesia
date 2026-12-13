---
language: id
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: indobenchmark/indobert-base-p1
datasets:
- indonlp/indonlu
metrics:
- f1
- accuracy
tags:
- sentiment-analysis
- indonesian
widget:
- text: Pelayanannya cepat banget, mantap!
- text: Udah nunggu 2 jam, makanannya dingin.
---

# IndoBERT for Indonesian Sentiment (SmSA)

`indobenchmark/indobert-base-p1` fine-tuned on SmSA from IndoNLU to label Indonesian text as `positive`, `neutral`, or `negative`.

- **Demo:** https://huggingface.co/spaces/davuchrys/sentimen-bahasa-indonesia
- **Training notebook, report, and API:** https://github.com/davuchrys/sentimen-indonesia

## Results on the SmSA test set (500 texts)

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Majority class | 19.6% | 41.6% |
| TF-IDF + logistic regression (tuned) | 71.7% | 79.4% |
| TF-IDF + linear SVM (tuned) | 73.2% | 80.2% |
| **This model** (seed 42, best validation score) | **88.9%** | **91.6%** |
| Same recipe, mean of 5 seeds | 89.1% ± 1.0 | 91.7% ± 0.8 |

This model beats the tuned logistic regression by 17.2 macro-F1 points (95% paired bootstrap interval 12.9 to 21.9).

### Per class

| Class | Precision | Recall | F1 | Logistic regression F1 | Texts |
|---|---|---|---|---|---|
| Positive | 93.3% | 94.2% | 93.8% | 83.8% | 208 |
| Neutral | 93.8% | 68.2% | 78.9% | 47.2% | 88 |
| Negative | 89.4% | 99.0% | 94.0% | 84.0% | 204 |

### Confusion matrix

| True \ Predicted | Positive | Neutral | Negative |
|---|---|---|---|
| **Positive** | 196 | 4 | 8 |
| **Neutral** | 12 | 60 | 16 |
| **Negative** | 2 | 0 | 202 |

## Usage

```python
from transformers import pipeline

clf = pipeline("text-classification", model="davuchrys/indobert-smsa-sentiment")
clf("Pelayanannya cepat banget, mantap!")
```

`temperature.json` holds a temperature (1.125) fitted on validation data. The pipeline above does not apply it. For calibrated confidence, divide the logits by it before the softmax; this lowers the expected calibration error on the test set from 0.032 to 0.021.

`onnx/model_quantized.onnx` is an int8 version (126 MB) for Transformers.js. Measured in Chrome, it gives the same label as the fp32 model on all 500 test texts (88.9% macro-F1). In ONNX Runtime for Python it changes 2 labels (89.6%).

## Dataset

[SmSA](https://huggingface.co/datasets/indonlp/indonlu) contains Indonesian reviews and comments. We used the official splits.

| Split | Texts | Positive | Neutral | Negative |
|---|---|---|---|---|
| Train | 11,000 | 58.3% | 10.4% | 31.2% |
| Validation | 1,260 | 58.3% | 10.4% | 31.3% |
| Test | 500 | 41.6% | 17.6% | 40.8% |

## Training

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW, weight decay 0.01 (none on bias and LayerNorm) |
| Learning rate | 2e-5, chosen from 1e-5, 2e-5, 4e-5 on validation macro-F1 |
| Schedule | Linear decay with 10% warmup |
| Batch size | 32 |
| Epochs | 4, keeping the epoch with the best validation macro-F1 |
| Maximum length | 128 word pieces |
| Gradient clipping | 1.0 |
| Loss | Cross-entropy, without class weights |
| Precision | Mixed (fp16) on an RTX 4050 Laptop GPU |
| Seeds | 42, 7, 13, 21, 100 (this model: 42) |

The test set was not used to choose hyperparameters, epochs, or the seed.

## Limitations

- The neutral class is the weakest (recall 68%). Neutral statements about sad events or containing *tidak* are often labelled negative.
- Confidence can be too high on text unlike the training data. The short everyday sentence *aku ngantuk* (I am sleepy) gets 99% negative.
- The training data comes from reviews and comments that date from around 2018. Performance on newer slang or other domains is untested.
- Do not use it as the only basis for decisions about individual people.

## Citation

Base model and benchmark: Wilie et al., "IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding," AACL-IJCNLP 2020. Dataset: Purwarianti and Crisdayanti, ICAICTA 2019.
