# Dataset sources

This repository does not redistribute dataset samples. Obtain each dataset from its source and follow the source's terms before use. The configuration expects prepared CSV files under `datasets/processed/`. The loaders accept common text, label, and aspect column names described below.

| Config key | Dataset | Original source | Prepared CSV schema |
| --- | --- | --- | --- |
| `imdb` | Large Movie Review Dataset | [Stanford ACL IMDb page](https://ai.stanford.edu/~amaas/data/sentiment/) | `review,label` |
| `amazon` | Amazon Reviews | [McAuley Lab dataset page](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/datasets.html) | `review,label` or `review,overall` |
| `sst2` | Stanford Sentiment Treebank, binary task | [Stanford SST page](https://nlp.stanford.edu/sentiment/) and [Hugging Face SST-2 mirror](https://huggingface.co/datasets/stanfordnlp/sst2) | `sentence,label` |
| `sst5` | Stanford Sentiment Treebank, fine-grained task | [Stanford SST page](https://nlp.stanford.edu/sentiment/) | `text,sentiment` with integer labels 0–4 or names |
| `restaurant` | SemEval-2014 Task 4 restaurant domain | [Official task and data page](https://alt.qcri.org/semeval2014/task4/index.php) | `text,aspect,sentiment` |
| `laptop` | SemEval-2014 Task 4 laptop domain | [Official task and data page](https://alt.qcri.org/semeval2014/task4/index.php) | `text,aspect,sentiment` |

The official SemEval files are XML. Convert them to the CSV schema above before running this code. For restaurant and laptop data, create one row per annotated aspect term and retain its sentence text, aspect term, and polarity. Map SemEval's `conflict` polarity only if the experiment protocol explicitly supports it. The current loader supports positive, negative, and neutral labels.

The Amazon source offers multiple versions and categories. Record the exact version, category, split, and any filtering or rating-to-label mapping used in your experiment. The current document loader maps binary labels and simple numeric ratings, so prepare a clear binary label column for reproducibility.

The SST source includes phrase-level sentiment labels and standard train/dev/test splits. Keep the sentence-level split and label mapping consistent with the manuscript protocol. SST-2 and SST-5 are distinct task formulations over the Stanford Sentiment Treebank.

## Source papers

- Maas, A. L., et al. (2011). *Learning Word Vectors for Sentiment Analysis*. ACL-HLT.
- Socher, R., et al. (2013). *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank*. EMNLP.
- Pontiki, M., et al. (2014). *SemEval-2014 Task 4: Aspect Based Sentiment Analysis*. SemEval.

## Configure local data

After obtaining and preparing data, update the paths in `configs/config.yaml`. Example:

```yaml
datasets:
  imdb: datasets/processed/imdb.csv
  amazon: datasets/processed/amazon.csv
  sst2: datasets/processed/sst2.csv
  sst5: datasets/processed/sst5.csv
  restaurant: datasets/processed/restaurant.csv
  laptop: datasets/processed/laptop.csv
```

Do not commit downloaded or prepared corpora unless their licenses and redistribution terms permit it.
