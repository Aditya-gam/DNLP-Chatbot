# Transformer Chatbot

A small conversational chatbot built from scratch in TensorFlow: a Transformer encoder-decoder, following
[Attention Is All You Need](https://arxiv.org/abs/1706.03762), trained on the
Cornell Movie-Dialogs Corpus.
The repository compares six training runs with different amounts of data, epochs and optimizer settings.

## What is implemented

- Text cleaning, subword tokenization and padding of question/answer pairs (maximum length 40)
- Scaled dot-product attention, multi-head attention, positional encoding, and padding and look-ahead masks
- Encoder and decoder stacks, a masked loss, and the warm-up learning-rate schedule from the paper
- Step-by-step decoding to generate a reply to a sentence

Every run uses the same model: 2 layers, model size 256, 8 attention heads, 512 feed-forward units, dropout 0.1
and batch size 64.

## Runs

Each folder in `Chatbot_Transformer/` is one run, with its notebook and plots or screenshots of the results. The names
follow `chatbot_transformer_<max length>_<samples>_<epochs>_<optimizer>_<settings>`, where `cus` means the optimizer's
settings were written out and `def` means its defaults were kept; `tpu` marks a run on a TPU. Every run uses the
warm-up learning-rate schedule.

The figures are the last training loss and accuracy printed in each notebook.

| Samples | Epochs | Optimizer | Settings | Hardware | Loss | Accuracy |
| ------: | -----: | --------- | -------- | -------- | ---: | -------: |
| 50,000 | 40 | Adam | written out | single device | 0.439 | 0.214 |
| 50,000 | 100 | RMSprop | defaults | TPU | 0.189 | 0.274 |
| 100,000 | 60 | RMSprop | written out | single device | 0.749 | 0.164 |
| 100,000 | 60 | RMSprop | defaults | single device | 0.749 | 0.164 |
| 200,000 | 100 | RMSprop | defaults | single device | 0.923 | 0.144 |
| 200,000 | 100 | RMSprop | defaults | TPU | diverged (`nan`) | 0.144 |

These are training figures only. There is no held-out test set, so they show how closely each run fits its own data,
not how good its replies are. Padding counts against the accuracy, which keeps the values low.

A sample exchange from the 50,000-sample Adam run:

```text
Input:  I am not crazy, my mother had me tested.
Output: you don t understand me . i don t want to hear public enemy . okay ? you don t want to lose you .
```

## Run it

Open a notebook in Jupyter or Google Colab and run the cells in order. The corpus is downloaded by the notebook.
You need Python 3 with `tensorflow`, `tensorflow-datasets`, `numpy`, `pandas` and `matplotlib`; a GPU or TPU is
strongly recommended.

## Limitations

- Replies are often grammatical but off-topic, as expected from a model this small.
- The model sees one sentence at a time and does not remember the conversation.
- The notebooks do not pin package versions.
