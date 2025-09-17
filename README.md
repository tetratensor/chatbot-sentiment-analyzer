# Chatbot Sentiment Analyzer

An interactive sentiment analyzer designed to plug into a chatbot. It predicts whether a user's message expresses positive or negative sentiment and can be used to personalize conversations.

## Features

- Predicts sentiment for free-form user text using an LSTM-based neural network
- Simple CLI to try the model interactively
- Pretrained Keras model included for immediate inference (`model/rnn_model.h5`)

## Repository structure

```
chatbot.py                 # CLI entrypoint to interact with the model
model/
  model_client.py          # Loads model and performs preprocessing/inference
  rnn_model.h5             # Pretrained Keras model
data/
  train.csv, test.csv      # Sample data
  word2id.txt              # Vocabulary mapping used by the model
client/
  rnn_client_tester.ipynb  # Notebook for ad-hoc testing
```

## Prerequisites

- Python 3.8+
- pip
- The following Python packages (install via instructions below):
  - tensorflow or tensorflow-cpu
  - keras
  - numpy

## Installation

```bash
git clone https://github.com/tetratensor/chatbot-sentiment-analyzer.git
cd chatbot-sentiment-analyzer
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install tensorflow keras numpy
```

If you have trouble with GPU drivers, prefer the CPU build: `pip install tensorflow-cpu`.

## Quickstart (CLI)

```bash
python chatbot.py
```

Type your sentences and press Enter to get a sentiment score in real time (values closer to 1 indicate more positive sentiment, closer to 0 indicate more negative sentiment).

Special commands available in the CLI:

- `how is my day going?` – prints the current day's average sentiment (prototype)
- `show stats` – prints simple historical stats (prototype)
- `day` – starts a new day session (prototype)
- `stop` – exits the program

Note: the day/statistics commands are early prototypes and may be incomplete.

## Model

The model uses an Embedding layer followed by an LSTM and a Dense output layer for binary sentiment prediction.

```
_________________________________________________________________
Layer (type)                 Output Shape              Param #
=================================================================
embedding_2 (Embedding)      (None, 200, 128)          4479232
_________________________________________________________________
lstm_2 (LSTM)                (None, 100)               91600
_________________________________________________________________
dense_2 (Dense)              (None, 1)                 101
=================================================================
Total params: 4,570,933
Trainable params: 4,570,933
Non-trainable params: 0
_________________________________________________________________
```

Tokenization uses `data/word2id.txt`. Text is lowercased, tokenized on whitespace, mapped to ids, and left-padded to sequence length 200 before inference (see `model/model_client.py`).

## Data

Tweets labeled with sentiment. Training and testing data were obtained from a [Kaggle Competition].

## Results

After 3 epochs, the model achieved the following accuracies:

| stage      | accuracy (%) |
| ---------- | :----------: |
| training   |     88.8     |
| validation |     70.3     |
| testing    |     76.1     |

Noise in tweets (emojis, elongated or misspelled words) likely contributes to the gap between training and validation/test accuracy.

### Example inferences (0 = negative, 1 = positive)

| input sentence                                                                            | sentiment |
| ----------------------------------------------------------------------------------------- | :-------: |
| today was a very bad day I got left out i hate my life loser bad behaviour from colleague |  0.0090   |
| today was the best day ever i loved it i enjoyed it                                       |  0.9838   |
| my girlfriend dumped me                                                                   |  0.0515   |
| She does love me                                                                          |  0.6479   |
| She doesnt love me                                                                        |  0.1896   |
| I got a job                                                                               |  0.7073   |
| I lost my job                                                                             |  0.1115   |
| I got the job done                                                                        |  0.9408   |

## Roadmap

- Improve tokenization to better handle emojis, repeated characters, and OOV words
- Add training scripts and reproducible training environment
- Expose a simple HTTP API for chatbot integration
- Persist daily/aggregate statistics in the CLI

## License

This project is licensed under the terms of the MIT License. See `LICENSE` for details.

> PS: Sorry for the extra data. I need it for easy access when I train models.

[Kaggle Competition]: https://www.kaggle.com/c/twitter-sentiment-analysis2 "Kaggle"
