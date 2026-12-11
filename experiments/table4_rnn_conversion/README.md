# Table 4 (RNN rows): conversion of LSTM and GRU gates

LSTM and GRU gates are Sigmoid and Tanh nonlinearities, both exact K=2 TG instances, so replacing
every gate leaves the recurrent network's function unchanged. `rnn_conversion.py` builds 2-layer
LSTM and GRU classifiers with explicit gate modules (`baseline/custom_rnn.py`), converts them
with `conversion.TGLizer` and compares the outputs.

```bash
python experiments/table4_rnn_conversion/rnn_conversion.py
python experiments/table4_rnn_conversion/rnn_conversion.py --model lstm --checkpoint lstm.pt   # trained weights
```

Expected output: all 10 (LSTM) and 6 (GRU) gate modules replaced, maximum logit difference
below 1e-6 and 100% prediction agreement. Because the conversion is an identity, a trained
model keeps its accuracy (Table 4: LSTM 98.09 → 98.09, GRU 98.89 → 98.89 on MNIST).
