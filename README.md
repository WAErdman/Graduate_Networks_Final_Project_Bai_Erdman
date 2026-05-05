# final_paper_models

Short commands assume you are in this folder and have a suitable Python 3 environment (with dependencies such as scikit-learn, pandas, scapy; the LSTM also needs PyTorch).

Tabular models need `MLP-RF/data/network_data.csv`. If it is missing, build it once from the PCAPs under `AI/` and `NORMAL/`:

`cd MLP-RF && python feature_extractor.py`

**Train MLP and RF**

`cd MLP-RF && python classifiers.py`

**Train the paper LSTM**

`cd LSTM && python lstm_train.py`

**Run the hybrid model** (uses saved MLP/RF and LSTM test-set scores; does not retrain)

`cd HYBRID_MODEL && python hybrid_eval.py`
