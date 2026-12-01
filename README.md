# CS7CS4 Week 9 – Transformers (nanoGPT)

Based on Karpathy's nanogpt-lecture code (MIT licence).

## Structure
```
week9Assignment/
├── gpt.py              # model, hyperparameters, training, evaluation, generation, save/load
├── original_gpt.py     # untouched script given with the assignment (reference)
├── experiments.ipynb   # runs all experiments; imports gpt.py
├── requirements.txt
├── README.md
├── data/
│   ├── input_childSpeech_trainingSet.txt
│   ├── input_childSpeech_testSet.txt
│   └── input_shakespeare.txt
├── results/
│   ├── models/         # saved checkpoints (.pt, not committed)
│   ├── logs/           # loss histories / metrics (JSON)
│   └── figures/        # plots used in the report
└── report/             # report source + final PDF
```

## Question → notebook section
| Question | Section in `experiments.ipynb` |
|---|---|
| (i)a dataset description | 2. Dataset analysis |
| (i)b downsize to < 1M params | 3. Model A |
| (i)c two other downsizings | 4. Model B, 5. Model C, 9. Visualisation |
| (i)d attention bias terms | 6. Attention bias |
| (i)e skip connections | 7. Skip connections |
| (ii)a child-speech test loss vs baseline | 8. Evaluation |
| (ii)b Shakespeare loss vs baseline | 8. Evaluation |

## Run
Run everything from this folder (`week9Assignment/`).

**Local (CPU)** — venv at `~/.venvs/ml-week9` (outside Google Drive):
```bash
pip install -r requirements.txt
jupyter notebook experiments.ipynb   # or: python gpt.py
```

**Google Colab (T4 GPU)** — open `experiments.ipynb`, select a GPU runtime and run section 1, which mounts Drive and changes into this folder.

## Notes
- The character vocabulary is built from the child-speech **training** set (40 chars). Shakespeare contains 25 characters that do not appear in it (~7% of its text), so evaluating on Shakespeare needs to handle unknown characters.
