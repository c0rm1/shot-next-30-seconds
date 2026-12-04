# Can an LSTM smell a goal coming?

**What a club would do with this:** a live "danger meter". After every on-ball event, what's the chance the team on the ball shoots within 30 seconds? It's useful for in-game monitoring, for clipping dangerous spells for the analyst's half-time cut, and as a feature for pressing triggers. The real question is whether a sequence model, which reads the last ten events in order, does better than a tree that just sees them all at once.

## Data

[StatsBomb open data](https://github.com/statsbomb/open-data): **every Premier League match of 2015/16** (380 matches, 1,295,475 on-ball events, 9,908 shots). `prepare.py` keeps one compact row per event.

- **Decision points:** every third event, giving **429,546** of them.
- **The sequence:** the last 10 events, 27 features each:
  - event type (17 kinds);
  - whether it's by the team now in possession;
  - start and end location, all flipped to the attacker's view;
  - distance to goal;
  - under pressure;
  - set piece;
  - seconds before now.
- **The label:** does the team in possession shoot within 30 seconds? That's true **12.6%** of the time.
- **Split by match:**
  - 300 matches to train, 40 for validation and 40 to test.
  - The test set contains all **10 Boxing Day 2015 games**, which no model ever trained on.

## Method

- **Trees and baselines (scikit-learn), on the flattened sequence:**
  - logistic regression;
  - a decision tree;
  - a random forest;
  - gradient boosting (HistGradientBoosting, the XGBoost-style learner).
- **Neural sequence models, from scratch:** `shot/nn.py` is a 200-line reverse-mode autodiff on NumPy with Adam. On top of it:
  - an MLP on the flattened sequence;
  - a 1-D CNN (kernel 3 over time);
  - an **LSTM**;
  - a **GRU**;
  - a one-head **transformer** encoder (learnt positions, self-attention, feed-forward, mean-pool).

  Each trains for 6 epochs with early stopping on the validation matches. A unit test checks every model's gradients against finite differences.
- **Metrics:** AUC, log-loss, Brier score and expected calibration error.

## Results (`python run.py`, about 7 minutes on a laptop CPU)

![AUC by model](figures/model_auc.png)

| Model (40 held-out matches, 44,540 decision points) | AUC | Log-loss | Brier | ECE |
| --- | ---: | ---: | ---: | ---: |
| Base rate | 0.500 | 0.370 | 0.1067 | 0.005 |
| Rule: own ball in the final third | 0.609 | 0.373 | 0.1069 | 0.052 |
| Logistic regression | 0.693 | 0.345 | 0.1005 | 0.011 |
| Decision tree | 0.686 | 0.345 | 0.1001 | 0.006 |
| Random forest | 0.695 | 0.344 | 0.1003 | 0.017 |
| **Gradient boosting** | **0.709** | **0.337** | **0.0981** | 0.009 |
| MLP | 0.693 | 0.344 | 0.1003 | 0.006 |
| 1-D CNN | 0.685 | 0.347 | 0.1012 | 0.008 |
| LSTM | 0.701 | 0.341 | 0.0994 | 0.010 |
| GRU | 0.700 | 0.341 | 0.0995 | 0.009 |
| Transformer | 0.698 | 0.341 | 0.0994 | **0.002** |

- **The LSTM can smell it, a bit.** Among the neural models, the recurrent ones (LSTM 0.701, GRU 0.700) and the transformer (0.698) beat the MLP and CNN. Order matters, and attention gives the best-calibrated probabilities.
- **But gradient boosting beats them all (0.709).** On tabular event features, a boosted tree that can see all 270 inputs at once still wins. The deep models would need more than one season of data, or richer inputs such as freeze-frames, to pull ahead.
- **Everything is far from certain.** An AUC around 0.70 means the next 30 seconds of a football match are mostly unpredictable from the last ten events.
- **Boxing Day 2015:** the LSTM's AUC per match ran from 0.65 (Bournemouth 0-0 Palace) to 0.74 (Stoke 2-0 Man United) (`figures/boxing_day_timeline.png`).

## Limitations

- Event data only: no tracking or freeze-frames, so off-ball runs are invisible.
- One season, one league, and 2015/16 at that. The patterns are of their time.
- The neural models are small (32–64 units) and trained for 6 epochs on a CPU, so bigger isn't tested here.

## Rebuild

```
git clone --filter=blob:none --sparse https://github.com/statsbomb/open-data   # add data/matches/2/27.json and those events
python prepare.py path/to/open-data
python run.py && pytest
```

Data: StatsBomb open data (free, with attribution). Code: MIT.
