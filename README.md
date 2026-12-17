# Multi-Armed Bandit

How can an agent learn which machine pays out most often when it can only try one at a time?

This reinforcement learning project starts with **one machine**, also called an *arm*. The current simulation pulls it 10 times and prints each reward and the total number of wins. Choosing between multiple arms comes later.

## Run the simulation

From the repository root, run the following command in a terminal with Python 3 installed. The simulation uses only the Python standard library.

```sh
python main.py
```

If you already have a virtual environment named `.venv` on Windows, you can use it directly in PowerShell.

```powershell
.\.venv\Scripts\python.exe main.py
```

## How a pull works

In [main.py](main.py), these two settings control the experiment.

```python
machine = Bandit(probability=0.7)
pulls = 10
```

Each call to [`machine.pull()`](bandit.py) draws a fresh random number between 0 (inclusive) and 1 (exclusive).

| Random draw | Reward | Probability |
| --- | --- | --- |
| Below 0.7 | 1 (win) | 70% |
| 0.7 or above | 0 (loss) | 30% |

This is a **Bernoulli reward**. The machine pays either 0 or 1, so the total reward equals the number of wins.

## Try an experiment

Run the program a few times. You might see `Total wins: 6/10` on one run and `Total wins: 8/10` on another. A 70% chance of winning means seven wins **on average** over repeated batches of ten pulls.

Change `pulls` in `main.py` to 100, then 1,000. Divide the total wins by the number of pulls to get the observed win rate. With more pulls, the rate tends to settle near 0.7, though it can move farther away on any individual run.

## Next steps

- Give each arm a different win probability.
- Estimate each arm's average reward from past pulls.
- Compare random, greedy, and epsilon-greedy strategies by tracking cumulative reward.
