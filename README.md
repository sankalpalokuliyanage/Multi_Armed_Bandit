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

## Probability convergence experiment

Run the program a few times. You might see `Total wins: 6/10` on one run and `Total wins: 8/10` on another. A 70% chance of winning means seven wins **on average** over repeated batches of ten pulls.

The [experiment](experiments/probability_convergence.py) tracks one continuous run. After each pull, it divides the total wins so far by the number of pulls. Run these commands from the repository root to install the plotting dependencies and recreate the graph.

```sh
python -m pip install -r requirements.txt
python -m experiments.probability_convergence
```

![The running win rate fluctuates early and settles near the dashed 70% line.](results/probability_convergence.png)

Each step between labeled ticks on the horizontal axis represents ten times as many pulls. The dots mark the five checkpoints from the run with random seed 42.

| Pulls | Wins so far | Observed win rate |
| ---: | ---: | ---: |
| 10 | 8 | 80% |
| 100 | 74 | 74% |
| 1,000 | 692 | 69.2% |
| 10,000 | 7,023 | 70.23% |
| 100,000 | 70,012 | 70.012% |

This illustrates the **law of large numbers**. With independent pulls at a fixed probability, the running win rate tends toward that probability. It can still move away from 70% for a while. Change the seed in the experiment to see a different path.

## Next steps

- Give each arm a different win probability.
- Estimate each arm's average reward from past pulls.
- Compare random, greedy, and epsilon-greedy strategies by tracking cumulative reward.
