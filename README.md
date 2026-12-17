![Bandit Lab — Three machines with win probabilities of 20%, 70%, and 40%](docs/bandit-lab-three-arms.png)

# Bandit Lab and the Multi-Armed Bandit

How can an agent learn which machine pays out most often when it can only try one at a time?

**You have 100 turns and three machines. Which one would you try next?**

Each turn, pick one machine. A win earns **1 point**. A loss earns **0**. You only see the result of your own choice. Your goal is to collect as many points as possible.

[How it works](#how-it-works) · [See the results](#what-happened) · [Try the simulator](#try-the-simulator) · [Run the code](#run-the-simulation) · [Learn Q-values](#estimating-action-values) · [Experiments](#explore-the-experiments) · [Tests](#reproduce-results-and-run-tests)

You can follow the examples without installing anything. To try it yourself, use the desktop simulator or play 30 turns in the terminal.

## How it works

The banner shows you the answer, but the player starts with no information. Each machine has ten lights. Seven lights on B mean a 70% chance of winning **on every turn**. The lights describe the odds. They do not count down after a win.

Imagine you try **C** first and win. Do you stick with it or give **A** and **B** a chance?

| Machine A | Machine B | Machine C |
| :---: | :---: | :---: |
| 20% | **70%** | 40% |
| About 2 wins in 10 | About 7 wins in 10 | About 4 wins in 10 |

B gives you the best chance on each turn. It can still lose several times in a row. Winning once on C tells you very little about how it compares with B.

In reinforcement learning, the player is the **agent**. Each machine is an **arm**, one try is a **pull**, and the point you earn is the **reward**. Bandit Lab lets a computer play using different rules.

| Strategy | What would it do after that first win on C? |
| --- | --- |
| **Random** | Give all three machines an equal chance on the next turn. |
| **Greedy** | Keep choosing C. It has the only positive score so far. |
| **Epsilon-greedy** | Usually choose C, but sometimes try a random machine. This gives it a chance to discover B. |

Trying a machine to learn more is **exploration**. Choosing the one that looks best so far is **exploitation**. The setting **ε** (epsilon) controls how often the agent explores. At ε = 0.10, it makes a random choice about once every ten turns. That choice can include the current favorite.

## What happened?

We let each strategy play 100 games of 10,000 turns. Each game started with a fresh agent.

| Strategy | Average win rate | Average wins per game |
| --- | ---: | ---: |
| Random | 43.32% | 4,332 |
| Greedy | 55.10% | 5,510 |
| **Epsilon-greedy (ε = 0.10)** | **67.23%** | **6,723** |

**Occasionally trying other machines earned about 1,213 extra wins per game** compared with always sticking to the current favorite.

![Win rates across 100 games per strategy. Greedy results cluster near 20%, 40% and 70%.](results/algorithm_comparison.png)

### Why the average can be misleading

Each dot is one game. The diamond marks the average. Notice the three groups of dots in the Greedy row. They line up with the machines' three win probabilities. Whichever machine wins first keeps getting picked, so a lucky start can make Greedy look great in a single game.

## Try the simulator

![Bandit Lab after 150 turns. B has been tried 121 times, with an estimated win rate of 71.9%.](results/simulator.png)

**Read the screen above.** The agent chose B on 121 of 150 turns. The label **Q = 0.719** means it won 71.9% of its tries on B. The overall win rate is lower, 64.7%, because it includes all three machines.

1. Choose **Greedy** and click **Step** until you see the first win. Watch which arm gets picked next.
2. Click **Resume**. After about 100 turns, click **Pause**. Did the agent ever try all three arms?
3. Click **Reset**, choose **Epsilon-greedy**, and leave ε at **0.10**. Watch whether the agent changes its favorite.

The dashed lines show the real chances of winning. You can see them, but the agent learns only from its rewards.

### Launch on Windows

Tested on Windows with Python 3.11.

Install Python 3.11, download and unzip this repository or clone it, and open PowerShell in the project folder. Run these commands once to create a separate Python environment, install the packages, and open the app.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe simulator.py
```

For later sessions, run only the last command. For the examples below, replace `python` with `.\.venv\Scripts\python.exe` if the environment is inactive.

### Simulator controls and live scores

- **Speed** adjusts how fast the simulation runs, from 1 to 5,000 pulls per second. Faster settings group pulls into batches.
- **ε** changes the exploration probability in Epsilon-greedy mode. Linear and Exponential decay reduce it automatically.
- **Best arm %** shows how often the agent picked B. **Regret** estimates how many wins it gave up by choosing A or C.
- **Reset** clears the current game and unlocks the strategy menu. Games stop after 10,000 turns. The saved experiment files stay unchanged.

## Run the simulation

For a quick 30-turn game, run any one of these commands from the project folder. This terminal demo needs only Python.

```sh
python main.py                 # Greedy by default
python main.py --agent random  # Random baseline
python main.py --agent epsilon-greedy  # Default epsilon of 0.1
python main.py --agent epsilon-greedy --epsilon 0.25
```

On Windows, you can also run the demo directly in an existing virtual environment.

```powershell
.\.venv\Scripts\python.exe main.py
```

## Inside the learning loop

A **policy** is the rule the agent follows when it picks a machine. All five simulator modes use the same basic loop. The policy changes which arm gets the next turn.

```text
Choose an arm  →  Pull it  →  Observe 0 or 1  →  Update its score
      ↑                                               │
      └────────────────── Next turn ───────────────────┘
```

| Part | Meaning in this game | Where to look |
| --- | --- | --- |
| Environment | The three machines and their hidden odds | [bandit.py](bandit.py) |
| Agent | The player that chooses a machine | [agents.py](agents.py) |
| Action | A choice of A, B, or C | [main.py](main.py) |
| Reward | The outcome of one pull | [bandit.py](bandit.py) |
| Q-value | The agent's estimate of how often that arm wins | [agents.py](agents.py) |

The machines keep the same odds throughout the game. Pulling A today does not change B's chances tomorrow. What changes is the agent's knowledge.

### How actions select arms

```python
from bandit import MultiArmedBandit

env = MultiArmedBandit([0.2, 0.7, 0.4])
reward = env.pull(1)  # Try arm B once.
```

| Action | Arm | Win probability |
| ---: | --- | ---: |
| 0 | A | 20% |
| 1 | B | 70% |
| 2 | C | 40% |

[MultiArmedBandit](bandit.py) creates one Bandit per probability. The available actions are integers from 0 through `env.num_arms - 1`. Each pull returns only the selected arm's reward. An agent can use that feedback without knowing the probabilities.

For arm B, a random draw below 0.7 earns 1. Any other draw earns 0. This is a Bernoulli reward, so adding up rewards gives the number of wins.

### Greedy agent

The greedy agent selects an arm with the highest current Q. It chooses uniformly among tied leaders. All three estimates start at zero, so every arm has an equal chance on the first pull.

Try running the demo several times. Which machine gets the first win? With these binary rewards and zero initial values, **the first winning arm gets every remaining pull**. For example, if C wins once and then loses twice, its estimate drops to 1/3. A and B still have estimates of zero. Even though B has the highest true probability, the agent keeps choosing C.

### Epsilon-greedy agent

On each pull, the agent explores with probability ε by choosing uniformly from all arms. Otherwise, it uses the greedy rule, including random tie-breaking. Both paths update the selected arm's Q estimate.

With ε = 0.1 and B as the sole leader, B has a 90% chance of selection through exploitation plus a 10% × 1/3 chance through exploration. That gives B about **93.33%** overall. A and C each get about 3.33%. In a short run, some arms may still go untried.

Try `--epsilon 0` for pure greedy selection or `--epsilon 1` for uniform random selection.

### Random agent

In [main.py](main.py), the agent knows only how many arms are available.

```python
from agents import RandomAgent
from bandit import MultiArmedBandit

env = MultiArmedBandit([0.2, 0.7, 0.4])
agent = RandomAgent(env.num_arms)
action = agent.select_action()
reward = env.pull(action)
agent.update(action, reward)
```

Each arm has a 1 in 3 chance of selection on every pull. The same arm can be selected twice in a row. Even after a win, the agent keeps those odds unchanged.

The expected reward per pull is (0.2 + 0.7 + 0.4) / 3, or about 0.433. Over 30 pulls, that gives **13 wins on average**. Individual runs vary. This gives us a baseline for comparing agents that learn from rewards.

### Estimating action values

For each arm, keep two numbers. **N** counts how often you tried it. **Q** estimates the average reward for that arm. If B won 6 times in 9 pulls, its Q is 6 ÷ 9, or about 0.667. Pulls of A and C do not enter that calculation.

$$
Q_{\mathrm{new}} = Q_{\mathrm{old}} + \frac{R - Q_{\mathrm{old}}}{N}
$$

Here, **R** is the latest reward and **N** includes the latest pull. The difference between the reward and the old estimate tells us which direction to move. Dividing by N makes each new observation matter less as evidence accumulates.
After each pull, the agent increments that arm's count and updates only its estimate.

```python
self.counts[action] += 1
n = self.counts[action]
self.q_values[action] += (reward - self.q_values[action]) / n
```

Suppose arm B returns 1, 0, then 1. Pulls of A or C between these observations have no effect on B.

| Pulls of B | Reward | Updated Q for B |
| ---: | ---: | ---: |
| 1 | 1 | 1.0000 |
| 2 | 0 | 0.5000 |
| 3 | 1 | 0.6667 |

On the third pull, the old estimate was 0.5. The new reward was 1. The update adds (1 − 0.5) ÷ 3, giving 0.6667. Counting the two wins in three tries gives the same answer. This lets the agent update its estimate without saving every reward.

With binary rewards, Q equals the observed win rate expressed as a fraction. The demo prints both so you can check the incremental calculation against wins divided by attempts. An untried arm displays `N/A`. All three agents update Q. Greedy and epsilon-greedy use it to choose actions.

## Explore the experiments

A **run** is a fresh game. A **checkpoint** is a moment when we record the score during that game. For example, the 100-turn and 1,000-turn scores come from the same game. Starting over 100 times helps us see whether a strategy depends on a lucky first win.

| Question | Experiment |
| --- | --- |
| Can ten pulls tell us the true odds? | [Probability convergence](#probability-convergence-experiment) |
| Which strategy earns more points? | [Training and reward tracking](#training-and-reward-tracking) |
| How do the agents change over time? | [Performance charts](#performance-visualization) |
| What happens when we change ε? | [Eight fixed settings](#epsilon-parameter-experiment) |
| When should we explore? | [Epsilon decay](#epsilon-decay-experiment) |

### Probability convergence experiment

**Why does a 70% machine sometimes win 8 times out of 10?**

The original single-arm experiment focuses on a machine with a 70% chance of winning.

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

### Training and reward tracking

**How do we measure learning and missed opportunities?**

Run `python simulation.py` from the project root to regenerate both CSV files. Each policy starts fresh 100 times, with 10,000 pulls per run. Each run has its own reproducible seed. The evaluator uses the true probabilities to score decisions. Agents receive only their chosen arm's reward.

| Policy | Mean wins per run | Win rate | B selected | Mean cumulative regret |
| --- | ---: | ---: | ---: | ---: |
| Random | 4,331.61 | 43.32% | 33.30% | 2,667.15 |
| Greedy | 5,510.25 | 55.10% | 58.00% | 1,500.20 |
| Epsilon-greedy (ε = 0.1) | 6,723.16 | 67.23% | 93.13% | 273.59 |

- [Training history](results/training.csv) averages each metric across 100 runs at the same pull number. Cumulative reward counts wins so far. Average reward divides wins by pulls. Optimal action percentage tracks how often the agent selected B.
- [Individual runs](results/runs.csv) records the seed and final metrics for each run. Compare greedy runs to see how the first win affects later choices.
- Cumulative regret sums the gap between the best win probability and the selected arm's probability (pseudo-regret). Choosing A adds 0.5, B adds 0, and C adds 0.3, regardless of the actual reward.
- The Q columns track each arm's running estimate. Untried arms retain their initial zero in the CSV averages. This explains why greedy's mean Q for B is well below 0.7.

In this experiment, epsilon-greedy earned the most reward. Its final mean estimates for A, B, and C were 0.198, 0.700, and 0.398.

### Performance visualization

Run these commands from the repository root to rebuild the six charts from the saved CSVs. To generate fresh data first, run `python simulation.py`.

```sh
python -m pip install -r requirements.txt
python visualization.py
```

#### Reward over time

![Mean cumulative wins over 10,000 pulls](results/cumulative_reward.png)

![Running win rate by policy](results/average_reward.png)

The first chart counts wins. The second divides wins by pulls so far. On a log scale, each labeled step represents ten times as many pulls, making the early changes easier to see.

#### Action choices and regret

![Epsilon-greedy selects B on 93.13% of pulls](results/optimal_action_pct.png)

![Cumulative regret grows most slowly for epsilon-greedy](results/cumulative_regret.png)

Suppose you pick A and win. Your score goes up by one point. Regret also goes up by 0.5 because the chance of winning was 0.2 on A and 0.7 on B. If you pick B and lose, the reward is zero and the regret for that decision is also zero. The score tells you what happened. Regret measures the cost of the choice given the odds.

Even when B leads, exploration sometimes selects A or C. This explains why regret continues to grow for epsilon-greedy.

#### What the agents learned

![Mean Q estimates for arms A, B and C compared with their true probabilities](results/q_value_convergence.png)

Here the colors identify arms within each panel. Random estimates all three probabilities accurately while continuing to sample uniformly. Epsilon-greedy also learns all three and uses those estimates to favor B.

### Epsilon parameter experiment

Epsilon is a **hyperparameter**, a setting we choose before training. A **sweep** means repeating the same experiment with several values of that setting. At ε = 0.05 the agent explores about five times in 100 pulls. It may choose its favorite even on those five turns.

How much exploration pays off when the agent has only 100 pulls? What changes after 10,000?

Run `python -m experiments.epsilon_sweep` from the repository root. The [experiment](experiments/epsilon_sweep.py) tests eight fixed exploration rates on the same three arms. Each setting gets 100 fresh runs with distinct seeds. The three checkpoints come from the same runs, totaling eight million pulls.

![Win rates at three checkpoints for each exploration probability](results/epsilon_sweep.png)

| ε | 100 pulls | 1,000 pulls | 10,000 pulls | Final mean regret |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 51.79% | 52.23% | 52.27% | 1,780.26 |
| 0.01 | 48.82% | 60.13% | 68.52% | **138.69** |
| 0.05 | 57.94% | **66.57%** | **68.54%** | 155.47 |
| 0.10 | 59.19% | 66.38% | 67.24% | 273.94 |
| 0.20 | **61.73%** | 64.23% | 64.67% | 535.82 |
| 0.30 | 58.22% | 61.87% | 61.85% | 805.84 |
| 0.50 | 54.83% | 56.48% | 56.70% | 1,333.70 |
| 1.00 | 44.39% | 43.20% | 43.30% | 2,667.39 |

At 100 pulls, ε = 0.20 had the highest mean win rate. Extra exploration gives the agent more chances to discover B early. Once B leads, continued exploration can cost wins.

At 10,000 pulls, ε = 0.05 and 0.01 were too close to rank confidently. Their observed gap was about 0.02 percentage points, compared with a standard error of about 0.19 points for the difference. The chart shows one standard error on either side of each mean. Regret uses true probability gaps, so its ranking can differ from observed wins.

Download the [summary](results/epsilon_summary.csv) or inspect [individual runs and seeds](results/epsilon_runs.csv). The sweep uses different seeds from the three-policy comparison above.

### Epsilon decay experiment

Imagine having about 500 chances to explore over 10,000 turns. **Fixed** spreads them evenly. **Linear** lowers the chance of exploring by the same amount each turn. **Exponential** lowers it quickly at first and then more slowly. The agent flips a new weighted coin on every turn, so the exact number varies.

Run `python -m experiments.epsilon_decay` to reproduce the [experiment](experiments/epsilon_decay.py). Each schedule gets 100 independent runs of 10,000 pulls. All three use an average ε of 5%, giving 500 expected exploration decisions per run. The actual count varies, and exploration can select the leading arm.

![Exploration probabilities and win rates at three checkpoints](results/epsilon_decay.png)

| Schedule | First to last ε | 100 pulls | 1,000 pulls | 10,000 pulls | Final mean regret |
| --- | --- | ---: | ---: | ---: | ---: |
| Fixed | 5% throughout | 57.21% | **66.67%** | 68.48% | 151.62 |
| Linear | 9% to 1% | 58.27% | 66.22% | 68.55% | 147.60 |
| Exponential | About 21.7% to 1% | **61.36%** | 65.04% | **68.66%** | **137.98** |

The percentages at each checkpoint are mean win rates since the first pull. The exponential schedule uses a shifted exponential curve with decay factor 5 over the full run. It spends about 173 expected exploration decisions in the first 1,000 pulls, compared with 50 for fixed. That helped it find B early but cost wins while it continued exploring.

At 10,000 pulls, exponential led fixed by about 18 wins per run. The gap was small, and the ranking changed at 1,000 pulls. These results apply to these schedules and arm probabilities. Error bars show one standard error across runs.

See the [summary](results/decay_summary.csv) and [individual checkpoints with seeds](results/decay_runs.csv).

## What to remember

Random can estimate the odds accurately and still earn few points because it ignores those estimates. Greedy uses its estimates immediately, so one early win can decide the entire game. Epsilon-greedy keeps giving the other arms a chance. How much exploration helps depends on how many turns you have.

## Reproduce results and run tests

The repository includes the [saved data and figures](results/). Run the commands below from the project root with the virtual environment active. Each experiment replaces its own output files. The desktop simulator and terminal demo leave them untouched.

| Command | Purpose |
| --- | --- |
| `python -m experiments.probability_convergence` | Track one arm over 100,000 pulls |
| `python simulation.py` | Generate the three-policy training history and run summaries |
| `python visualization.py` | Build six charts from the training CSVs |
| `python -m experiments.epsilon_sweep` | Test eight fixed exploration rates |
| `python -m experiments.epsilon_decay` | Compare three schedules with equal expected exploration |
| `python -m unittest discover -s tests` | Check the environment, policies, metrics, schedules, desktop controls, and saved results |

The experiments record their seeds so runs can be repeated. Interactive sessions use fresh randomness. All comparisons assume independent binary rewards and constant arm probabilities. The strongest schedule can change with the number of pulls or the environment.

[Back to top](#bandit-lab-and-the-multi-armed-bandit)
