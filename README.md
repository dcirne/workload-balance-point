# Workload Balance Point

The model behind ["Chasing Bottlenecks: Where Does Value Go When Technology Makes Everyone Faster?"](https://dalmocirne.com/chasing-bottlenecks-where-does-value-go-when-technology-makes-everyone-faster/), Part 2 of the _New Era of Work_ series by [Dalmo Cirne](https://dalmocirne.com).

The model follows a team and its workload as they settle into balance. Work arrives, people finish it, and the money from finished work pays for the people. Staffing changes once per sprint. The script shows how sprint length, fatigue, and attrition decide whether a team settles or swings, and what happens to headcount when AI makes everyone faster.

Every value is an illustrative choice, not a measurement. Time runs in weeks.

## Quick start

You need Python 3 with `numpy` and `matplotlib`. Use either `pip` or `uv`.

With `pip`:

```bash
pip install numpy matplotlib
python3 workload_balance_point.py
```

With `uv`, one command installs what's needed and runs the script:

```bash
uv run --with numpy --with matplotlib workload_balance_point.py
```

The run takes a few seconds. It prints a plain-English summary and writes charts, data, and a copy of the summary to the `output` directory.

## Change the settings

Every setting sits in the CONFIG block at the top of `workload_balance_point.py`. Each line gives the setting's meaning, its units, and its default. Change any value, save the file, and run it again with the same command.

| Setting | Symbol | Default | Description |
|:---:|:---:|---:|:---|
| `SPRINT_WEEKS` | $\Delta t$ | 2 | Sprint length in weeks: how often staffing decisions are made |
| `WORK_BEGETS_WORK` | $r$ | 1.5 | New work generated per open assignment per week when the backlog is small |
| `PRODUCT_SCOPE` | $K$ | 125 | Full capacity: most open assignments the product or market can hold |
| `OUTSIDE_WORK` | $i_0$ | 0.5 | Assignments arriving each week regardless of the backlog |
| `PRODUCTIVITY` | $p$ | 0.03 | Completions per worker per open assignment per week |
| `REVENUE_PER_ASSIGNMENT` | $v$ | 2,200 | Dollars of revenue from one finished assignment |
| `COST_PER_WORKER_WEEK` | $\kappa$ | 3,000 | Fully loaded weekly cost of one worker, in dollars |
| `FUNDING_HORIZON` | $H$ | 25 | Weeks of pay set aside before adding a hire |
| `ATTRITION` | $d$ | 0.004 | Share of workers who quit each week, about 19 percent a year |
| `COMFORT_LOAD` | $c$ | 3 | Open assignments per worker a team carries without strain |
| `FATIGUE_GAIN` | $\alpha$ | 0.05 | How fast fatigue builds above the comfort load |
| `FATIGUE_RECOVERY` | $\beta$ | 0.25 | Share of fatigue that fades each week |
| `SLACK_RECOVERY` | $\rho$ | 0 | Extra recovery when the load is below the comfort load |
| `FATIGUE_QUITS` | $\gamma$ | 0.01 | Extra share of workers who quit each week at full fatigue |
| `FATIGUE_DRAG` | $\delta$ | 0.5 | Share of productivity lost at full fatigue |
| `AI_MULTIPLIER` | $m$ | 2.5 | Productivity multiplier in the AI scenarios |
| `SHORTFALL` | | 0.30 | How far below its balance headcount the team starts in the shock test |
| `SPRINT_LENGTHS_TO_TEST` | | 1, 2, 4, 8, 16, 26 | Sprint lengths, in weeks, used for the shock test and the AI scenarios |

Revenue, cost, and funding horizon together set how many hires one finished assignment pays for: $\eta = v / (\kappa \, H)$.

## What it writes

Everything goes to `output/`:

- `summary.txt`: the summary printed on screen, including a rerun at higher attrition.
- `1_shock_test.png`: workers and fatigue after the team starts short, at each tested sprint length.
- `2_sprint_length.png`: long-run headcount for sprint lengths from 0.5 to 52 weeks.
- `3_ai_scenarios.png`: workers and throughput as AI raises productivity.
- `runs/*.csv`: one row per sprint for each run, with backlog, workers, fatigue, load, new work, completions, throughput, revenue, payroll, and operating profit.

## The equations

The essay's appendix, "Appendix: Workload Balance Point," walks through the model one piece at a time. Here are the equations themselves, for reference.

### The state of the team

At the start of sprint $s$, five variables describe where the team stands: $s$, the sprint number (0, 1, 2, …); $a_s$, open assignments (the backlog); $w_s$, workers on the team; $f_s$, average team fatigue, from 0 (fresh) to 1 (fully exhausted); and $\Delta t$, the sprint length in weeks.

### Assignments

Within a sprint, work flows continuously. Starting from $a(0) = a_s$, the backlog moves according to

$$
\frac{da}{dt} = r \, a \left(1 - \frac{a}{K}\right) + i_0 - p_{eff} \, a \, w_s, \qquad a_{s+1} = a(\Delta t)
$$

where $a(t)$ is open assignments $t$ weeks into the sprint. Assignments completed during the sprint are

$$
C_s = p_{eff} \, w_s \int_0^{\Delta t} a(t) \, dt
$$

Because headcount and fatigue stay fixed inside a sprint, both $a(t)$ and its integral $C_s$ have closed-form solutions, so the model needs no small time steps.

### Workers

$$
w_{s+1} = w_s + \eta \, C_s - \Delta t \left(\frac{1}{H} + d_{eff}\right) w_s, \qquad \eta = \frac{v}{\kappa \, H}
$$

The company hires out of its operating profit and cuts when it incurs losses.

### Fatigue

$$
f_{s+1} = \overline{f} + (f_s - \overline{f}) \, e^{(-k \, \Delta t)}, \qquad f_{s+1} \in [0, 1]
$$

where

$$
\overline{f} = \frac{\alpha \, \max(0, L_s - c)}{k}, \qquad k = \beta + \rho \, \max(0, c - L_s), \qquad L_s = \frac{\int a(t) \, dt}{\Delta t \, w_s}
$$

$L_s$ is the sprint's average load (open assignments) per worker, and $\overline{f}$ is the fatigue level the sprint's load would hold the team at if it lasted.

### How fatigue feeds back

$$
p_{eff} = p \, m \, (1 - \delta \, f_s), \qquad d_{eff} = d + \gamma \, f_s
$$

### The balance point

With no fatigue ($f = 0$), the team holds steady when the backlog and the headcount stop changing. The balance point is the same at every sprint length:

$$
a^\ast = \frac{1/H + d}{\eta \, p \, m} = \frac{\kappa \, (1 + d \, H)}{v \, p \, m}, \qquad w^\ast = \frac{r \, (1 - a^\ast/K) + i_0/a^\ast}{p \, m}
$$

## License

This project is released under the MIT License. See the `LICENSE` file for the full text.
