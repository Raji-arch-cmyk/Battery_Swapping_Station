# Automated Battery-Swapping Cabinet Simulation

Research prototype for the study:

> **Scenario-Based Simulation of Battery Inventory and Charging Capacity for
> Multi-Type Electric Motorcycle Battery-Swapping Stations Under Varying
> Demand in Daet, Camarines Norte**

This is an **automated battery-swapping cabinet** model, similar in operating
concept to a Gogoro GoStation. It is **not** a parking-and-charge station:
customers do not wait for their returned battery to recharge.

## Key research question

**How do battery inventory levels and internal charging capacity affect the
availability of compatible charged batteries, successful battery swaps, and
unmet customer demand under low, normal, and high demand scenarios?**

## Run the simulation

Open a terminal in this folder and run:

```bash
cd /home/harvey/Desktop/Battery_Swapping_Station
source .venv/bin/activate
streamlit run app.py
```

Open `http://localhost:8501` in your browser. **Results appear in the browser,
not in the terminal.** The terminal only shows the local URL and server logs.

Use the sidebar to edit the number of battery types, operating hours, customer
exchange time, exchange ports, minimum ready charge level, storage compartments,
ready inventory, arrival rates, active charging slots, full charge durations,
battery capacities, demand scenario, seed, and replication count. The simulation
reruns automatically when inputs change. Use **Run again** to repeat the same
configuration.

The dashboard has four tabs:

- **Results** — BAR, unmet demand, CCU, charging queues, ready-stock share,
  storage utilization, per-type tables, charts, scenario comparison, and CSV
  downloads.
- **2D Simulation** — Play/Pause and slider replay of one SimPy event log,
  showing exchange ports, ready stock, charging slots, and the data behind the
  view.
- **Parameters** — current inputs with provenance and a CSV download.
- **Validation** — automated verification checks and model identities.

## Project files

```text
Battery_Swapping_Station/
├── app.py              # Streamlit dashboard and 2D presentation only
├── simulation.py       # SimPy engine, metrics, checks, and CSV helpers
├── test_simulation.py  # pytest suite for the engine
├── requirements.txt    # Python dependencies
├── README.md           # this file
└── .venv/              # virtual environment (already installed)
```

`simulation.py` has no Streamlit or Plotly imports. It can be imported
separately for batch runs or tests:

```bash
source .venv/bin/activate
python -m pytest -q
```

## Data-integrity notice

All default numerical inputs are **preliminary testing assumptions**, not
observed values from Daet. They must not be reported as empirical findings.
Parameters are labelled `Assumed`, `Literature-based`, `Observed`, or `Verified`;
imported values are never automatically promoted to `Verified`. Battery
capacities are placeholders until manufacturer specifications are supplied.

## Cabinet model

Customer workflow:

1. A customer arrives at the cabinet.
2. The customer requests a compatible battery type.
3. The system checks ready-to-swap charged inventory for that type.
4. If available, one battery is reserved atomically and exchanged for the
   customer's depleted battery at an automated port.
5. The customer departs after the exchange transaction.
6. The returned depleted battery enters the internal battery management system.
7. If no compatible ready battery is available, the demand is recorded as unmet.

Internal cabinet workflow:

1. Compartments store ready, reserved, exchanging, queued, and charging
   batteries.
2. Returned batteries are assigned to available type-specific charging slots.
3. When all charging slots are occupied, a battery charging queue forms.
4. Charging completes when the battery reaches the configurable minimum ready
   charge level.
5. The battery becomes ready-to-swap inventory again.

Important distinctions:

- Customers never wait for their own battery to recharge.
- Storage compartments are not the same as active charging slots.
- Customer transaction time is modelled separately from battery charging time.
- Customer queues exist only when exchange ports are saturated.
- Internal battery charging queues are essential when charging capacity is
  limited.
- Battery compatibility is maintained by type.
- The minimum acceptable charge level is configurable.

## Default assumptions

Global settings:

| Setting | Default |
|---|---:|
| Operating day | 8:00 AM–8:00 PM (12 hours) |
| Automated exchange ports | 1 |
| Customer exchange time | 5 minutes |
| Minimum ready charge level | 80% |
| Total storage compartments | 45 |
| Total active charging slots | 6 |

Per-type settings:

| Parameter | Type A | Type B | Type C |
|---|---:|---:|---:|
| Initial ready inventory | 12 | 10 | 8 |
| Storage compartments | 18 | 15 | 12 |
| Arrival rate/hour | 2.5 | 1.5 | 1.0 |
| Charging slots | 2 | 2 | 2 |
| Full charge duration | 2 h | 2.5 h | 3 h |
| Battery capacity | 1 kWh | 1 kWh | 1 kWh |

Primary demand scenarios are low 0.5x, normal 1.0x, and high 1.5x; peak 2.0x
is retained as a stress case.

## Metrics

For battery type `i`:

- `Ii(t) = Ii(0) - Si(t) + Ri(t)`, with `Ii(t) >= 0`
- `0 <= Bci(t) <= Ci`
- Ready time = full charge duration x minimum ready charge level
- `BAR = Si / Di x 100`, reported as zero when demand is zero
- `U = sum Ui`, reported as unmet demand
- `CCU = occupied charging time / (Ci x H) x 100`

Storage utilization and ready-stock share show whether the cabinet maintains
enough compatible charged inventory. The charging queue length shows the effect
of limited internal charging capacity.

## Verification versus validation

The **Validation** tab checks the implementation against the model
specification: battery conservation, storage capacity, nonnegative counters,
arrival accounting, exchange-port capacity, charging capacity, transaction and
charging durations, lost-demand accounting, and closing behavior. It does
**not** establish empirical validity, which requires independently collected
operational data.
