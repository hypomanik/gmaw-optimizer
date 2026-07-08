<div align="center">

# ⚡ GMAW Robust Weld Optimizer

### A physics‑informed, machine‑learning decision engine for Gas Metal Arc Welding

*Balance metallurgical physics, a defect‑prediction model, and the real dollar cost of quality — then find the fastest weld you can safely afford.*

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Standard](https://img.shields.io/badge/Welding%20Code-AWS%20D1.1-0A66C2)](https://www.aws.org/)
[![Status](https://img.shields.io/badge/Status-Phases%201–5%20complete-2ea44f)]()

</div>

---

## 📖 Overview

**GMAW Robust Weld Optimizer** turns a welding engineer's three dials — **voltage (V)**, **current (I)**, and **travel speed (v)** — into a defensible, money‑aware operating decision for **ASTM A36 carbon steel (10 mm plate, ER70S‑6 wire)**.

It does this by fusing three worlds that are usually kept in separate spreadsheets:

| Layer | Question it answers | Engine |
|-------|--------------------|--------|
| 🔬 **Physics** | How much heat goes in, and how fast does the weld cool? | First‑principles thermal models (`physics_engine.py`) |
| 🤖 **Machine learning** | Given those parameters, how likely is a **defect**? | Trained classifier (`ml_pipeline.py`) |
| 💵 **Economics** | What does that defect risk actually **cost per meter**? | Cost‑of‑Quality model (`optimizer.py`) |

On top of that sits a **Pareto optimizer** (fastest weld vs. cheapest weld), a **Monte‑Carlo robustness simulator** (is this setting fragile on a real, jittery shop floor?), and an interactive **Streamlit dashboard** that ties it all together.

> **The central tension it quantifies:** welding *faster* lowers your per‑meter operating and inspection cost — but push travel speed past the stable process window and the predicted defect probability climbs. A single *escaped* defect reaching the customer is priced at **$54,000**, which can dwarf every throughput saving. This tool prices that trade‑off explicitly.

---

## ✨ Features

- **🔬 First‑principles physics engine** — net linear heat input and the Rosenthal/Rykalin 3‑D **t₈/₅ cooling time**, fully vectorized over pandas/NumPy, with explicit unit hygiene.
- **🤖 Physics‑informed ML** — Gaussian data augmentation on a scarce empirical dataset, physics‑derived features, and a benchmark of **Logistic Regression, Random Forest, and XGBoost** with leakage‑safe grouped splits.
- **💵 Cost‑of‑Quality (PAF) model** — a transparent Prevention/Appraisal/Failure decomposition that converts defect probability into **expected dollars per meter of weld**.
- **📈 Pareto decision engine** — an exhaustive, derivative‑free grid sweep (6,851 combinations) over the AWS D1.1 process box, returning the non‑dominated **speed vs. cost** frontier via an O(n log n) skyline sort.
- **🎲 Monte‑Carlo robustness** — floods a chosen optimum with 5,000 synthetic machine‑jitter neighbours and reports tail risk (**P95, P99, CVaR₉₅**) so you can tell a *robust* setting from a *fragile* one.
- **🖥️ Interactive Streamlit dashboard** — live financial sliders, an interactive Pareto picker, a risk histogram, and an editable **Draft WPS** with a live AWS D1.1 compliance gate.
- **🛡️ Standards‑aware** — every operating point is flagged against the **AWS D1.1** process window for 1.2 mm wire.

---

## 🏗️ Architecture

The project is built as five loosely‑coupled modules. The only hard dependency between them is the physics backbone — everything else is glue.

```mermaid
flowchart LR
    subgraph P2["Phase 2 · Foundation"]
        PE["physics_engine.py<br/>heat input · t₈/₅ cooling · AWS gate"]
        ML["ml_pipeline.py<br/>augment · features · train"]
    end
    subgraph P34["Phase 3 & 4 · Decision"]
        OPT["optimizer.py<br/>Cost of Quality · Pareto front"]
    end
    subgraph P5["Phase 5 · Robustness & UI"]
        ROB["robustness.py<br/>Monte Carlo fragility"]
        APP["app.py<br/>Streamlit dashboard"]
    end

    DATA[("gmaw_weld_data.csv<br/>20 empirical welds")] --> ML
    PE --> ML
    ML -->|"gmaw_quality_model.joblib"| OPT
    PE --> OPT
    OPT --> ROB
    PE --> ROB
    OPT --> APP
    ROB --> APP
    PE --> APP
```

**Data flow for one decision:** `(V, I, v)` → *physics* derives `Heat_Input_Q` + `t₈/₅` → *ML* predicts `P(defect)` → *economics* prices `Total_Expected_Cost_per_m` → *Pareto/Monte‑Carlo* turn that into a recommendation.

---

## 🔬 The Science

### 1. Net linear heat input — `calculate_heat_input(V, I, v)`

$$Q_{linear} = \frac{\eta \cdot V \cdot I}{v_{[mm/s]}} \quad \left[\frac{\text{J}}{\text{mm}}\right]$$

Arc power `V·I` (watts) is scaled by process efficiency **η = 0.80** and divided by travel speed. Travel speed is supplied in mm/min and converted to mm/s *inside* the function so callers never have to remember the conversion.

### 2. Cooling time t₈/₅ — `calculate_t85(V, I, v)`

The metallurgically critical 800 °C → 500 °C window governs the hardness and toughness of the heat‑affected zone. This uses the standard analytical **3‑D Rosenthal / Rykalin** solution for thick plates:

$$t_{8/5} = \frac{Q_{linear}}{2\pi k}\left(\frac{1}{500 - T_0} - \frac{1}{800 - T_0}\right) \quad [\text{s}]$$

### 3. AWS D1.1 compliance gate — `validate_aws_boundaries(V, I, v)`

A **non‑blocking** check (the dataset intentionally contains defects) that returns an `is_compliant` boolean against the known‑good window for 1.2 mm wire:

| Parameter | Lower | Upper |
|-----------|-------|-------|
| Voltage (V) | 24 V | 30 V |
| Current (I) | 200 A | 280 A |
| Travel speed (v) | 300 mm/min | 600 mm/min |

<details>
<summary><b>Material & process constants (<code>WeldConfig</code>)</b></summary>

| Symbol | Constant | Value |
|--------|----------|-------|
| η | Arc/process efficiency | 0.80 |
| — | Material | ASTM A36 carbon steel |
| h | Plate thickness | 10 mm |
| k | Thermal conductivity | 0.05 W/(mm·K) |
| Cₚ | Specific heat capacity | 480 J/(kg·K) |
| ρ | Density | 7.85 × 10⁻⁶ kg/mm³ |
| T₀ | Ambient / preheat temperature | 20 °C |

All constants live in a single **frozen dataclass** so they are grouped, type‑checked, and immutable at runtime.
</details>

---

## 🤖 The Machine‑Learning Pipeline

Because the empirical dataset is tiny (**20 measured welds**), the pipeline is engineered for scarce industrial data:

1. **Load & label** — parse the free‑text outcome column into a binary target (`is_defect`: `Pass` → 0, anything else → 1) plus a human‑readable defect category.
2. **Augment** — `augment_data` synthesises a physically‑plausible training set (~800 rows) by adding **3 % relative Gaussian noise** to V/I/v; each synthetic weld inherits its parent's label, and every original measurement is retained.
3. **Feature‑engineer** — `engineer_physics_features` streams V/I/v through the physics engine to add `Heat_Input_Q` and `t_8_5_cooling_time`. The final feature vector is:
   `[Current_A, Voltage_V, TravelSpeed_mm_min, Heat_Input_Q, t_8_5_cooling_time]`
4. **Train & benchmark** — Logistic Regression (`StandardScaler` + balanced), Random Forest (300 trees, depth 5), and XGBoost (250 rounds, depth 4). The best model is chosen by **F1**.
5. **Leakage‑safe splitting** — a `GroupShuffleSplit` keyed on `origin_id` guarantees synthetic siblings never straddle the train/test boundary (falling back to a stratified split only when a class has too few groups).
6. **Persist** — saves the enriched dataset, the model bundle (`gmaw_quality_model.joblib`), and diagnostic plots (confusion matrix + feature importance) into `artifacts/`.

---

## 💵 The Economics: Cost of Quality

`optimizer.py` implements the classic **COQ / PAF** decomposition, priced **per meter of weld** in USD:

```
Total Expected Cost = Control Costs      (always incurred)
                    + Failure Risk Costs (incurred in expectation)

Control  = Operating (running the cell) + Appraisal (NDT inspection)
Failure  = Internal (defect caught → rework) + External (defect escapes → penalty)
```

$$\text{TQC}_{/m} = \underbrace{\frac{C_{op}}{T} + \frac{C_{app}}{T}}_{\text{control}} + \underbrace{p \cdot CR\left(C_{if} + \frac{C_{down}}{T}\right)}_{\text{internal risk}} + \underbrace{p \cdot (1 - CR)\cdot C_{ef}}_{\text{external risk}}$$

where `T` = throughput (m/hr), `p` = ML defect probability, and `CR` = NDT catch rate.

<details>
<summary><b>Financial constants (<code>EconomicConfig</code>, USD)</b></summary>

| Constant | Meaning | Value |
|----------|---------|-------|
| `OPERATING_COST_PER_HR` | Fully‑burdened robotic cell rate | $105 / hr |
| `APPRAISAL_COST_PER_HR` | Phased‑array UT (NDT) rate | $165 / hr |
| `INTERNAL_FAILURE_COST_PER_M` | Rework material + labour | $393.70 / m |
| `INTERNAL_FAILURE_DOWNTIME_PER_HR` | Lost‑opportunity downtime | $200 / hr |
| `EXTERNAL_FAILURE_COST_PER_DEFECT` | OEM line‑stop penalty for an escaped defect | $54,000 / escape |
| `NDT_CATCH_RATE` | Fraction of defects inspection catches | 0.95 (⇒ 5 % escape) |

</details>

---

## 📈 Pareto Optimization

`find_pareto_front(ml_model)` resolves the two conflicting objectives — **minimize expected cost** vs. **maximize travel speed** — with a **dense parametric grid sweep** (chosen because the tree‑ensemble objective is non‑differentiable, so gradient solvers are inappropriate):

- **Search space:** V ∈ [24, 30] step 0.5 · I ∈ [200, 280] step 5 · v ∈ [300, 600] step 10 → **6,851 combinations**
- Every point is scored (defect probability) and priced (5‑column PAF breakdown), then reduced to the **non‑dominated set** with an O(n log n) skyline scan.

## 🎲 Monte‑Carlo Robustness

A single "optimal" point is only as good as your ability to *hold* it. `run_monte_carlo_simulation(...)` floods a chosen optimum with **5,000** synthetic neighbours drawn from real machine‑variation noise:

$$V \sim \mathcal{N}(V_{opt}, 0.5^2),\quad I \sim \mathcal{N}(I_{opt}, 5.0^2),\quad v \sim \mathcal{N}(v_{opt}, 15.0^2)$$

then re‑prices each one through the *identical* physics → ML → economics path. `summarize_monte_carlo` condenses the cloud into decision‑ready risk statistics — **mean, std, coefficient of variation (a fragility index), P05/P50/P90/P95/P99, and CVaR₉₅** (expected shortfall of the worst 5 %). A right‑skewed spread (`mean ≪ P95`) flags a setting sitting next to a metallurgical cliff.

---

## 🖥️ The Dashboard

`app.py` is a wide‑layout Streamlit app with live financial sliders in the sidebar and three tabs:

| Tab | Purpose |
|-----|---------|
| **1 · Pareto Decision Engine** | Interactive speed‑vs‑cost frontier with a point picker (knee‑point default) and full cost breakdown. |
| **2 · Robustness & Risk** | Monte‑Carlo cost histogram + risk KPIs (nominal vs. mean vs. P95 vs. CVaR₉₅) with an automatic verdict. |
| **3 · Draft WPS & AWS Compliance** | An editable Welding Procedure Spec with a live AWS D1.1 red/green compliance gate. |

The heavy ML grid scoring is cached once (it depends only on the model), while the cheap economics is re‑applied on every slider move — which is what makes the sidebar feel instant. Plotting prefers **Plotly** and degrades gracefully to **Matplotlib**.

---

## 📂 Project Structure

```
gmaw-optimizer/
├── app.py                       # Streamlit dashboard (Phase 5)
├── physics_engine.py            # Thermal physics backbone (Phase 2.1)
├── ml_pipeline.py               # Augment → features → train (Phase 2.2)
├── optimizer.py                 # Cost of Quality + Pareto front (Phase 3 & 4)
├── robustness.py                # Monte Carlo fragility analysis (Phase 5.1)
│
├── gmaw_weld_data.csv           # 20 empirical welds (input dataset)
├── gmaw_weld_enriched.csv       # Enriched dataset (pipeline output)
├── gmaw_quality_model.joblib    # Trained model bundle (pipeline output)
│
├── artifacts/                   # Diagnostic plots
│   ├── confusion_matrix.png
│   └── feature_importance.png
├── pareto_plot.png              # Sample Pareto front render
│
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.13** (the project uses the `py` launcher on Windows)

### Installation

```bash
# 1. Clone
git clone https://github.com/hypomanik/gmaw-optimizer.git
cd gmaw-optimizer

# 2. (Recommended) create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Usage

**Train the model** (only needed if `gmaw_quality_model.joblib` is missing or you change the data):

```bash
py ml_pipeline.py
```

**Launch the dashboard:**

```bash
streamlit run app.py
```

**Run any module's built‑in self‑test** (each module is independently runnable and prints a demo):

```bash
py physics_engine.py     # physics sanity check
py optimizer.py          # economics + Pareto demo
py robustness.py         # Monte Carlo fragility self-test vs. the real model
```

---

## 📊 Dataset

`gmaw_weld_data.csv` — 20 empirical welds. Each row records the process parameters, the reference heat input, and a rich free‑text quality outcome.

| Column | Description |
|--------|-------------|
| `Run ID` | Weld identifier (1–20) |
| `Current (I) [Amps]` | Welding current |
| `Voltage (V) [Volts]` | Arc voltage |
| `Travel Speed (v) [mm/min]` | Torch travel speed |
| `Heat Input (Q) [kJ/mm]` | Reference gross heat input |
| `Empirical Defect Outcome / Weld Quality Classification` | Free‑text outcome (`Pass` or a specific defect: lack of fusion, burn‑through, porosity, undercut, …) |

---

## ⚠️ Data & Modeling Caveats

This project is engineered honestly, and the limits are worth stating plainly:

- **The dataset is small and deliberately adversarial.** With only 20 rows and Pass/Defect outcomes interleaved across the V/I/v space, a leakage‑safe (grouped‑by‑origin) accuracy of only **~55–60 %** is the honest figure. High scores on tiny mock splits reflect sibling leakage, not real skill.
- **More empirical data is the single biggest lever** for a better model — the physics, economics, and optimization machinery are all ready to consume it.
- The heat‑input figure in the raw CSV is a **gross** value; the physics engine computes the **net** input (× η = 0.80).

Treat the numeric outputs as a **decision‑support framework** to be calibrated against your own shop's data — not as a certified WPS.

---

## 🛠️ Tech Stack

`Python 3.13` · `NumPy` · `pandas` · `scikit-learn` · `XGBoost` · `joblib` · `Streamlit` · `Plotly` · `Matplotlib`

---

## 🗺️ Project Phases

| Phase | Scope | Status |
|-------|-------|--------|
| 1–2 | Physics engine + physics‑informed ML pipeline | ✅ Complete |
| 3 | Cost‑of‑Quality economics engine | ✅ Complete |
| 4 | Multi‑objective Pareto optimization | ✅ Complete |
| 5 | Monte‑Carlo robustness + Streamlit dashboard | ✅ Complete |

---

## 📜 License & Disclaimer

Released for educational and research use. **Not a certified welding procedure.** All metallurgical, economic, and safety‑critical decisions must be validated by a qualified welding engineer against the applicable code (e.g., AWS D1.1) and your own empirical data before any production use.

<div align="center">

*Built by balancing physics, machine learning, and economics — because the fastest weld and the cheapest weld are rarely the same weld.*

</div>
