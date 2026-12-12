# SynthCare-AI
### Privacy-Preserving Synthetic Healthcare Data Generation with Foundation Models

**SynthCare-AI** is an experimental project exploring privacy-preserving synthetic tabular healthcare data generation using Differential Privacy (DP) and Foundation Models.

The project investigates the trade-offs between data privacy, statistical fidelity, and fairness in synthetic healthcare datasets.

## Project Objectives

- Generate artificial healthcare datasets using Foundation Models.
- Apply Differential Privacy to aggregate statistical information.
- Evaluate the statistical fidelity of synthetic data.
- Analyze correlation preservation and potential group disparities.
- Explore trustworthy and privacy-preserving AI approaches.

## Architecture

```text
Artificial Healthcare Dataset
          |
          v
Statistical Analysis
          |
          v
Differential Privacy Engine
(Laplace Mechanism)
          |
          v
DP-Protected Statistics
          |
          v
Google Gemini Foundation Model
          |
          v
Synthetic Healthcare Dataset
          |
          v
Evaluation
  - Statistical Fidelity
  - Distribution Similarity
  - Correlation Preservation
  - Fairness Analysis
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Differential Privacy | Laplace Mechanism |
| Foundation Models | Google Gemini API |
| Evaluation | SciPy, Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Testing | Pytest |

## Dataset

The project uses an entirely artificial healthcare dataset containing 1,000 records.

Features include:

- Age
- Gender
- BMI
- Glucose
- Blood Pressure
- Cholesterol
- Diagnosis

**Important:** The dataset is artificially generated and does not contain real patient information. Its diagnostic labels are simulated and are not medically validated.

## Differential Privacy

The current implementation uses the Laplace mechanism to release protected aggregate statistics.

Implemented mechanisms:

- Differentially private numerical means.
- Differentially private categorical histograms.
- Privacy budget accounting.
- Sequential composition of epsilon values.

Current experimental configuration:

| Parameter | Value |
|---|---:|
| Total epsilon | 3.0 |
| Consumed epsilon | 2.8 |
| Remaining epsilon | 0.2 |
| Mechanism | Laplace |

The implementation assumes a fixed dataset size and replace-one adjacency. The privacy guarantee depends on the declared bounds, sensitivity calculations, and mechanism assumptions.

This implementation is an experimental baseline, not a production-ready privacy framework.

## Evaluation

Synthetic data is evaluated against the original artificial dataset using:

- Mean Absolute Error (MAE) for numerical means.
- Standard deviation differences.
- Wasserstein distance.
- Jensen-Shannon distance.
- Total Variation distance.
- Correlation matrix comparison.
- Demographic parity difference as an exploratory group-disparity indicator.

Initial experiments revealed limitations in correlation preservation and group-disparity preservation, motivating further improvements.

## Project Structure

```text
SynthCare-AI/
│
├── data/
│   ├── healthcare_demo.csv
│   └── generated_healthcare.csv
│
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── privacy_engine.py
│   ├── foundation_model.py
│   ├── synthetic_generator.py
│   └── evaluation.py
│
├── results/
│   ├── privacy_report.json
│   ├── evaluation_report.json
│   └── figures/
│
├── tests/
│
├── experiments/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YasmineBenAbdelkader/SynthCare-AI.git

cd SynthCare-AI
```

Create a virtual environment:

```bash
python3 -m venv .venv

source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```env
LLM_API_KEY=your_gemini_api_key
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3.5-flash-lite
```

Never commit your API key or `.env` file to GitHub.

## Run the Project

Generate the artificial dataset:

```bash
python -m src.data_generator
```

Generate synthetic healthcare data:

```bash
python -m src.synthetic_generator
```

Evaluate the generated dataset:

```bash
python -m src.evaluation
```

The generated dataset and evaluation reports are saved in the `data/` and `results/` directories.

## Current Limitations and Future Work

The current implementation is an experimental baseline. Initial evaluation identified limitations in preserving numerical distributions, correlations, and group-level statistical properties.

Planned improvements include:

- More comprehensive DP-protected statistical representations.
- Improved synthetic sampling strategies.
- Better preservation of statistical dependencies.
- Fairness and bias mitigation.
- More rigorous privacy accounting and validation.
- Comparative experiments between different synthetic data generation approaches.
- Further exploration of Foundation Models for privacy-preserving tabular data generation.

## Research Focus

SynthCare-AI explores the intersection of:

- Foundation Models
- Synthetic Tabular Data Generation
- Differential Privacy
- Statistical Data Utility
- Fairness and Bias Mitigation
- Trustworthy AI

The project is intended as an experimental research portfolio demonstrating practical implementation and evaluation of privacy-preserving synthetic data generation.

## Author

**Yasmine Ben Abdelkader**

AI Engineer | Data Scientist

[LinkedIn](https://www.linkedin.com/in/yasminebenabdelkader/)

[GitHub](https://github.com/YasmineBenAbdelkader)
