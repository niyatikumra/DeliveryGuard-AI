

# DeliveryGuard AI

An AI-powered delivery verification and dispute
management prototype for quick-commerce systems.

## Problem Statement

Delivery orders may be incorrectly marked as delivered.
Traditional verification systems may not adequately
account for GPS errors, missing OTP verification,
or customer disputes.

DeliveryGuard AI combines machine learning, customer
confirmation, and human review to support fair
delivery verification.

## Key Features

- AI-powered delivery risk assessment
- Random Forest classification
- GPS mismatch and dwell time analysis
- OTP verification analysis
- GPS uncertainty handling
- LangGraph-based decision workflow
- Automatic Telegram notifications
- Interactive customer confirmation
- PostgreSQL database integration
- Streamlit analytics dashboard
- Machine learning performance dashboard
- Downloadable delivery reports

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Backend | FastAPI |
| Agent Workflow | LangGraph |
| Database | PostgreSQL |
| ORM | SQLAlchemy |
| Notifications | Telegram Bot API |
| Dashboard | Streamlit, Plotly |
| Version Control | Git, GitHub |

## Model Performance

Evaluated on 2,000 held-out synthetic test samples.

| Metric | Result |
|---|---:|
| Accuracy | 98.00% |
| Precision | 82.76% |
| Recall | 93.51% |
| F1 Score | 87.80% |
| Average Precision | 95.72% |
| False Positive Rate | 1.63% |

## Confusion Matrix

![Confusion Matrix](docs/final_confusion_matrix.png)

## Feature Importance

![Feature Importance](docs/feature_importance.png)

## Model Comparison

![Model Comparison](docs/model_comparison.png)

## Decision Threshold Optimization

![Threshold Optimization](docs/threshold_optimization.png)

## GPS Robustness Testing

![GPS Stress Test](docs/gps_stress_test.png)

## Responsible AI

- High risk does not establish fraud.
- Unreliable GPS requires additional evidence.
- Customer disputes are routed to human review.
- No automatic rider penalties.
- No automatic refunds.

## Limitations

- Fraud labels and verification signals are synthetic.
- Model scores are not calibrated probabilities.
- Real-world performance has not been established.
- Restart recovery and request idempotency need
  further testing.

## Disclaimer

This is an independent educational simulation project.
It is not affiliated with Zepto, Blinkit, Swiggy,
or any other commercial delivery platform.

No real orders, payments, or refunds are processed.


## Local Setup

### Prerequisites

- Python 3.12
- PostgreSQL
- Git
- Telegram bot credentials

### Install Dependencies

```bash
python -m venv venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

```bash
python -m pip install -r requirements.txt
```

### Environment Configuration

Copy `.env.example` to `.env` and configure
your PostgreSQL and Telegram credentials.

Create a PostgreSQL database named `deliveryguard_db`.

### Dataset and Model Preparation

The original dataset, generated datasets and trained
model files are excluded from this repository.

Obtain the original dataset subject to its license
and place it at `data/raw/deliveries.csv`.

Run the following scripts in order:

```bash
python notebooks/01_data_understanding.py
python notebooks/02_data_cleaning.py
python notebooks/03_outlier_analysis.py

python simulation/01_generate_deliveries.py
python simulation/02_generate_signals.py

python risk_engine/01_baseline_risk.py
python risk_engine/02_train_models.py
python risk_engine/03_model_optimization.py
python risk_engine/04_final_evaluation.py
```

### Initialize Database

```bash
python -m backend.init_db
```

### Start Backend

```bash
python -m uvicorn backend.main:app --reload
```

API documentation: http://127.0.0.1:8000/docs

### Start Telegram Bot

In a separate terminal:

```bash
python -m integrations.telegram_bot
```

### Simulate Delivery Event

```bash
python -m integrations.delivery_event
```

### Start Dashboard

```bash
python -m streamlit run dashboard/app.py
```

Dashboard: http://localhost:8501

## Future Enhancements

- Real-world dataset validation
- Probability calibration
- Automated restart recovery
- Request idempotency
- Authentication and role-based access
- Production deployment
