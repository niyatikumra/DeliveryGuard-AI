
# DeliveryGuard AI - System Architecture

```mermaid
flowchart TD
    A[Simulated Delivery Event] --> B[FastAPI Backend]
    B --> C[Random Forest Risk Engine]
    C --> D[LangGraph Agent]

    D --> E{Risk Level}

    E -->|Low| F[Complete Delivery]
    E -->|Medium| G[Monitor Delivery]
    E -->|Uncertain| H[Human Review]
    E -->|High| I[Telegram Notification]

    I --> J{Customer Response}
    J -->|Yes| K[Verified]
    J -->|No| L[Disputed]
    J -->|No Response| M[Pending]

    L --> H

    F --> N[(PostgreSQL)]
    G --> N
    H --> N
    K --> N
    M --> N

    N --> O[Streamlit Dashboard]
```

## Design Principles

- Evidence-based risk assessment
- Human oversight
- Customer confirmation
- No automatic penalties
- Persistent verification records
- Transparent model evaluation
```
