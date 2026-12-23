from backend.database import engine
from backend.models import Base


def create_tables():
    Base.metadata.create_all(bind=engine)

    print("Database tables created successfully!")
    print("1. deliveries")
    print("2. risk_predictions")
    print("3. verifications")


if __name__ == "__main__":
    create_tables()