from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_STATE = 42
OUTPUT_PATH = Path("data/raw/metro_transport.csv")


def create_synthetic_metro_dataset(n_samples: int = 1500, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Create variant 11 Synthetic Transport/Metro Dataset.

    Target classes:
    0 - normal traffic
    1 - crowded
    2 - delayed
    """
    rng = np.random.default_rng(random_state)

    hour = rng.integers(5, 24, size=n_samples)
    day_of_week = rng.integers(0, 7, size=n_samples)
    is_weekend = (day_of_week >= 5).astype(int)
    temperature_c = rng.normal(14, 9, size=n_samples).round(1)
    rain_mm = rng.gamma(shape=1.5, scale=1.2, size=n_samples).round(2)
    station_count = rng.integers(6, 24, size=n_samples)
    passenger_count = rng.normal(420, 140, size=n_samples)
    incident_count = rng.poisson(0.35, size=n_samples)
    train_interval_min = rng.normal(6.5, 1.8, size=n_samples)

    rush_hour = np.isin(hour, [7, 8, 9, 17, 18, 19]).astype(int)
    passenger_count += rush_hour * rng.normal(260, 70, size=n_samples)
    passenger_count -= is_weekend * rng.normal(90, 35, size=n_samples)
    passenger_count = np.clip(passenger_count, 80, 1100).round().astype(int)

    train_interval_min += incident_count * rng.normal(2.2, 0.5, size=n_samples)
    train_interval_min += (rain_mm > 3).astype(int) * rng.normal(1.0, 0.3, size=n_samples)
    train_interval_min = np.clip(train_interval_min, 2.5, 18).round(2)

    delay_score = (
        0.35 * train_interval_min
        + 1.8 * incident_count
        + 0.25 * rain_mm
        + 0.002 * passenger_count
        + rng.normal(0, 1.0, size=n_samples)
    )
    crowd_score = (
        0.006 * passenger_count
        + 1.4 * rush_hour
        + 0.06 * station_count
        - 0.8 * is_weekend
        + rng.normal(0, 0.8, size=n_samples)
    )

    target = np.zeros(n_samples, dtype=int)
    target[crowd_score > 5.4] = 1
    target[delay_score > 6.2] = 2

    df = pd.DataFrame(
        {
            "hour": hour,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "temperature_c": temperature_c,
            "rain_mm": rain_mm,
            "station_count": station_count,
            "passenger_count": passenger_count,
            "incident_count": incident_count,
            "train_interval_min": train_interval_min,
            "status": target,
        }
    )
    return df


def create_and_save_dataset(output_path: Path = OUTPUT_PATH) -> pd.DataFrame:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = create_synthetic_metro_dataset()
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(f"Shape: {df.shape}")
    print("Target distribution:")
    print(df["status"].value_counts().sort_index())
    return df


if __name__ == "__main__":
    create_and_save_dataset()
