import numpy as np
import pandas as pd
from typing import Tuple

from predictor import DemandPredictor


def optimize_price_by_grid_search(
    predictor: DemandPredictor,
    usage: float,
    segment: str,
    cost: float,
    price_min: float,
    price_max: float,
    price_step: float
) -> Tuple[float, float, pd.DataFrame]:
    """
    グリッド探索による価格最適化

    Returns
    -------
    best_price : float
        最適価格
    best_profit : float
        最大期待利益
    result_df : pd.DataFrame
        各価格の購入確率・期待利益
    """

    prices = np.arange(price_min, price_max + price_step, price_step)

    records = []

    for price in prices:
        purchase_prob = predictor.predict_proba(
            usage=usage,
            price=price,
            segment=segment
        )

        expected_profit = price * purchase_prob - cost

        records.append({
            "price": price,
            "purchase_prob": purchase_prob,
            "expected_profit": expected_profit
        })

    result_df = pd.DataFrame(records)

    best_row = result_df.loc[result_df["expected_profit"].idxmax()]

    best_price = float(best_row["price"])
    best_profit = float(best_row["expected_profit"])

    return best_price, best_profit, result_df


if __name__ == "__main__":
    predictor = DemandPredictor(model_dir="models")

    usage = 200
    segment = "mid"
    cost = 40

    best_price, best_profit, result_df = optimize_price_by_grid_search(
        predictor=predictor,
            usage=usage,
            segment=segment,
            cost=cost,
            price_min=50,
            price_max=250,
            price_step=5
        )

    print("=== Optimization Result ===")
    print(f"Best price  : {best_price}")
    print(f"Best profit : {best_profit:.2f}")

    print("\nTop 5 prices by expected profit")
    print(result_df.sort_values("expected_profit", ascending=False).head())