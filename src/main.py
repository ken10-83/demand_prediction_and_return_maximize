from predictor import DemandPredictor
from price_optimizer import optimize_price_by_grid_search


def main():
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


if __name__ == "__main__":
    main()
