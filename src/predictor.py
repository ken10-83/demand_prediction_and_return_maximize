import joblib
import pandas as pd
from pathlib import Path


class DemandPredictor:
    def __init__(self, model_dir: str = "models"):
        model_dir = Path(model_dir)

        self.model = joblib.load(model_dir / "demand_model.pkl")
        self.scaler = joblib.load(model_dir / "scaler.pkl")
        self.feature_columns = joblib.load(model_dir / "feature_columns.pkl")

        self.num_cols = ["usage", "price"]

    def predict_proba(
        self,
        usage: float,
        price: float,
        segment: str
    ) -> float:
        """
        購入確率を予測する

        Parameters
        ----------
        usage : float
            過去利用量
        price : float
            提示価格
        segment : str
            "small" | "mid" | "enterprise"

        Returns
        -------
        float
            購入確率
        """

        # ベース入力
        data = {
            "usage": usage,
            "price": price,
            "segment_mid": 1 if segment == "mid" else 0,
            "segment_enterprise": 1 if segment == "enterprise" else 0
        }

        X = pd.DataFrame([data])

        # 学習時と同じ列順に揃える
        X = X.reindex(columns=self.feature_columns, fill_value=0)

        # スケーリング
        X[self.num_cols] = self.scaler.transform(X[self.num_cols])

        # 購入確率
        proba = self.model.predict_proba(X)[:, 1][0]

        return float(proba)

if __name__ == "__main__":
    predictor = DemandPredictor(model_dir="models")

    usage = 200
    segment = "mid"

    for price in [80, 100, 120, 140, 160]:
        prob = predictor.predict_proba(
            usage=usage,
            price=price,
            segment=segment
        )
        print(f"price={price}, purchase_prob={prob:.3f}")
