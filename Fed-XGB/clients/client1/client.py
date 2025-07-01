import os
import time
import xgboost as xgb
import sys
import json
from typing import Optional

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(root_dir)

from utils.data_utils import load_and_preprocess, create_batches
from utils.communication import send_model_to_server

class BatchFedXGBClient:
    def __init__(self, filepath: str, client_id: str, target_column: str, batch_size: int):
        print(f"[Client {client_id}] Using XGBoost version: {xgb.__version__}")
        self.filepath = filepath
        self.client_id = client_id
        self.target_column = target_column
        self.batch_size = batch_size
        self.model = None

        self.features, self.target = load_and_preprocess(filepath, target_column)
        self.n_batches, self.batch_indices = create_batches(self.features, batch_size)

        os.makedirs("models", exist_ok=True)

    def train_on_batch(self, round_num: int, global_model: Optional[xgb.Booster] = None) -> str:
        batch_idx = (round_num - 1) % self.n_batches
        start_idx, end_idx = self.batch_indices[batch_idx]

        X_batch = self.features.iloc[start_idx:end_idx]
        y_batch = self.target.iloc[start_idx:end_idx]

        self.model = xgb.XGBRegressor(
            objective='reg:squarederror',
            eval_metric='rmse',
            max_depth=6,
            eta=0.1,
            n_estimators=15
        )

        if global_model:
            self.model.fit(X_batch, y_batch, xgb_model=global_model)
        else:
            self.model.fit(X_batch, y_batch)

        booster = self.model.get_booster()
        model_path = f"models/round_{round_num}_{self.client_id}.model"
        json_path = model_path.replace(".model", ".json")

        booster.save_model(model_path)
        booster.save_model(json_path)

        print(f"[Client {self.client_id}] Trees after training: {booster.num_boosted_rounds()}")

        return model_path

    def run_round(self, round_num: int):
        print(f"\n[Client {self.client_id}] Starting Round {round_num}")
        global_model = None

        if round_num > 1:
            global_models_dir = os.path.join(root_dir, "server", "storage", "global_models")
            flag_path = os.path.join(global_models_dir, f"round_{round_num-1}_complete.flag")
            json_path = os.path.join(global_models_dir, f"global_round_{round_num-1}.json")

            print(f"[Client {self.client_id}] Waiting for global model (JSON) for Round {round_num}")
            start_time = time.time()
            while not (os.path.exists(json_path) and os.path.exists(flag_path)):
                if time.time() - start_time > 300:
                    print(f"[Client {self.client_id}] Timeout waiting for global model")
                    return
                time.sleep(2)

            try:
                global_model = xgb.Booster()
                global_model.load_model(json_path)  # ✅ THIS WORKS with .json from save_model

                print(f"[Client {self.client_id}] Loaded global model with {global_model.num_boosted_rounds()} trees")
            except Exception as e:
                print(f"[Client {self.client_id}] Error loading global JSON model: {e}")
                return

        model_path = self.train_on_batch(round_num, global_model)

        server_upload_dir = os.path.join(root_dir, "server", "storage", "client_uploads")
        success = send_model_to_server(model_path, self.client_id, round_num, server_upload_dir)

        if success:
            print(f"[Client {self.client_id}] Round {round_num} complete and model sent")
        else:
            print(f"[Client {self.client_id}] Failed to send model")

def main():
    config_path = os.path.join(root_dir, "config.json")
    with open(config_path) as f:
        config = json.load(f)

    client_id = os.path.basename(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join("data", f"{config['data_map'][client_id]}")

    client = BatchFedXGBClient(
        filepath=data_path,
        client_id=client_id,
        target_column=config['target_column'],
        batch_size=config['batch_size']
    )

    for round_num in range(1, config['num_rounds'] + 1):
        client.run_round(round_num)

if __name__ == "__main__":
    main()
