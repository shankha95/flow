import os
import time
import json
from fedxgb import XGBoostFedAvg

class Watcher:
    def __init__(self):
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(root_dir, 'config.json')
        with open(config_path) as f:
            self.config = json.load(f)

        self.model_dir = os.path.abspath(os.path.join(
            root_dir, 'server', 'storage', 'client_uploads'
        ))
        self.output_dir = os.path.abspath(os.path.join(
            root_dir, 'server', 'storage', 'global_models'
        ))
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

        self.fed_avg = XGBoostFedAvg(
            model_dir=self.model_dir,
            output_dir=self.output_dir,
            upload_dir=self.model_dir
        )

        self.processed_rounds = set()

    def check_for_trigger(self):
        try:
            for fname in os.listdir(self.model_dir):
                if fname.startswith("aggregate_round_") and fname.endswith(".ready"):
                    parts = fname.split('_')
                    round_num = int(parts[2].split('.')[0])
                    if round_num not in self.processed_rounds:
                        trigger_path = os.path.join(self.model_dir, fname)
                        os.remove(trigger_path)
                        return round_num
        except FileNotFoundError:
            os.makedirs(self.model_dir, exist_ok=True)
        return None

    def run(self):
        print("Starting federated learning watcher...")
        while True:
            round_num = self.check_for_trigger()
            if round_num is not None:
                print(f"\n=== Aggregating Round {round_num} ===")
                global_model_path = self.fed_avg.aggregate_round(
                    round_num,
                    self.config['num_clients']
                )
                if global_model_path:
                    print(f"Global model saved: {global_model_path}")
                    completion_path = os.path.join(
                        self.output_dir,
                        f"round_{round_num}_complete.flag"
                    )
                    with open(completion_path, 'w') as f:
                        f.write("")
                    self.processed_rounds.add(round_num)
                    print(f"Created completion flag for round {round_num}")
                else:
                    print("Failed to create global model")
            time.sleep(1)

if __name__ == "__main__":
    watcher = Watcher()
    watcher.run()