import os
import json
import time
import numpy as np
import xgboost as xgb
from typing import List, Optional, Dict
import copy

MAX_TREES = 300  # Safe global tree limit

class XGBoostFedAvg:
    def __init__(self, model_dir: str, output_dir: str, upload_dir: str = None):
        self.model_dir = model_dir
        self.output_dir = output_dir
        self.upload_dir = upload_dir if upload_dir else model_dir
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.upload_dir, exist_ok=True)

    def load_json_models(self, model_paths: List[str]) -> List[Dict]:
        models = []
        for path in model_paths:
            try:
                booster = xgb.Booster()
                booster.load_model(path)
                model_json = booster.save_raw("json")
                model = json.loads(model_json)
                models.append(model)
            except Exception as e:
                print(f"Error loading model {path}: {e}")
        return models

    def assert_keys_exist(self, model: Dict, dotted_keys: List[str]):
        for key in dotted_keys:
            parts = key.split(".")
            ref = model
            for part in parts:
                if part not in ref:
                    raise KeyError(f"Missing required key: {key}")
                ref = ref[part]

    def validate_models(self, models: List[Dict]) -> bool:
        if not models:
            return False
        try:
            required_keys = [
                "learner.gradient_booster.model.trees",
                "learner.gradient_booster.model.gbtree_model_param",
                "learner.gradient_booster.model.tree_info",
                "learner.gradient_booster.model.iteration_indptr",
                "learner.learner_model_param",
                "learner.objective",
                "learner.feature_names",
                "learner.feature_types",
            ]
            for model in models:
                self.assert_keys_exist(model, required_keys)
            return True
        except KeyError as e:
            print(f"Model validation error: {e}")
            return False

    def get_new_trees_only(self, model: Dict, prev_tree_count: int) -> List[Dict]:
        return model["learner"]["gradient_booster"]["model"]["trees"][prev_tree_count:]

    def federated_bagging(self, models: List[Dict], previous_model: Optional[Dict] = None) -> Dict:
        if not models:
            raise ValueError("No models provided for aggregation")
        if not self.validate_models(models):
            raise ValueError("Model validation failed")

        if previous_model is None:
            base = copy.deepcopy(models[0])
            base["learner"]["gradient_booster"]["model"]["trees"] = []
            base["learner"]["gradient_booster"]["model"]["tree_info"] = []
            base["learner"]["gradient_booster"]["model"]["iteration_indptr"] = [0]
            base["learner"]["gradient_booster"]["model"]["gbtree_model_param"]["num_trees"] = "0"
            prev_tree_count = 0
        else:
            base = copy.deepcopy(previous_model)
            prev_tree_count = len(base["learner"]["gradient_booster"]["model"]["trees"])

        current_tree_count = prev_tree_count

        for model in models:
            new_trees = self.get_new_trees_only(model, prev_tree_count)
            for idx, tree in enumerate(new_trees):
                tree_id = current_tree_count + idx
                tree["id"] = tree_id
                base["learner"]["gradient_booster"]["model"]["trees"].append(tree)
                base["learner"]["gradient_booster"]["model"]["tree_info"].append(0)
            base["learner"]["gradient_booster"]["model"]["iteration_indptr"].append(
                base["learner"]["gradient_booster"]["model"]["iteration_indptr"][-1] + len(new_trees)
            )
            current_tree_count += len(new_trees)

        # Update num_trees after appending
        base["learner"]["gradient_booster"]["model"]["gbtree_model_param"]["num_trees"] = str(current_tree_count)

        # Prune if exceeding MAX_TREES
        total_trees = len(base["learner"]["gradient_booster"]["model"]["trees"])
        if total_trees > MAX_TREES:
            print(f"[DEBUG] Pruning global model: {total_trees} → {MAX_TREES}")
            base["learner"]["gradient_booster"]["model"]["trees"] = base["learner"]["gradient_booster"]["model"]["trees"][-MAX_TREES:]
            base["learner"]["gradient_booster"]["model"]["tree_info"] = base["learner"]["gradient_booster"]["model"]["tree_info"][-MAX_TREES:]
            base["learner"]["gradient_booster"]["model"]["iteration_indptr"] = [0, MAX_TREES]
            base["learner"]["gradient_booster"]["model"]["gbtree_model_param"]["num_trees"] = str(MAX_TREES)

        return base

    def save_global_model(self, global_model: Dict, round_num: int) -> Optional[str]:
        try:
            learner_param = global_model["learner"].get("learner_model_param", {})
            feature_names = global_model["learner"].get("feature_names", [])
            learner_param.setdefault("num_feature", str(len(feature_names)))
            learner_param.setdefault("num_class", "1")
            learner_param.setdefault("base_score", "0.5")
            global_model["learner"]["learner_model_param"] = learner_param
            global_model["learner"].setdefault("attributes", {})

            json_path = os.path.join(self.output_dir, f"global_round_{round_num}.json")
            with open(json_path, "w") as f:
                json.dump(global_model, f, indent=2)

            print(f"[DEBUG] Saved global JSON model with {len(global_model['learner']['gradient_booster']['model']['trees'])} trees")
            return json_path
        except Exception as e:
            print(f"Error saving global model: {e}")
            import traceback
            traceback.print_exc()
            return None

    def aggregate_round(self, round_num: int, num_clients: int) -> Optional[str]:
        print(f"\n=== Starting aggregation for round {round_num} ===")

        model_paths = [
            os.path.join(self.upload_dir, f"round_{round_num}_client{i+1}.json")
            for i in range(num_clients)
        ]
        start_time = time.time()
        while not all(os.path.exists(p) for p in model_paths):
            if time.time() - start_time > 300:
                print("Timeout waiting for all client models.")
                return None
            time.sleep(1)

        models = self.load_json_models(model_paths)
        if not models:
            print("Model loading failed.")
            return None

        prev_model_path = os.path.join(self.output_dir, f"global_round_{round_num-1}.json")
        prev_model = None
        if round_num > 1 and os.path.exists(prev_model_path):
            with open(prev_model_path) as f:
                prev_model = json.load(f)

        try:
            global_model = self.federated_bagging(models, previous_model=prev_model)
            model_path = self.save_global_model(global_model, round_num)
            if model_path:
                flag_path = os.path.join(self.output_dir, f"round_{round_num}_complete.flag")
                with open(flag_path, "w") as f:
                    f.write("")
                print(f"Created completion flag for round {round_num}")
            return model_path
        except Exception as e:
            print(f"Error during round {round_num} aggregation: {e}")
            return None
