import os
import shutil
import time
import xgboost as xgb
from typing import Optional

def send_model_to_server(model_path: str, client_id: str, round_num: int,
                         server_upload_dir: str) -> bool:
    """
    Send both .model and .json versions of the model to the server
    """
    try:
        # .model
        filename_model = f"round_{round_num}_{client_id}.model"
        dest_model = os.path.join(server_upload_dir, filename_model)
        shutil.copy(model_path, dest_model)
        print(f"[Client {client_id}] Sent model file: {filename_model}")

        # .json
        json_path = model_path.replace(".model", ".json")
        if os.path.exists(json_path):
            filename_json = f"round_{round_num}_{client_id}.json"
            dest_json = os.path.join(server_upload_dir, filename_json)
            shutil.copy(json_path, dest_json)
            print(f"[Client {client_id}] Sent JSON config: {filename_json}")
        else:
            print(f"[Client {client_id}] Warning: JSON model not found: {json_path}")

        return True
    except Exception as e:
        print(f"[Client {client_id}] Error sending model: {e}")
        return False


def receive_global_model(round_num: int, global_models_dir: str, 
                        timeout: Optional[int] = None) -> Optional[xgb.Booster]:
    """
    Wait for and load global model from server
    
    Args:
        round_num: Round number to receive model for
        global_models_dir: Directory containing global models
        timeout: Maximum time to wait (in seconds)
    
    Returns:
        xgb.Booster or None: Loaded model or None if timeout
    """
    model_path = os.path.join(global_models_dir, f"global_round_{round_num}.model")
    start_time = time.time()
    
    while not os.path.exists(model_path):
        if timeout and (time.time() - start_time > timeout):
            return None
        time.sleep(1)
    
    try:
        return xgb.Booster(model_file=model_path)
    except Exception as e:
        print(f"Error loading global model: {e}")
        return None