import os
import time
import json
from collections import defaultdict
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

class ModelHandler(FileSystemEventHandler):
    def __init__(self, callback):
        self.callback = callback

    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith('.json'):
            print(f"Detected new JSON model file: {event.src_path}")
            self.callback(os.path.basename(event.src_path))

class Agent:
    def __init__(self):
        print("Initializing Agent...")

        config_path = os.path.join(os.path.dirname(__file__), 'config.json')
        with open(config_path) as f:
            self.config = json.load(f)

        self.upload_dir = os.path.abspath(os.path.join(
            os.path.dirname(__file__), 'storage', 'client_uploads'
        ))
        self.global_dir = os.path.abspath(os.path.join(
            os.path.dirname(__file__), 'storage', 'global_models'
        ))

        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.global_dir, exist_ok=True)

        self.observer = Observer()
        event_handler = ModelHandler(self.handle_new_model)
        self.observer.schedule(event_handler, path=self.upload_dir, recursive=False)

        self.received_counts = defaultdict(int)

    def handle_new_model(self, filename):
        print(f"Processing new model: {filename}")
        try:
            parts = filename.split('_')
            round_num = int(parts[1])
            client_id = parts[2].split('.')[0]

            self.received_counts[round_num] += 1
            print(f"Received model from client {client_id} for round {round_num}")

            if self.received_counts[round_num] >= self.config['num_clients']:
                print(f"All models received for round {round_num}")
                trigger_path = os.path.join(self.upload_dir, f"aggregate_round_{round_num}.ready")
                with open(trigger_path, 'w') as f:
                    f.write("")
                print(f"Created aggregation trigger for round {round_num}")
        except Exception as e:
            print(f"Error handling model {filename}: {e}")

    def run(self):
        print("Starting agent...")
        self.observer.start()
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            self.observer.stop()
        self.observer.join()

if __name__ == "__main__":
    agent = Agent()
    agent.run()
