import sys
import os
import datetime

class Tee:
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log_file = open(log_file, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

def setup_logging(script_name):
    os.makedirs('logs', exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join('logs', f"{script_name}_{timestamp}.log")
    
    sys.stdout = Tee(log_path)
    sys.stderr = sys.stdout # Redirect stderr to the same file
    print(f"Logging all output to {log_path}\n" + "="*50)
