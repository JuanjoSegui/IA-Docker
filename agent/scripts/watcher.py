import time
from pathlib import Path
from index_folder import index_file

WATCH_DIR = "/rag-data"
CHECK_INTERVAL = 10  # segundos

def watch():
    print(f"Observando carpeta {WATCH_DIR}")
    already_indexed = set()

    while True:
        for path in Path(WATCH_DIR).rglob("*"):
            if path.is_file() and str(path) not in already_indexed:
                print("Nuevo archivo detectado:", path)
                success = index_file(str(path))
                if success:
                    path.unlink(missing_ok=True)
                    already_indexed.add(str(path))
        time.sleep(CHECK_INTERVAL)

if __name__ == "__main__":
    watch()