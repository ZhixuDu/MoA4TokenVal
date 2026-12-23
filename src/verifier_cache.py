"""Resumable task-checker scores; keyed by input and verifier implementation."""
import concurrent.futures
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sqlite3
import time


def fingerprint():
    source = (Path(__file__).parent / "verifiers.py").read_bytes()
    version = importlib.metadata.version("math-verify")
    return hashlib.sha256(source + version.encode()).hexdigest()


def score_key(dataset, gold, text, verifier_id):
    payload = json.dumps([verifier_id, dataset, gold, text], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _score(job):
    from src.verifiers import verify
    key, dataset, gold, text = job
    start = time.perf_counter()
    ok, answer = verify(dataset, gold, text)
    return key, dict(ok=bool(ok), answer=answer,
                     verifier_seconds=time.perf_counter() - start)


class VerifierCache:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, result TEXT)")
        self.verifier_id = fingerprint()
        self.results = {k: json.loads(v) for k, v in self.db.execute("SELECT key,result FROM scores")}

    def prepare(self, candidates, workers=4):
        """Candidates are (dataset, gold, text); no policy labels enter scoring."""
        pending = {}
        for dataset, gold, text in candidates:
            key = score_key(dataset, gold, text, self.verifier_id)
            if key not in self.results:
                pending[key] = (key, dataset, gold, text)
        print(f"[verify] {len(pending)} new unique candidates", flush=True)
        if not pending:
            return
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for i, (key, result) in enumerate(pool.map(_score, pending.values(), chunksize=16), 1):
                self.results[key] = result
                self.db.execute("INSERT OR REPLACE INTO scores VALUES (?, ?)",
                                (key, json.dumps(result)))
                if i % 256 == 0:
                    self.db.commit()
                if i % 2000 == 0:
                    print(f"[verify] {i}/{len(pending)} scored", flush=True)
            self.db.commit()

    def get(self, dataset, gold, text):
        return self.results[score_key(dataset, gold, text, self.verifier_id)]

    def close(self):
        self.db.close()
