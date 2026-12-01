import time
from pathlib import Path

from huggingface_hub import HfApi

HF_REPO = "nyu-planet-finders/tess-ffi-200s-unbinned"
OUT_DIR = Path("tessFFI_200s")
DONE_MARKER = OUT_DIR / "_REDUCE_DONE"
POLL_SECONDS = 30
UPLOAD_ATTEMPTS = 3

api = HfApi()


def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def remote_size(path_in_repo):
    folder = path_in_repo.rsplit("/", 1)[0]
    try:
        for f in api.list_repo_tree(HF_REPO, path_in_repo=folder, repo_type="dataset"):
            if f.path == path_in_repo:
                return getattr(f, "size", None)
    except Exception:
        return None
    return None


def upload_and_delete(path):
    path_in_repo = path.relative_to(OUT_DIR).as_posix()
    size = path.stat().st_size
    for attempt in range(1, UPLOAD_ATTEMPTS + 1):
        if remote_size(path_in_repo) != size:
            log(f"Uploading {path_in_repo} ({size / 2**30:.2f} GiB), attempt {attempt}")
            try:
                api.upload_file(path_or_fileobj=str(path), path_in_repo=path_in_repo,
                                repo_id=HF_REPO, repo_type="dataset",
                                commit_message=f"Add {path_in_repo}")
            except Exception as exc:
                log(f"Upload error for {path_in_repo}: {exc}")
                time.sleep(30)
                continue
        if remote_size(path_in_repo) == size:
            path.unlink()
            log(f"{path_in_repo}: verified on Hugging Face, deleted from TIKE")
            return True
    log(f"{path_in_repo}: could not verify after {UPLOAD_ATTEMPTS} attempts; kept in TIKE")
    return False


def main():
    log(f"Watching {OUT_DIR}/ for finished parts")
    gave_up = set()
    while True:
        ready = [p for p in sorted(OUT_DIR.glob("s*/part-*.parquet")) if p not in gave_up]
        for path in ready:
            if not upload_and_delete(path):
                gave_up.add(path)
        if not ready and DONE_MARKER.exists():
            log("Reduction finished and nothing left to upload. Done")
            if gave_up:
                log(f"Not uploaded, still in TIKE: {sorted(str(p) for p in gave_up)}")
            return
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
