"""One-time CPU claim-verification model setup. No remote code or pickle files."""
import hashlib
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj
from time import sleep

DEST = Path("models/nli")
REPO = "cross-encoder/nli-MiniLM2-L6-H768"
REV = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
SHA = "ec9c5b6a08b60d7a01b465c7ed44b496244dfd1bed3274c95875a74cea89ab35"


def verified(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == SHA


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt",
                 "special_tokens_map.json", "vocab.json", "model.safetensors"):
        target = DEST / name
        weights = name.endswith("safetensors")
        if target.exists() and (not weights or verified(target)):
            continue
        print(name, flush=True)
        part = target.with_suffix(".part")
        for attempt in range(3):
            try:
                with urlopen(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}", timeout=180) as res:
                    with part.open("wb") as f:
                        copyfileobj(res, f)
                    if int(res.headers.get("Content-Length", part.stat().st_size)) != part.stat().st_size:
                        raise IOError("Partial download")
                if weights and not verified(part):
                    raise IOError("Unexpected model checksum")
                part.replace(target)
                break
            except OSError:
                if attempt == 2:
                    raise
                sleep(3)
