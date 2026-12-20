from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj
from time import sleep

folder = Path("models/minilm")
for name in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "vocab.txt", "modules.json", "1_Pooling/config.json",
             "sentence_bert_config.json", "config_sentence_transformers.json"):
    path = folder / name
    if path.exists():
        continue
    path.parent.mkdir(parents=True, exist_ok=True)
    print(name, flush=True)
    for attempt in range(3):
        try:
            tmp = path.with_suffix(".part")
            with urlopen("https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/" + name, timeout=100) as response, tmp.open("wb") as output:
                copyfileobj(response, output)
                output.flush()
                if int(response.headers.get("Content-Length", tmp.stat().st_size)) != tmp.stat().st_size:
                    raise IOError("Incomplete download")
            tmp.replace(path)
            break
        except OSError:
            if attempt == 2:
                raise
            sleep(2)
