"""Download the public datasets Busla uses (CASdatasets) and save them as the pickles the scripts read.

    pip install pandas pyreadr requests
    python get_data.py
"""
import os, io, requests, pyreadr, tempfile

BASE = "https://raw.githubusercontent.com/dutangc/CASdatasets/master/data/"
FILES = {  # source .rda -> (folder, pickle) as the scripts expect
    "freMTPL2freq": ("data", "freq.pkl"),
    "freMTPL2sev": ("data", "sev.pkl"),
    "eudirectlapse": ("data2", "lapse.pkl"),
    "catelematic13": ("data3", "catelematic13.pkl"),
}
for name, (folder, pkl) in FILES.items():
    os.makedirs(folder, exist_ok=True)
    r = requests.get(BASE + name + ".rda", timeout=120); r.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=".rda", delete=False) as f:
        f.write(r.content); path = f.name
    df = next(iter(pyreadr.read_r(path).values()))
    df.to_pickle(os.path.join(folder, pkl)); os.unlink(path)
    print(f"{name}: {df.shape} -> {folder}/{pkl}")
