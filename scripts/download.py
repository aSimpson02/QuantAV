import kagglehub, shutil, pathlib

# Download dataset from that mirror
path = kagglehub.dataset_download("nadakhaled98/bbd100k")

print("Path to dataset files:", path)

# Move into your repo structure
src = pathlib.Path(path)
dst = pathlib.Path("data/bdd100k")
dst.mkdir(parents=True, exist_ok=True)

for item in src.iterdir():
    target = dst / item.name
    if item.is_dir():
        shutil.copytree(item, target, dirs_exist_ok=True)
    else:
        shutil.copy2(item, target)

print("Copied dataset files into:", dst)

