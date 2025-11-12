# pulls a tiny public image set to smoke-test pipeline (swap with your own)
import urllib.request, zipfile, io, pathlib
OUT = pathlib.Path("data/sample"); OUT.mkdir(parents=True, exist_ok=True)
url = "https://github.com/ultralytics/yolov5/releases/download/v1.0/coco128.zip"
print("Downloading", url)
zf = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read()))
zf.extractall(OUT)
print("Extracted to", OUT)
