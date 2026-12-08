from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="lowercaseonly/cghd",
    repo_type="dataset",
    local_dir="datasets/cghd_sample",
    allow_patterns=[
        "classes.json",
        "drafter_32/images/*_D1_P1.jpg",
        "drafter_32/annotations/*_D1_P1.xml"
    ]
)
from huggingface_hub import HfApi, snapshot_download
import random

repo = "lowercaseonly/cghd"

files = HfApi().list_repo_files(
    repo_id=repo,
    repo_type="dataset"
)

images = [
    f for f in files
    if "/images/" in f and f.endswith("_P1.jpg")
]

pairs = []

for image in images:
    xml = image.replace("/images/", "/annotations/")
    xml = xml.replace(".jpg", ".xml")

    if xml in files:
        pairs.append((image, xml))

random.seed(42)
selected = random.sample(pairs, min(150, len(pairs)))

patterns = ["classes.json"]

for image, xml in selected:
    patterns.extend([image, xml])

snapshot_download(
    repo_id=repo,
    repo_type="dataset",
    local_dir="datasets/cghd_pilot",
    allow_patterns=patterns
)

print("Downloaded image pairs:", len(selected))
