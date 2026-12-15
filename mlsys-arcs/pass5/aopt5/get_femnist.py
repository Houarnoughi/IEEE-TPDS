"""Downloads the public FEMNIST parquet files (Hugging Face dataset flwrlabs/femnist; no account, no upload) into data/femnist_raw."""
import os, sys
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="flwrlabs/femnist", repo_type="dataset", local_dir=os.path.expanduser("~/mlsys-arcs/pass5/data/femnist_raw"), allow_patterns=["*.parquet", "README.md"]); print("done", p)
