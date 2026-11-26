"""
Combine the 3 HumAID parquet files (train / validation / test) into ONE csv file.

Download the files from:
  https://huggingface.co/datasets/QCRI/HumAID-all  ->  "Files and versions"  ->  data/
Put these 3 files in the same folder as this script:
  train-00000-of-00001.parquet
  validation-00000-of-00001.parquet
  test-00000-of-00001.parquet

Run:  python prepare_dataset.py        (needs: pip install pandas pyarrow)
"""
import pandas as pd

train = pd.read_parquet("train-00000-of-00001.parquet")
val   = pd.read_parquet("validation-00000-of-00001.parquet")
test  = pd.read_parquet("test-00000-of-00001.parquet")

df = pd.concat([train, val, test], ignore_index=True)
df.to_csv("humaid_all.csv", index=False)

print(df.shape)                       # should be about (76484, 2)
print(df["class_label"].value_counts())
