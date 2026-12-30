import pandas as pd

# The SMS Spam Collection (UCI): 5,572 text messages labelled "ham" (legitimate) or "spam"
URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"

try:
    df = pd.read_csv(URL, sep="\t", header=None, names=["label", "message"])
except Exception as error:
    print("Download failed:", error)
    print("\nManual option: download the 'SMS Spam Collection' from the UCI Machine Learning Repository, and save it")
    print("as sms.tsv in this folder (tab-separated: label, then message, no header row).")
    raise SystemExit(1)

print("Shape:", df.shape)
print("Label counts:", df["label"].value_counts().to_dict())
print("Exact duplicate messages:", int(df.duplicated().sum()))
df.to_csv("sms.tsv", sep="\t", header=False, index=False)
print("Saved sms.tsv in the current folder")