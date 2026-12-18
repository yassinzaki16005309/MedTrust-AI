from pathlib import Path
import pandas as pd

D = Path("data/nih")
FINDINGS = ["Effusion", "Atelectasis", "Cardiomegaly"]

csv_path = next(D.glob("Data_Entry_2017*.csv"))
df = pd.read_csv(csv_path)
print("raw columns:", list(df.columns))
df = df.iloc[:, :11]
df.columns = ["image", "labels", "followup", "patient_id", "age", "sex",
              "view", "w", "h", "px_x", "px_y"]
print("\nrows:", len(df), "| unique images:", df["image"].nunique(),
      "| unique patients:", df["patient_id"].nunique())

train_imgs = set((D / "train_val_list.txt").read_text().split())
test_imgs = set((D / "test_list.txt").read_text().split())
all_listed = train_imgs | test_imgs
print("\n== List consistency ==")
print("images in both lists:", len(train_imgs & test_imgs))
print("listed but missing from CSV:", len(all_listed - set(df["image"])))
print("in CSV but in neither list:", len(set(df["image"]) - all_listed))

df["split"] = df["image"].map(
    lambda x: "train_val" if x in train_imgs else ("test" if x in test_imgs else "none"))

print("\n== Patient leakage check (official lists) ==")
p_tv = set(df.loc[df["split"] == "train_val", "patient_id"])
p_te = set(df.loc[df["split"] == "test", "patient_id"])
print("patients in train_val:", len(p_tv), "| in test:", len(p_te),
      "| overlap:", len(p_tv & p_te))

print("\n== Missing values ==")
print(df.isna().sum())

print("\n== Every distinct label token (exact) ==")
print(df["labels"].str.split("|").explode().value_counts())

for f in FINDINGS:
    df[f] = df["labels"].str.split("|").apply(lambda t: int(f in t))

print("\n== Positives and prevalence per split ==")
print(df.groupby("split")[FINDINGS].agg(["sum", "mean"]).round(3))

print("\n== View position per split ==")
print(pd.crosstab(df["split"], df["view"]))

print("\n== Prevalence by view position (shortcut check) ==")
print(df.groupby("view")[FINDINGS].mean().round(3))

print("\n== Images per patient ==")
print(df.groupby("patient_id").size().describe())

print("\n== Age ==")
print(df["age"].describe())
print("age > 100:", int((df["age"] > 100).sum()))
