import re
import json 
import pandas as pd

corpusDF = pd.read_csv("data/corpus.csv")
result = {}

for i in corpusDF.index:
    text = str(corpusDF.loc[i, "title"]) + " " + str(corpusDF.loc[i, "abstract"])

    for match in re.finditer(r"\(([A-Za-z][A-Za-z0-9-]{1,9})\)", text):
        abbr = match.group(1)

        letters = [abbr[0]]
        for ch in abbr[1:]:
            if ch.isupper():
                letters.append(ch)

        if len(letters) < 2:
            continue

        before = text[:match.start()]
        words = re.findall(r"[A-Za-z0-9]+", before)
        words = words[-len(letters):]

        if len(words) != len(letters):
            continue

        ok = True
        for word, letter in zip(words, letters):
            if word[0].lower() != letter.lower():
                ok = False

        if ok:
            key = abbr.lower().replace("-", "")
            if abbr.endswith("s") and abbr[:-1].isupper():
                key = key[:-1]          # plural: VLMs -> vlm
            if key not in result:
                result[key] = " ".join(words).lower()

with open("data/abbreviations.json", "w") as f:
    json.dump(result, f, indent=2)
result
print(f"Found {len(result)} abbreviations")