"""Inspect the rare largest transfer-frame displacement after selecting independent starts."""
from scripts.depth2_broadcast_features import read_json,write_json
from scripts.depth2_broadcast_rgb import DEST
from scripts.depth2_broadcast_rgb_stability import run


if __name__=="__main__":
    source=DEST/"multistart"/"finite-refits-bangkok_1_03_02-victor.json"
    row=max(read_json(source)["changes"],key=lambda r:r["max_m"])
    args=(row["tag"],row["region"],"uv".index(row["axis"]),row["amplitude_px"],row["weight"])
    result={name:run((*args,mode)) for name,mode in (("cold",False),("best",True))}
    write_json(DEST/"transfer-tail.json",result)
    print(result)
