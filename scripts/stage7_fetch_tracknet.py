"""Fetch and verify the authors' TrackNetV3 tracking network and MIT license."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen
from zipfile import ZipFile


DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data/work/stage7/official_tracknet"
REV = "6eda442ada1740573f200f836d93edc9a541ee86"
REPO = "https://raw.githubusercontent.com/qaz812345/TrackNetV3/" + REV
DRIVE = "https://drive.usercontent.google.com/download?id=1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA&export=download&confirm=t"
ZIP_SHA = "8de68d34ea2457e368e22947f1309143d60a6a7f9ddccd31cd526d4c4571bcc4"
FILES = {"model.py": "04fd51ff88e58189474677dbf11f81e52b78df00226fb97ea0678b31ef7284e3",
         "LICENSE": "1eeb31683deba741bce99f5f33bb813293a23b4e6c8302d6f056a587a30cd497",
         "TrackNet_best.pt": "df867641a02712b021f04548ff4b1208ddfdb47f629ab2094ceb978667e83b1a"}


def digest(path):
    from hashlib import file_digest
    with Path(path).open("rb") as stream:
        return file_digest(stream,sha256).hexdigest()


def valid(path, expected):
    return path.is_file() and digest(path)==expected


def download(url,path):
    request=Request(url,headers={"User-Agent":"badminton-stage7-detector/1.0"})
    with urlopen(request,timeout=120) as remote,path.open("wb") as dest:
        shutil.copyfileobj(remote,dest)


def fetch(directory, archive=None):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as work:
        work=Path(work)
        for name in ("model.py","LICENSE","TrackNet_best.pt"):
            target=directory/name
            if valid(target,FILES[name]):
                continue
            if name=="TrackNet_best.pt":
                package=Path(archive) if archive else work/"checkpoints.zip"
                if archive is None:
                    download(DRIVE,package)
                if not valid(package,ZIP_SHA):
                    raise ValueError("TrackNetV3 checkpoint archive differs from the pinned publisher payload")
                with ZipFile(package) as archive_file,archive_file.open("ckpts/TrackNet_best.pt") as src,(work/name).open("wb") as dst:
                    shutil.copyfileobj(src,dst)
            else:
                download(f"{REPO}/{name}",work/name)
            if not valid(work/name,FILES[name]):
                raise ValueError(f"Unexpected SHA-256 for {name}")
            (work/name).replace(target)
    return directory


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEFAULT_DIR)
    p.add_argument("--archive",type=Path,help="offline copy of the official checkpoint ZIP")
    opts=p.parse_args()
    print(fetch(opts.out,opts.archive))
