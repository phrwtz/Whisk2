#!/usr/bin/env python3
"""Build the static Pages launcher and a downloadable local-host package."""
import argparse
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def build(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    shutil.copytree(ROOT/'frontend',output/'static',dirs_exist_ok=True)
    shutil.copy2(ROOT/'frontend/index.html',output/'index.html')
    (output/'.nojekyll').touch()
    included=['backend','frontend','scripts','tests','artifacts/releases',
              'Start Whisk.command','README.md','SEARCH_PLAYER.md','HOSTING_VALIDATION.md',
              'local instructions.txt','remote instructions.txt','human_vs_bot.txt']
    with zipfile.ZipFile(output/'Whisk.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in included:
            path=ROOT/name
            if not path.exists():
                continue
            candidates=path.rglob('*') if path.is_dir() else [path]
            for item in candidates:
                if (not item.is_file() or item.is_symlink() or '__pycache__' in item.parts
                        or item.suffix in ('.pyc','.log') or item.name=='.DS_Store'):
                    continue
                archive.write(item,'Whisk/'+item.relative_to(ROOT).as_posix())
    print(f'GitHub Pages files and Whisk.zip prepared in {output}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'_site')
    build(parser.parse_args().out)
