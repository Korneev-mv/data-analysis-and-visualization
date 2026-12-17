"""Prepare local course data for the dashboards."""
import argparse
from pathlib import Path
import shutil
import zipfile

NAMES=('iavd_incidents_raw_target.parquet','iavd_incidents_raw3_target.parquet','MODEL_PREDICTIONS_target.parquet','BI_parquet_files.zip')
BI=('dim_cards.parquet','dim_features.parquet','fact_shap.parquet','fact_score.parquet')

def find(root,name):
    paths=list(root.rglob(name))
    if len(paths)!=1:raise RuntimeError(f'{name}: найдено {len(paths)}. Нужен один исходный файл.')
    return paths[0]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path,help='папка скачанных материалов курса');p.add_argument('--dest',type=Path,default=Path(__file__).parent/'data');a=p.parse_args()
    sources={name:find(a.source,name) for name in NAMES}
    a.dest.mkdir(parents=True,exist_ok=True)
    for name in NAMES[:-1]:
        target=a.dest/name
        if sources[name].resolve()!=target.resolve():shutil.copy2(sources[name],target)
        print(target)
    with zipfile.ZipFile(sources[NAMES[-1]]) as z:
        out=a.dest/'BI_parquet_files';out.mkdir(exist_ok=True)
        for name in BI:
            entries=[i for i in z.infolist() if not i.is_dir() and Path(i.filename).name==name]
            if len(entries)!=1:raise RuntimeError(f'В архиве {name}: найдено {len(entries)}')
            with z.open(entries[0]) as src,(out/name).open('wb') as dst:shutil.copyfileobj(src,dst)
            print(out/name)

    team_archives = list(a.source.rglob('IAVD_3.7_BI_team.zip'))
    if team_archives:
        team_archive = find(a.source, 'IAVD_3.7_BI_team.zip')
        target = out / 'fact_importance.parquet'
        with zipfile.ZipFile(team_archive) as archive:
            entries = [
                entry for entry in archive.infolist()
                if not entry.is_dir() and Path(entry.filename).name == target.name
            ]
            if len(entries) != 1:
                raise RuntimeError(f'В архиве {target.name}: найдено {len(entries)}')
            with archive.open(entries[0]) as src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst)
        print(target)
