# STSCI4981 PROJECT - NBA Lineup Markov Chains

clone repo and install dependencies with

```bash
git clone https://github.com/shawn-a-grider/STSCI4981-SPORTSANALYTICS-PROJECT/tree/main
cd STSCI4981-SPORTSANALYTICS-PROJECT
pip install requirements.txt
```

download nba play-by-play data 

option 1:
```bash
python -c "import kagglehub, shutil; path = kagglehub.dataset_download('szymonjwiak/nba-play-by-play-data-1997-2023'); shutil.copytree(path, 'data/archive', dirs_exist_ok=True)"
```

option 2:
```
https://www.kaggle.com/datasets/szymonjwiak/nba-play-by-play-data-1997-2023/data
```

click **Download** for archive.zip and unzip it

ensure that archive is in the same parent directory as the project repo

move it to project root on mac

```bash
mv archive STSCI4981-SPORTSANALYTICS-PROJECT/data
```
