# Data

This project uses **GAMEEMO** (Alakus, Gonen & Turkoglu, 2020), which is not redistributed here.

1. Download it from Mendeley Data: https://doi.org/10.17632/b3pn4kwpmn.3
2. Unzip into `data/GAMEEMO/`. The loader searches `data/GAMEEMO/*/GAMEEMO/`, so the
   long top-level folder name from the zip can stay as it is.
3. Check that this file exists:
   `data/GAMEEMO/<zip folder>/GAMEEMO/(S01)/Preprocessed EEG Data/.csv format/S01G1AllChannels.csv`
4. Run `python src/loader.py`. It should report 33,264 epochs, 8,316 per class.

`data/GAMEEMO/` is gitignored.
