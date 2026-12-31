# Music genre classification on GTZAN

Alessandro Potenza, Camilla Sed

GTZAN is 1,000 clips of 30 seconds in ten genres. Many clips are by the same artists, so a model can score well by recognising who is playing. This repository measures how much that is worth, and scores pretrained audio models on artists they were not trained on.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/genres-dark.svg">
  <img src="results/genres-light.svg" alt="The network of 2025 is right on 88.5% of the pieces when a song may be on both sides, 80.9% when songs are kept whole and 72.3% when artists are kept apart. Pretrained models with artists kept apart go from 82.7% to 93.6%.">
</picture>

929 clips, five-fold cross-validation. The lines are 95% intervals, computed by drawing whole artists.

## How much the split is worth

The same network, on the same clips, cut in pieces of 3 seconds. Only what may be on both sides of the split changes. Two random seeds each.

| What is kept apart | Right on pieces | Right on whole clips |
| --- | --- | --- |
| nothing: pieces of one song may be on both sides | 88.5% (86.5 to 90.3) | 95.6% (94.0 to 97.0) |
| songs | 80.9% (78.1 to 83.4) | 88.0% (85.3 to 90.5) |
| artists | 72.3% (68.2 to 76.2) | 79.7% (75.6 to 83.4) |

The first row is the way the 90.4% of this project was measured in 2025: pieces of one song were in training and in validation. The second is the way its 82.3% was measured.

## Pretrained models

Six published audio models, used as they are. Each clip becomes one vector per window of 10 seconds, and a logistic regression is trained on those. The split is the one of Kereliuk, Sturm and Larsen, used by the papers in the next table: repeated and mislabelled clips are out, and no artist is on two sides.

| Model | 290 test clips | 929 clips, cross-validated |
| --- | --- | --- |
| Audio Flamingo 3 | 92.1% (85.9 to 96.6) | 93.6% (91.1 to 95.7) |
| MuQ + Audio Flamingo 3, chosen before the test | 90.0% (83.1 to 95.2) | 93.5% (91.4 to 95.5) |
| MuQ-MuLan | 90.3% (85.2 to 94.3) | 90.6% (87.9 to 93.0) |
| MuQ | 82.8% (72.8 to 90.3) | 88.4% (85.3 to 91.2) |
| Music Flamingo | 90.0% (84.3 to 94.4) | 87.7% (84.0 to 90.8) |
| MERT | 79.0% (69.9 to 87.1) | 84.2% (80.5 to 87.5) |
| CLAP | 79.3% (70.0 to 86.4) | 82.7% (78.2 to 86.7) |

The test column is trained on the 442 training clips, as in the papers. With the 197 validation clips added, MuQ + Audio Flamingo 3 gets 92.8%.

Published on the same dataset, with a trained classifier on a frozen model:

| Model | Test accuracy | Source |
| --- | --- | --- |
| AF-Whisper, the audio encoder of Audio Flamingo 3 | 91.4% | [Music Flamingo, table 5](https://arxiv.org/abs/2511.10289) |
| MuQ | 85.6 ± 0.7% | [MuQ, table 1](https://arxiv.org/abs/2501.01108) |
| MERT | 78.6% | [MuQ, table 1](https://arxiv.org/abs/2501.01108) |

The Music Flamingo paper takes the task from the MARBLE benchmark, which uses this split; it does not name the split itself.

On 290 clips the interval is about five points wide on each side, so the best rows of the two tables cannot be told apart.

### How the choice was made

1. The layer, the strength of the regularisation and the set of models were chosen by cross-validation on training and validation clips, with artists kept apart. The choice was committed before the test.
2. The first round had four models. It chose MuQ + MuQ-MuLan, which got 90.3% on the test.
3. The two models of NVIDIA were added after that result was known, because of the 91.4% above. The second round chose MuQ + Audio Flamingo 3. It got 90.0%, and Audio Flamingo 3 alone got 92.1%: the choice was not the best on the test, and it stays as it was made.

`results/` has both rounds.

### What to keep in mind

- The pretrained models heard large collections of music. Whether songs of GTZAN were among them is not known here.
- `laion/larger_clap_music` is not used: its published weights lack the statistics of the first normalisation, and it scores 37% in cross-validation. `larger_clap_music_and_speech` is complete.
- The weights of MuQ, MuQ-MuLan, MERT and the two of NVIDIA are for non-commercial use.

## Run it

Python 3.10 or later. The audio comes from [Kaggle](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification); the list of artists and the split are downloaded and checked by the code.

```bash
pip install -e ".[encoders,cnn]"
AUDIO=path/to/genres_original
python -m mgc.bench embed $AUDIO        # one to four seconds per clip and model on a CPU
python -m mgc.bench choose
python -m mgc.bench test                # refuses to run twice
python -m mgc.bench everyone
python -m mgc.leak $AUDIO data runs pieces 0 1   # then songs, artists: hours each on a CPU
python -m mgc.bench leak runs
python -m mgc.figure
```

## The project of 2025

`notebooks/` has the original work, with its outputs: three networks on GTZAN, and the best of them trained again on other collections. In these numbers songs are kept whole and artists are not kept apart.

| Dataset | Network | Test accuracy |
| --- | --- | --- |
| GTZAN | U-Net encoder | 82.3% |
| GTZAN | ResSE | 79.8% |
| GTZAN | VGG | 75.2% |
| Indian music | U-Net encoder | 72.2% |
| Tabla | U-Net encoder | 96.5% |
| FMA small | U-Net encoder | 41.1% |

## Sources

- B. L. Sturm, [The GTZAN dataset: its contents, its faults, their effects on evaluation, and its future use](https://arxiv.org/abs/1306.1461), 2013.
- C. Kereliuk, B. L. Sturm, J. Larsen, [Deep learning and music adversaries](https://arxiv.org/abs/1507.04761), 2015.
