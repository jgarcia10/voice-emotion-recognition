# Datasets

Download checks were run on 2026-09-22. "Anonymous" means a scripted download worked with
no account, token or signed agreement.

## Used

| Language | Corpus | Clips | Speakers | Classes | Licence | Source |
|---|---|---|---|---|---|---|
| German | EmoDB | 535 | 10 (5 f, 5 m) | anger, boredom, disgust, fear, happiness, sadness, neutral — **no surprise** | none stated; citing Burkhardt et al. (Interspeech 2005) is required | `http://emodb.bilderbar.info/download/download.zip` |
| English | RAVDESS (speech) | 1,440 | 24 (12 f, 12 m) | big six + neutral + calm | CC BY-NC-SA 4.0 | Zenodo record 1188976 |
| English | CREMA-D | 7,442 | 91 | anger, disgust, fear, happiness, sadness, neutral — **no surprise** | ODbL | Hugging Face `MahiA/CREMA-D`; demographics CSV from the GitHub repo |
| Spanish (Mexican) | MESD | ~1,150 | **no speaker ids** — 3 f, 2 m, 6 children | anger, disgust, fear, happiness, sadness, neutral — **no surprise** | CC BY 4.0 | Mendeley Data `cy34mh68j9` |
| Portuguese (Brazilian) | emoUERJ | 377 | 8 (4 f, 4 m) | **happiness, anger, sadness, neutral only** | CC BY 4.0 | Zenodo record 5427549 |

Consequences:

- Only anger, happiness, sadness and neutral exist in all four languages. Fear and disgust
  exist in German, English and Spanish. Surprise exists only in English (RAVDESS).
  Each model predicts the classes its training data contains, and the web app shows only
  those.
- MESD does not identify speakers, so a speaker-independent split cannot be guaranteed.
  Its pseudo-speaker is voice type × word list. Spanish results carry a
  `speaker_independent: false` flag and the app says so. MESD utterances are single words.
- Portuguese is a 4-class problem on 377 clips. Its scores are not comparable with the
  7-class languages and the comparison page must not rank them together.
- EmoDB, MESD and emoUERJ have 12 or fewer (pseudo-)speakers, so their headline numbers
  come from 5-fold leave-speakers-out cross-validation.

## EmoDB laryngograph recordings

`https://database.syntheticspeech.de/emodb.zip` (113 MB) contains `wav_laryng/`: 816
stereo 16 kHz files with speech on the left channel and the **measured electroglottograph
signal on the right**. The project's laryngogram is estimated from audio (IAIF), because a
browser microphone cannot record EGG; these files are the ground truth against which that
estimate can be validated.

## Considered and rejected

| Corpus | Reason |
|---|---|
| TESS (English) | 2 speakers; the ~100 % accuracies reported on it reflect speaker memorisation |
| SAVEE (English) | Official copy requires registration; only unofficial mirrors are anonymous |
| EmoMatchSpanishDB | Full big six + neutral, but raw audio needs a signed agreement (features only are open) |
| EmoFilm, INTER1SP (Spanish) | Faculty-signed EULA / paid ELRA licence |
| Spanish MEACorpus 2023 | Ships no audio, only a YouTube re-download script |
| VERBO (Portuguese) | The only Portuguese big-six corpus; official download link returns 404, authors must be emailed |
| CORAA-SER (Portuguese) | Three classes (neutral / non-neutral by sex), not emotion categories |

Requesting VERBO and EmoMatchSpanishDB from their authors would give Portuguese and
Spanish the full label set; both slot into `ser/data/corpora.py` as one parser each.

## Verified counts

Downloaded for real and parsed with `ser/data/corpora.py` on 2026-09-22 (`python -m
ser.data.download` then `CORPORA[name].parse(...)`). Every corpus parses 100% of its WAV
files — no filename fell through a parser unmatched.

| Corpus | Parsed / WAVs | Speakers | Label counts |
|---|---|---|---|
| emodb | 535 / 535 | 10 | anger 127, boredom 81, disgust 46, fear 69, happiness 71, sadness 62, neutral 79 |
| ravdess | 1440 / 1440 | 24 | neutral 96, calm 192, happiness 192, sadness 192, anger 192, fear 192, disgust 192, surprise 192 |
| cremad | 7442 / 7442 | 91 | anger 1271, disgust 1271, fear 1271, happiness 1271, neutral 1087, sadness 1271 |
| mesd | 1150 / 1150 | 6 (pseudo-speakers) | anger 191, disgust 192, fear 192, happiness 192, neutral 191, sadness 192 |
| emouerj | 377 / 377 | 8 | anger 94, happiness 91, neutral 92, sadness 100 |

Notes on the fetch itself (all matched the scheme in this file with no adaptation needed):

- **CREMA-D**: `MahiA/CREMA-D` on Hugging Face has exactly the layout assumed — 7442 WAVs
  under `audios/`, named `<actor>_<sentence>_<emotion>_<intensity>.wav` — plus a README and
  `.gitattributes`. `huggingface_hub.list_repo_files` confirmed the count before downloading.
- **MESD**: the Mendeley public API for `cy34mh68j9` returns exactly the JSON shape the
  fetcher expects — a top-level `files` list, each with `filename` and
  `content_details.download_url`. 1150 of the 1152 listed files are `.wav` (the other two
  are non-audio); the ≈1150 estimate in the table above was exact. Downloaded sequentially
  with a 0.2 s pause between files and exponential backoff on 429/5xx, per file and for the
  metadata request.
- **emoUERJ**: the `m01n13.wav` / `w04s14.wav` scheme in the fetch table above (char 0
  sex, chars 1–2 speaker, char 3 emotion, trailing 2 digits) matched all 377 files with no
  correction needed — the "unverified" flag on that row can be dropped.

## Manifest

Built with `python -m ser.data.manifest` on 2026-09-22 (`ser/data/manifest.py`,
`ser/data/splits.py`), from the same downloaded corpora above. 10,944 rows total, one per
utterance, with a globally unique `speaker` (`"<corpus>:<id>"`) and a speaker-independent
`split` assigned per corpus, stratified by sex where known (seed 1337).

```
split             test  train   val
language corpus
de       emodb     107    332    96
en       cremad   1060   5322  1060
         ravdess   240    960   240
es       mesd      432    574   144
pt       emouerj    88    193    96
```

```
label     anger  boredom  calm  disgust  fear  happiness  neutral  sadness  surprise
language
de          127       81     0       46    69         71       79         62        0
en         1463        0   192     1463  1463       1463     1183      1463      192
es          191        0     0      192   192        192      191       192        0
pt           94        0     0        0     0         91       92       100        0
```

Verified after building (see `SubagentHandback`/task-6 report for the full checks):

- No `speaker` value appears in more than one split; every corpus has at least one speaker
  in each of train/val/test.
- `utt_id` is unique across all 10,944 rows (RAVDESS and CREMA-D numeric stems do not
  collide once prefixed with the corpus name).
- Test-speaker sex balance: emodb 1f/1m, ravdess 2f/2m, cremad 6f/7m, emouerj 1f/1m,
  mesd 1f/0m. MESD's imbalance (and its skewed train/val/test row counts above) follows
  from having only 6 pseudo-speakers with very unequal utterance counts (one pseudo-speaker,
  `F_B`, alone accounts for 432 of MESD's 1,150 clips) — not from a bug in the split logic.
  MESD, EmoDB and emoUERJ all fall at or under `SMALL_SPEAKER_THRESHOLD = 12`, so their
  headline numbers should come from `cv_folds` (5-fold, speaker-grouped), not this
  train/val/test split.
- MESD has two pseudo-speakers (`C_A`, `C_B`, the child voices) with `sex=None`;
  `assign_splits` groups missing-sex speakers under a `"u"` bucket via `fillna("u")` so they
  are neither dropped nor left with a NaN split.
