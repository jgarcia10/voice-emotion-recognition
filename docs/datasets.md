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
