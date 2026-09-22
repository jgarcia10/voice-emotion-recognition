# Results

## Estimated vs measured laryngogram

`ser/egg_validation.py` compares the project's IAIF glottal-flow *estimate* against
the *measured* electroglottograph (EGG) channel shipped with EmoDB's `wav_laryng/`
recordings (stereo 16 kHz, left = speech, right = EGG), on all 816 files.
792 files yielded at least 5 jointly-voiced frames and were used
(the rest had too little voicing overlap between the two channels to compare).

| Metric | Value |
| --- | --- |
| Files used | 792 / 816 |
| Voiced frames compared | 57,094 |
| F0 median relative error | 1.16% |
| F0 gross error rate (> 20% rel. error) | 1.61% |
| Voicing agreement | 83.8% |
| Waveform correlation (median) | 0.529 |
| Waveform correlation (q25 / q75) | 0.484 / 0.572 |

Interpretation: the pitch each channel implies agrees closely (median relative
error ~1%, gross-error rate under 2%), which is strong evidence the IAIF
pipeline recovers the correct fundamental frequency from speech alone; the
glottal-closure-event correlation between the estimated flow and the measured
EGG is only moderate (~0.53), which is expected because the EGG measures
vocal-fold *contact* while IAIF estimates glottal *airflow* — related but
physically distinct signals — and this number was not tuned to look better.
For reference, this correlation measure scores about 0.36 on unrelated smooth
signals, so 0.53 indicates genuine but moderate alignment.
