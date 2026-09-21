from ser.data.corpora import CORPORA


def _touch(root, *names):
    for n in names:
        p = root / "nested" / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()


def _one(name, root):
    out = CORPORA[name].parse(root)
    assert len(out) == 1
    return out[0]


def test_emodb_a_means_fear_not_anger(tmp_path):
    _touch(tmp_path, "03a01Aa.wav")
    u = _one("emodb", tmp_path)
    assert (u.speaker, u.sex, u.label) == ("03", "m", "fear")


def test_emodb_female_speaker_and_boredom(tmp_path):
    _touch(tmp_path, "08b02Lb.wav")
    u = _one("emodb", tmp_path)
    assert (u.speaker, u.sex, u.label) == ("08", "f", "boredom")


def test_ravdess(tmp_path):
    _touch(tmp_path, "03-01-08-02-01-01-12.wav")
    u = _one("ravdess", tmp_path)
    assert (u.speaker, u.sex, u.label) == ("12", "f", "surprise")


def test_ravdess_skips_song_files(tmp_path):
    _touch(tmp_path, "03-02-05-01-01-01-01.wav")     # vocal channel 02 = song
    assert CORPORA["ravdess"].parse(tmp_path) == []


def test_cremad_with_demographics(tmp_path):
    _touch(tmp_path, "1001_DFA_ANG_XX.wav")
    (tmp_path / "VideoDemographics.csv").write_text("ActorID,Age,Sex,Race,Ethnicity\n1001,51,Male,Caucasian,Not Hispanic\n")
    u = _one("cremad", tmp_path)
    assert (u.speaker, u.sex, u.label) == ("1001", "m", "anger")


def test_mesd_pseudo_speaker(tmp_path):
    _touch(tmp_path, "Happiness_C_B_cama.wav")
    u = _one("mesd", tmp_path)
    assert (u.speaker, u.sex, u.label) == ("C_B", None, "happiness")
    assert CORPORA["mesd"].speaker_independent is False


def test_emouerj(tmp_path):
    _touch(tmp_path, "w03s02.wav")
    u = _one("emouerj", tmp_path)
    assert (u.speaker, u.sex, u.label) == ("w03", "f", "sadness")


def test_unparseable_names_are_skipped(tmp_path):
    _touch(tmp_path, "README.wav", "notes_final.wav")
    for corpus in CORPORA.values():
        assert corpus.parse(tmp_path) == []


def test_languages():
    assert {k: c.language for k, c in CORPORA.items()} == {
        "emodb": "de", "ravdess": "en", "cremad": "en", "mesd": "es", "emouerj": "pt"}
