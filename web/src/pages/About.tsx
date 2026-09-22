import { useEffect, useState } from 'react'
import { Glass } from '../components/Glass'
import { pct } from '../lib/stats'

const DATASETS = [
  ['EmoDB', 'German', '535', '10 speakers', 'Citation required (Burkhardt et al., 2005)'],
  ['RAVDESS', 'English', '1,440', '24 speakers', 'CC BY-NC-SA 4.0'],
  ['CREMA-D', 'English', '7,442', '91 speakers', 'ODbL'],
  ['MESD', 'Spanish (Mexico)', '~1,150', 'speakers not identified', 'CC BY 4.0'],
  ['emoUERJ', 'Portuguese (Brazil)', '377', '8 speakers · 4 emotions', 'CC BY 4.0'],
]

// Measured on independent smooth noise (not real speech), so it's the correlation
// two unrelated signals reach by chance — the floor our EGG comparison is judged against.
const EGG_CORR_BASELINE = 0.36

type EggValidation = {
  n_files: number; n_frames: number
  f0_median_rel_error: number; f0_gross_error_rate: number
  voicing_agreement: number
  waveform_corr_median: number; waveform_corr_q25: number; waveform_corr_q75: number
  example?: unknown
}

export default function About() {
  const [egg, setEgg] = useState<EggValidation>()
  useEffect(() => {
    fetch('/stats/egg_validation.json').then((r) => (r.ok ? r.json() : Promise.reject())).then(setEgg).catch(() => {})
  }, [])

  return (
    <div className="grid gap-5 text-sm leading-relaxed">
      <Glass><h1 className="m-0 text-2xl font-bold">About this project</h1>
        <p>Your voice is resampled to 16 kHz and turned into a log-mel spectrogram (64 bands, 25 ms windows every 10 ms). Convolutional networks read that image. In parallel, 73 handcrafted descriptors — pitch, jitter, shimmer, energy, MFCC statistics and glottal measures — feed the fully connected networks.</p></Glass>
      <Glass><h2 className="m-0 text-base font-semibold">About the laryngogram</h2>
        <p className="mb-0">A laryngograph measures vocal-fold contact with electrodes on the neck. A browser cannot do that, so this app estimates the glottal flow from the audio by iterative adaptive inverse filtering (IAIF). It is an estimate, not a measurement.</p></Glass>
      <Glass><h2 className="m-0 mb-3 text-base font-semibold">Datasets</h2>
        <div className="overflow-x-auto"><table className="w-full text-left text-xs">
          <thead className="text-[var(--muted)]"><tr><th>Corpus</th><th>Language</th><th>Clips</th><th>Speakers</th><th>Licence</th></tr></thead>
          <tbody>{DATASETS.map((r) => <tr key={r[0]} className="border-t border-white/10">{r.map((c, i) => <td key={i} className="py-2 pr-3">{c}</td>)}</tr>)}</tbody>
        </table></div></Glass>
      <Glass><h2 className="m-0 text-base font-semibold">Why the numbers look lower than some papers</h2>
        <p className="mb-0">Every score here is measured on speakers the model never heard. Figures near 100 % in the literature usually come from corpora with two speakers and random splits, where a network can memorise voices instead of emotions.</p></Glass>
      <Glass><h2 className="m-0 text-base font-semibold">Papers</h2>
        <ul className="mb-0 pl-5">
          <li><a className="underline" href="https://www.nature.com/articles/s41598-026-54784-7">Mengist et al., Scientific Reports (2026)</a> — spectrogram and local-feature CNN.</li>
          <li><a className="underline" href="https://doi.org/10.1016/j.procs.2025.04.624">Sareen &amp; Seeja, Procedia Computer Science (2025)</a> — mel spectrogram CNN.</li>
          <li>Burkhardt et al., "A Database of German Emotional Speech", Interspeech 2005.</li></ul></Glass>
      {egg && <Glass><h2 className="m-0 text-base font-semibold">Does the estimate hold up?</h2>
        <p>EmoDB ships real laryngograph recordings. We ran our estimator on the audio channel and compared it with the measured signal.</p>
        <ul className="mb-0 pl-5">
          <li>{egg.n_files.toLocaleString()} files compared</li>
          <li>Median relative F0 error: {pct(egg.f0_median_rel_error)}</li>
          <li>Gross F0 error rate: {pct(egg.f0_gross_error_rate)}</li>
          <li>Median waveform correlation: {pct(egg.waveform_corr_median)}</li>
        </ul>
        <p className="mb-0 mt-3 text-xs text-[var(--muted)]">For reference, this correlation measure scores about {EGG_CORR_BASELINE.toFixed(2)} on unrelated signals, so {egg.waveform_corr_median.toFixed(2)} indicates genuine but moderate alignment.</p>
      </Glass>}
      <Glass><h2 className="m-0 text-base font-semibold">Privacy</h2>
        <p className="mb-0">Your recording is sent to the model server, processed transiently and discarded — nothing is kept. (The server may spool uploads larger than 1 MB to a temporary file while parsing; it is deleted when the request ends.)</p></Glass>
    </div>
  )
}
