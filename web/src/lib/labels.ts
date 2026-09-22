export const ARCH_LABEL: Record<string, string> = {
  scratch_cnn: 'CNN from scratch',
  resnet_ft: 'Fine-tuned ResNet-18',
  dilated_cnn: 'Dilated CNN',
  fusion_cnn: 'Fusion CNN (spectrogram + features)',
  mlp: 'Fully connected',
  mlp_ovr: 'FC one-vs-rest detectors',
}

export const LANG_LABEL: Record<string, string> = {
  de: 'German',
  en: 'English',
  es: 'Spanish',
  pt: 'Portuguese',
  multi: 'Multilingual',
}
