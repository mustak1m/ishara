# Word model v3 (opt-in: add ?words=v3 to the URL)

- Network: Hoyeol Sohn (hoyso48), 1st place, Google - Isolated Sign Language Recognition. MIT, see LICENSE.
  Source: https://github.com/hoyso48/Google---Isolated-Sign-Language-Recognition-1st-place-solution
- This ONNX file is a third-party rebuild from the published TFLite weights, taken from
  https://github.com/alexandermulholland92/hand-tracker/releases/tag/sign-models-1 (not verified against the original).
- sha256: f40b5da60c019a2e5118c4b11108bdbdedd4038940ecc6167093369e973cac65
- Training data: PopSign ASL signs released for that contest (CC BY 4.0).

# Extra words (?words=v5)

`addon.json`: linear classifier on v3 features, trained on ASL Citizen clips (Microsoft Research License, non-commercial research use only).
