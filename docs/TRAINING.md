# Add a trained image classifier

The supplied notebook contains training code, not a saved classifier checkpoint. A reproducible application cannot infer those fitted coefficients from code alone.

## Export the original fitted model

If your original notebook session still has its fitted `classifier`, inspect `scripts/export_notebook_classifier.py`. Run its code only in that trusted session after training has finished. It exports numerical NPZ weights and a JSON class map/metadata; copy both into this project's `models/` folder. It never loads an untrusted pickle.

The export mapping deliberately does not invent labels for unsupported crops/diseases. The original healthy label is mapped only as documented in that script; verify the actual training labels before using it. The new application supports a different, limited set of disease IDs. An unsupported class requires a reviewed knowledge record and class mapping before it can drive advice.

## Train a new head

Create a CSV using the columns in `evaluation/image_manifest_template.csv`:

- `path`: image path relative to the manifest's directory.
- `label`: a condition ID from `evaluation/evidence_catalogue.csv`, `healthy_<crop-id>`, or `unknown`.
- `split`: `train`, `dev` or `test`.
- `group_id`: a stable plant/farm/capture-session group; related images must remain in the same split.

Do not place augmentations, near-duplicates or leaves from the same capture session in different splits. The script checks group leakage and identical bytes; it cannot detect every near-duplicate. Include healthy, nonplant, pest, nutrient/water-stress and other unknown examples. Obtain consent and remove personal location information where appropriate.

```bash
python scripts/train_classifier.py path/to/manifest.csv --output models --accept-threshold 0.8
```

The script computes **L2-normalised SigLIP embeddings**, fits a logistic-regression head with fixed seed 2026, fits temperature on the development split, and evaluates the untouched test split. It exports `classifier.npz`, `classifier.json`, per-class precision/recall/F1, confusion matrix, log loss and raw test predictions. The fixed regularisation and acceptance threshold are baseline settings; choose any changes using development data only, then run the final test once.

A dev-fitted temperature is not evidence of field calibration. Report class counts, per-class results, abstention/coverage, calibration and external Tamil Nadu field performance separately. Keep the image licences, collection protocol, split manifest and model revisions with your experiment. Use your own data or datasets you are authorised to use; no training images or trained classifier are included here.

At inference, the app applies additional conservative agreement, crop and margin gates. Head-only test accuracy is therefore different from end-to-end system performance. Evaluate both, including rejected images.
