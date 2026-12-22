"""Paste this file into the ORIGINAL notebook after its trained classifier exists.

No retraining is performed. It exports the in-memory LogisticRegression weights
as safe NumPy arrays, preserving classes_ order. Copy both output files to models/.
"""
import json
from pathlib import Path
import numpy as np

LABEL_MAP={
    'Tomato Early Blight':'tomato_early_blight',
    'Tomato Late Blight':'tomato_late_blight',
    'Tomato Bacterial Spot':'tomato_bacterial_spot',
    'Potato Early Blight':'potato_early_blight',
    'Potato Late Blight':'potato_late_blight',
    'Corn Common Rust':'maize_common_rust',
    'Corn Northern Leaf Blight':'maize_leaf_blight',
    'Pepper Bacterial Spot':'chilli_bacterial_spot',
    # The original 'Healthy Plant' was trained on Tomato___healthy only.
    'Healthy Plant':'healthy_tomato',
}


def export_classifier(classifier,disease_labels,output='uzhavan_export'):
    if not all(hasattr(classifier,k) for k in ('coef_','intercept_','classes_')):
        raise ValueError('Pass the fitted LogisticRegression object. Do not guess missing classes_.')
    labels=[]
    for cls in classifier.classes_:
        name=disease_labels[int(cls)] if isinstance(cls,(int,np.integer)) else str(cls)
        labels.append(LABEL_MAP.get(name,'unsupported:'+name))
    folder=Path(output);folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'classifier.npz',coef=classifier.coef_,intercept=classifier.intercept_,labels=np.array(labels))
    meta={'backbone':'google/siglip-base-patch16-224','l2_normalized':True,'temperature':1.0,
          'calibration':'not_calibrated','accept_threshold':.8,
          'origin':'Original user notebook; no new field validation',
          'labels':labels,'note':'Unsupported classes trigger abstention; healthy_tomato does not mean healthy across crops.'}
    (folder/'classifier.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return folder


# Run explicitly in the notebook:
# export_classifier(classifier, DISEASE_LABELS)
# from google.colab import files
# files.download('uzhavan_export/classifier.npz')
# files.download('uzhavan_export/classifier.json')
