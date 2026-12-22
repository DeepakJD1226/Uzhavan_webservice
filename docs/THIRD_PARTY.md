# Model sources and licensing
- Tamil MMS: https://huggingface.co/facebook/mms-tts-tam — Meta, native Tamil VITS; CC-BY-NC 4.0. Research/noncommercial use only under that license.
- Plant classifier: https://huggingface.co/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification — PlantVillage-trained MobileNetV2, 38 labels; license field "other". Do not infer commercial permission or field accuracy.
- SigLIP: https://huggingface.co/google/siglip-base-patch16-224
- Whisper small: https://huggingface.co/Systran/faster-whisper-small
- BGE-M3: https://huggingface.co/BAAI/bge-m3
- Qwen: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- Optional edge-tts: https://github.com/rany2/edge-tts — network speech service, not the default.
- PlantVillage test fixtures may overlap classifier training data; they are smoke tests only.
- Bundled Tamil font license is in app/static/fonts/OFL.txt.
Weights are downloaded separately. Consult each model card and dependency license before distribution or deployment.
Agricultural evidence links, access dates and unreviewed status are recorded in app/data/knowledge.json.
NHB tomato disease guidance supports the added Septoria/mosaic records. Outdated chemical recommendations from source documents are not copied.
