# Version 2 repair
The old default image path produced screening scores but could not accept photo-only disease evidence without a separately trained head. The repair adds a pretrained leaf classifier behind the SigLIP scope screen.
The old frontend retained the previous result after a failed request. Results and audio are now invalidated on new analyses and input edits.
Voice transcription previously accumulated old symptoms. Replacement is now the default; append is explicit.
The robotic eSpeak fallback is replaced by native Tamil MMS, with Tamil-script validation, chunked complete narration and explicit failure for missing weights.
Disease-specific observation targets now personalise all seven-day plans. Source-backed care remains distinguishable from the application's monitoring schedule.
Large models are released between stages. UPDATE_WINDOWS.bat migrates settings, downloads the new models and checks actual model loading.
