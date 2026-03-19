from tts.tts_engine import SiliconFlowTTSEngine

engine = SiliconFlowTTSEngine()

engine.synthesize(
    text="当然记得，你是吴克，喜欢当配音演员，对吗？",
    output_path="wuke.wav",
    reference_audio="reference.wav",
)