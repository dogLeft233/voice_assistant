from tts.tts_engine import SiliconFlowTTSEngine

engine = SiliconFlowTTSEngine()

engine.synthesize(
    text="我是谁？",
    output_path="geping_who.wav",
    reference_audio="reference.wav",
)