from tts.tts_engine import SiliconFlowTTSEngine

engine = SiliconFlowTTSEngine()

engine.synthesize(
    text="我叫千早爱音",
    output_path="chihaya.wav",
    reference_audio="reference_anon.mp3",
)