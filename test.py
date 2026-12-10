from audio import read_audio, write_audio

path = "data/crowd/199277__kentvideoproduction__applause.wav"
samples, sample_rate = read_audio(path)

print("Tần số:", sample_rate, "Hz")
print("Số mẫu và số kênh:", samples.shape)

write_audio("data/crowd/applause_44100_test.wav", samples)