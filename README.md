# kino-aac

ADTS encoding is available directly through `Kino::AAC.encode_adts(io, samples, sample_rate: 48000, channels: 2, bitrate: 192000)`. Require `kino-aac`; no runtime dependency on Kino, H.264 or MP4 is needed. Combine raw AAC packets and AudioSpecificConfig with a separate container shard when needed.

Run `crystal spec` to run the shard specs.
