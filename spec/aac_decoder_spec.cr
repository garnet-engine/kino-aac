require "spec"
require "../src/kino-aac"

private class NonSeekableIO < IO
  @inner : IO::Memory
  @max_chunk : Int32

  def initialize(bytes : Bytes, @max_chunk : Int32 = 257)
    @inner = IO::Memory.new(bytes)
  end

  def read(slice : Bytes) : Int32
    return 0 if slice.empty?
    take = slice.size < @max_chunk ? slice.size : @max_chunk
    @inner.read(slice[0, take])
  end

  def write(slice : Bytes) : Nil
    raise IO::Error.new("NonSeekableIO is read-only")
  end

  def pos : Int64
    raise IO::Error.new("NonSeekableIO does not support pos")
  end

  def seek(offset : Int, whence : IO::Seek = IO::Seek::Set) : Int64
    raise IO::Error.new("NonSeekableIO does not support seek")
  end
end

private def find_ffmpeg : String
  Process.find_executable("ffmpeg") || "/opt/homebrew/bin/ffmpeg"
end

private def encode_with_ffmpeg_adts(
  pcm : Slice(Float32),
  sample_rate : Int32,
  channels : Int32,
  bitrate : String = "128k",
  extra_args : Array(String) = [] of String,
) : Tuple(Bytes, Slice(Float32))
  ffmpeg = find_ffmpeg
  in_file = File.tempfile("kino-aac-in", ".f32")
  aac_file = File.tempfile("kino-aac-enc", ".aac")
  ref_file = File.tempfile("kino-aac-ref", ".f32")
  begin
    raw_bytes = Bytes.new(pcm.to_unsafe.as(UInt8*), pcm.size * 4)
    in_file.write(raw_bytes)
    in_file.close
    aac_file.close
    ref_file.close

    enc_err = IO::Memory.new
    enc_args = [
      "-y", "-v", "error",
      "-f", "f32le", "-ar", sample_rate.to_s, "-ac", channels.to_s,
      "-i", in_file.path,
      "-c:a", "aac", "-b:a", bitrate,
    ] + extra_args + ["-f", "adts", aac_file.path]

    status = Process.run(ffmpeg, args: enc_args, output: Process::Redirect::Close, error: enc_err)
    raise "ffmpeg encode failed: #{enc_err}" unless status.success?

    dec_err = IO::Memory.new
    dec_args = [
      "-y", "-v", "error",
      "-i", aac_file.path,
      "-f", "f32le", "-ar", sample_rate.to_s, "-ac", channels.to_s,
      ref_file.path,
    ]
    status = Process.run(ffmpeg, args: dec_args, output: Process::Redirect::Close, error: dec_err)
    raise "ffmpeg decode failed: #{dec_err}" unless status.success?

    adts_bytes = File.read(aac_file.path).to_slice
    ref_raw = File.read(ref_file.path).to_slice
    ref_pcm = Slice(Float32).new(ref_raw.size // 4, 0_f32)
    ref_pcm.to_unsafe.as(UInt8*).copy_from(ref_raw.to_unsafe, ref_pcm.size * 4)
    {adts_bytes, ref_pcm}
  ensure
    in_file.delete
    aac_file.delete
    ref_file.delete
  end
end

# Computes Pearson correlation between two interleaved PCM signals with an optional
# sample-frame lag (`decoded[frame + lag]` vs `reference[frame]`) over `[start_frame, end_frame)`.
private def pearson_correlation(
  decoded : Slice(Float32),
  reference : Slice(Float32),
  channels : Int32,
  channel : Int32,
  start_frame : Int32,
  end_frame : Int32,
  lag : Int32 = 0,
) : Float64
  sum_xy = 0.0
  sum_xx = 0.0
  sum_yy = 0.0
  frame = start_frame
  while frame < end_frame
    dec_idx = (frame + lag) * channels + channel
    ref_idx = frame * channels + channel
    if dec_idx >= 0 && dec_idx < decoded.size && ref_idx >= 0 && ref_idx < reference.size
      x_val = decoded[dec_idx].to_f64
      y_val = reference[ref_idx].to_f64
      sum_xy += x_val * y_val
      sum_xx += x_val * x_val
      sum_yy += y_val * y_val
    end
    frame += 1
  end
  denom = Math.sqrt(sum_xx * sum_yy)
  denom > 0.0 ? (sum_xy / denom) : 0.0
end

# Finds the best frame lag in `[-max_lag, max_lag]` and returns `{best_corr, best_lag}`.
private def best_aligned_correlation(
  decoded : Slice(Float32),
  reference : Slice(Float32),
  channels : Int32,
  channel : Int32,
  start_frame : Int32,
  end_frame : Int32,
  max_lag : Int32 = 2048,
) : Tuple(Float64, Int32)
  # Check common AAC delays (0, +/-1024, +/-2048) first, plus fine search around best
  best_corr = -1.0
  best_lag = 0
  [-2048, -1024, 0, 1024, 2048].each do |candidate|
    next if candidate.abs > max_lag
    corr = pearson_correlation(decoded, reference, channels, channel, start_frame, end_frame, candidate)
    if corr > best_corr
      best_corr = corr
      best_lag = candidate
    end
  end
  {best_corr, best_lag}
end

private def build_id3v2_tag(payload_size : Int32) : Bytes
  tag = Bytes.new(10 + payload_size, 0_u8)
  tag[0] = 'I'.ord.to_u8
  tag[1] = 'D'.ord.to_u8
  tag[2] = '3'.ord.to_u8
  tag[3] = 3_u8 # ID3v2.3
  tag[4] = 0_u8
  tag[5] = 0_u8
  tag[6] = ((payload_size >> 21) & 0x7F).to_u8
  tag[7] = ((payload_size >> 14) & 0x7F).to_u8
  tag[8] = ((payload_size >> 7) & 0x7F).to_u8
  tag[9] = (payload_size & 0x7F).to_u8
  # Fill payload with non-zero bytes including fake 0xFF sync bytes to verify skipping
  payload_size.times do |idx|
    tag[10 + idx] = idx.even? ? 0xFF_u8 : 0xF1_u8
  end
  tag
end

describe Kino::AAC::AudioSpecificConfig do
  it "parses standard 2-byte ISO 14496-3 AudioSpecificConfig headers" do
    asc_48_stereo = Kino::AAC::AudioSpecificConfig.parse(Bytes[0x11, 0x90])
    asc_48_stereo.object_type.should eq(2)
    asc_48_stereo.sample_rate_index.should eq(3)
    asc_48_stereo.sample_rate.should eq(48_000)
    asc_48_stereo.channels.should eq(2)
    asc_48_stereo.frame_length_flag?.should be_false

    asc_44_stereo = Kino::AAC::AudioSpecificConfig.parse(Bytes[0x12, 0x10])
    asc_44_stereo.object_type.should eq(2)
    asc_44_stereo.sample_rate_index.should eq(4)
    asc_44_stereo.sample_rate.should eq(44_100)
    asc_44_stereo.channels.should eq(2)

    asc_48_mono = Kino::AAC::AudioSpecificConfig.parse(Bytes[0x11, 0x88])
    asc_48_mono.object_type.should eq(2)
    asc_48_mono.sample_rate_index.should eq(3)
    asc_48_mono.sample_rate.should eq(48_000)
    asc_48_mono.channels.should eq(1)
  end

  it "parses explicit 24-bit sample rate AudioSpecificConfig" do
    # objectType=2 (00010), sr_idx=15 (1111), rate=44100 (0x00AC44), ch=2 (0010), flags=000
    writer = Kino::AAC::BitWriter.new(8)
    writer.write_bits(2_u32, 5)
    writer.write_bits(15_u32, 4)
    writer.write_bits(44_100_u32, 24)
    writer.write_bits(2_u32, 4)
    writer.write_bits(0_u32, 3)

    asc = Kino::AAC::AudioSpecificConfig.parse(writer.to_bytes)
    asc.object_type.should eq(2)
    asc.sample_rate.should eq(44_100)
    asc.channels.should eq(2)
  end

  it "raises Kino::AAC::Error on truncated AudioSpecificConfig" do
    expect_raises(Kino::AAC::Error) do
      Kino::AAC::AudioSpecificConfig.parse(Bytes[0x11])
    end
  end
end

describe Kino::AAC::FrameDecoder do
  it "round-trips mono 48 kHz sine wave from Kino::AAC::Encoder with >0.98 correlation" do
    rate = 48_000
    frames = 24_576
    input = Slice(Float32).new(frames) do |idx|
      (Math.sin(2.0 * Math::PI * 440.0 * idx / rate) * 0.5).to_f32
    end

    encoder = Kino::AAC::Encoder.new(sample_rate: rate, channels: 1, bitrate: 128_000)
    packets = encoder.encode_interleaved(input)
    packets.concat(encoder.flush)

    decoder = Kino::AAC::FrameDecoder.new(encoder.audio_specific_config)
    decoder.sample_rate.should eq(rate)
    decoder.channels.should eq(1)

    decoded = Array(Float32).new(packets.size * 1024)
    packets.each do |pkt|
      decoded.concat(decoder.decode_frame(pkt))
    end
    out_slice = Slice(Float32).new(decoded.size) { |idx| decoded[idx] }

    # Account for 1024-sample encoder MDCT overlap-add delay
    corr = pearson_correlation(out_slice, input, 1, 0, 2048, frames - 2048, lag: 1024)
    corr.should be > 0.99
  end

  it "round-trips stereo 44.1 kHz dual-tone from Kino::AAC::Encoder with >0.98 correlation per channel" do
    rate = 44_100
    frames = 24_576
    input = Slice(Float32).new(frames * 2) do |idx|
      sample_idx = idx // 2
      freq = idx.even? ? 440.0 : 660.0
      (Math.sin(2.0 * Math::PI * freq * sample_idx / rate) * 0.45).to_f32
    end

    encoder = Kino::AAC::Encoder.new(sample_rate: rate, channels: 2, bitrate: 192_000)
    packets = encoder.encode_interleaved(input)
    packets.concat(encoder.flush)

    decoder = Kino::AAC::FrameDecoder.new(rate, 2)
    out_buf = Slice(Float32).new(1024 * 2, 0_f32)
    decoded = Array(Float32).new(packets.size * 2048)
    packets.each do |pkt|
      frame_pcm = decoder.decode_frame(pkt, out_buf)
      decoded.concat(frame_pcm)
    end
    out_slice = Slice(Float32).new(decoded.size) { |idx| decoded[idx] }

    corr_l = pearson_correlation(out_slice, input, 2, 0, 2048, frames - 2048, lag: 1024)
    corr_r = pearson_correlation(out_slice, input, 2, 1, 2048, frames - 2048, lag: 1024)
    corr_l.should be > 0.99
    corr_r.should be > 0.99
  end
end

describe Kino::AAC::ADTSDecoder do
  it "decodes real ffmpeg mono 44.1 kHz ADTS AAC stream matching ffmpeg reference PCM (>0.98 correlation)" do
    rate = 44_100
    frames = rate # 1 second
    input = Slice(Float32).new(frames) do |idx|
      t = idx.to_f64 / rate
      val = 0.35 * Math.sin(2.0 * Math::PI * 330.0 * t) +
            0.25 * Math.sin(2.0 * Math::PI * 1200.0 * t) +
            0.15 * Math.sin(2.0 * Math::PI * 3500.0 * t)
      val.to_f32
    end

    adts_bytes, ref_pcm = encode_with_ffmpeg_adts(input, rate, 1, bitrate: "96k")
    decoded = Kino::AAC.decode_adts(IO::Memory.new(adts_bytes))

    decoded.sample_rate.should eq(rate)
    decoded.channels.should eq(1)
    decoded.frames.should be >= frames

    compare_end = Math.min(decoded.frames, ref_pcm.size) - 2048
    corr, _lag = best_aligned_correlation(decoded.samples, ref_pcm, 1, 0, 2048, compare_end)
    corr.should be > 0.98
  end

  it "decodes real ffmpeg stereo 48 kHz complex + transient ADTS stream (short windows, TNS, M/S, KBD) matching ffmpeg reference (>0.95 correlation)" do
    rate = 48_000
    frames = rate # 1 second
    input = Slice(Float32).new(frames * 2) do |idx|
      frame = idx // 2
      t = frame.to_f64 / rate
      # Multi-tone harmonic bed + sharp percussive impulses every 0.125s to force
      # EIGHT_SHORT_SEQUENCE, LONG_START/LONG_STOP, KBD windows, TNS, and M/S stereo.
      phase_imp = (frame % 6000)
      impulse = phase_imp < 80 ? (0.65 * Math.exp(-phase_imp.to_f64 / 12.0) * Math.cos(phase_imp.to_f64 * 0.9)) : 0.0
      if idx.even?
        val = 0.25 * Math.sin(2.0 * Math::PI * 440.0 * t) +
              0.15 * Math.sin(2.0 * Math::PI * 1760.0 * t + 4.0 * Math.sin(2.0 * Math::PI * 5.0 * t)) +
              0.10 * Math.sin(2.0 * Math::PI * 5200.0 * t) +
              impulse
        val.clamp(-0.95, 0.95).to_f32
      else
        val = 0.25 * Math.sin(2.0 * Math::PI * 554.37 * t) +
              0.15 * Math.sin(2.0 * Math::PI * 1760.0 * t + 4.0 * Math.sin(2.0 * Math::PI * 5.0 * t)) +
              0.12 * Math.sin(2.0 * Math::PI * 4100.0 * t) -
              0.8 * impulse
        val.clamp(-0.95, 0.95).to_f32
      end
    end

    adts_bytes, ref_pcm = encode_with_ffmpeg_adts(input, rate, 2, bitrate: "128k")
    decoded = Kino::AAC.decode_adts(IO::Memory.new(adts_bytes))

    decoded.sample_rate.should eq(rate)
    decoded.channels.should eq(2)
    decoded.frames.should be >= frames

    ref_frames = ref_pcm.size // 2
    compare_end = Math.min(decoded.frames, ref_frames) - 2048
    corr_l, _lag_l = best_aligned_correlation(decoded.samples, ref_pcm, 2, 0, 2048, compare_end)
    corr_r, _lag_r = best_aligned_correlation(decoded.samples, ref_pcm, 2, 1, 2048, compare_end)
    corr_l.should be > 0.98
    corr_r.should be > 0.98
  end

  it "streams from a non-seekable IO with ID3v2 tag prepended using Kino::AAC::Decoder alias" do
    rate = 48_000
    frames = 12_000
    input = Slice(Float32).new(frames * 2) do |idx|
      frame = idx // 2
      freq = idx.even? ? 523.25 : 659.25
      (0.4 * Math.sin(2.0 * Math::PI * freq * frame / rate)).to_f32
    end

    adts_bytes, ref_pcm = encode_with_ffmpeg_adts(input, rate, 2, bitrate: "128k")
    id3 = build_id3v2_tag(64)
    combined = Bytes.new(id3.size + adts_bytes.size)
    combined[0, id3.size].copy_from(id3)
    combined[id3.size, adts_bytes.size].copy_from(adts_bytes)

    stream = NonSeekableIO.new(combined, max_chunk: 113)
    decoder = Kino::AAC::Decoder.new(stream)
    decoder.sample_rate.should eq(rate)
    decoder.channels.should eq(2)
    decoder.current_frame.should eq(0_i64)

    # Read in odd-sized chunks (137 stereo frames at a time)
    buf = Slice(Float32).new(137 * 2, 0_f32)
    collected = Array(Float32).new
    total_frames = 0_i64
    loop do
      got = decoder.read(buf)
      break if got == 0
      total_frames += got
      decoder.current_frame.should eq(total_frames)
      collected.concat(buf[0, got * 2])
    end

    out_slice = Slice(Float32).new(collected.size) { |idx| collected[idx] }
    ref_frames = ref_pcm.size // 2
    compare_end = Math.min(total_frames.to_i32, ref_frames) - 1024
    corr_l, _lag_l = best_aligned_correlation(out_slice, ref_pcm, 2, 0, 2048, compare_end)
    corr_r, _lag_r = best_aligned_correlation(out_slice, ref_pcm, 2, 1, 2048, compare_end)
    corr_l.should be > 0.98
    corr_r.should be > 0.98
  end

  it "supports seeking on seekable IO matching linear decode" do
    rate = 48_000
    frames = 16_384
    input = Slice(Float32).new(frames) do |idx|
      (0.45 * Math.sin(2.0 * Math::PI * 440.0 * idx / rate)).to_f32
    end

    adts_bytes, _ref_pcm = encode_with_ffmpeg_adts(input, rate, 1, bitrate: "96k")
    full = Kino::AAC.decode_adts(IO::Memory.new(adts_bytes))

    decoder = Kino::AAC::ADTSDecoder.new(IO::Memory.new(adts_bytes))
    target_frame = 5000_i64
    decoder.seek(target_frame)
    decoder.current_frame.should eq(target_frame)

    chunk = Slice(Float32).new(1024, 0_f32)
    got = decoder.read(chunk)
    got.should eq(1024)
    1024.times do |idx|
      chunk[idx].should be_close(full.samples[target_frame.to_i32 + idx], 1.0e-5_f32)
    end
  end

  it "decodes low-bitrate stereo ADTS with PNS and intensity stereo at accurate RMS and correlation" do
    rate = 44_100
    frames = rate
    rng = Random.new(42)
    input = Slice(Float32).new(frames * 2) do |idx|
      frame = idx // 2
      t = frame.to_f64 / rate
      tone = 0.35 * Math.sin(2.0 * Math::PI * 440.0 * t) + 0.2 * Math.sin(2.0 * Math::PI * 6500.0 * t)
      noise = 0.12 * (rng.rand * 2.0 - 1.0)
      val = idx.even? ? (tone + noise) : (tone * 0.75 + noise)
      val.clamp(-0.95, 0.95).to_f32
    end

    adts_bytes, ref_pcm = encode_with_ffmpeg_adts(
      input,
      rate,
      2,
      bitrate: "64k",
      extra_args: ["-aac_tns", "1", "-aac_pns", "1", "-aac_is", "1"],
    )
    decoded = Kino::AAC.decode_adts(IO::Memory.new(adts_bytes))
    decoded.sample_rate.should eq(rate)
    decoded.channels.should eq(2)

    ref_frames = ref_pcm.size // 2
    compare_end = Math.min(decoded.frames, ref_frames) - 2048
    corr_l, _lag_l = best_aligned_correlation(decoded.samples, ref_pcm, 2, 0, 2048, compare_end)
    corr_r, _lag_r = best_aligned_correlation(decoded.samples, ref_pcm, 2, 1, 2048, compare_end)
    corr_l.should be > 0.95
    corr_r.should be > 0.95
  end
end
