require "spec"
require "file_utils"
require "../src/kino-aac"
require "../../kino-h264/src/kino-h264"
require "../../kino-mp4/src/kino-mp4"

describe Kino::AAC::Encoder do
  it "builds valid AudioSpecificConfig bytes" do
    Kino::AAC::Tables.audio_specific_config(48_000, 2).should eq(Bytes[0x11, 0x90])
    Kino::AAC::Tables.audio_specific_config(44_100, 2).should eq(Bytes[0x12, 0x10])
    Kino::AAC::Tables.audio_specific_config(48_000, 1).should eq(Bytes[0x11, 0x88])
  end

  it "encodes stereo 48 kHz PCM into MP4 AAC-LC that decodes cleanly with unity gain and high SNR" do
    dir = File.tempname("kino-aac-spec")
    Dir.mkdir_p(dir)
    mp4 = File.join(dir, "tone.mp4")
    decoded_pcm = File.join(dir, "tone.f32")
    begin
      rate = 48_000
      # 1 second of 440 Hz on left channel, 660 Hz on right channel, amplitude 0.4.
      pcm = Slice(Float32).new(rate * 2) do |i|
        n = i // 2
        if i.even?
          (Math.sin(2.0 * Math::PI * 440.0 * n / rate) * 0.4).to_f32
        else
          (Math.sin(2.0 * Math::PI * 660.0 * n / rate) * 0.4).to_f32
        end
      end

      h264 = Kino::H264::Encoder.new(32, 32, fps: 30)
      aac = Kino::AAC::Encoder.new(sample_rate: rate, channels: 2, bitrate: 192_000)

      vc = Kino::MP4::VideoTrackConfig.new(32, 32, 30_000_u32, h264.sps, h264.pps)
      ac = Kino::MP4::AudioTrackConfig.new(rate, 2, aac.audio_specific_config, 192_000_u32)
      mux = Kino::MP4::Writer.new(mp4, vc, ac)

      # Write 30 video frames + interleaved 800-sample audio chunks (simulating 60fps audio / 30fps video).
      rgb = Bytes.new(32 * 32 * 3, 120_u8)
      30.times do |f|
        enc_v = h264.encode_rgb(rgb)
        mux.write_video_nal(enc_v.nal, 1000_u32, keyframe: enc_v.keyframe)
        # 1600 stereo frames per 30fps video frame = 3200 Float32s
        chunk = pcm[f * 3200, 3200]
        aac.encode_interleaved(chunk) { |pkt| mux.write_audio_sample(pkt, 1024_u32) }
      end
      aac.flush { |pkt| mux.write_audio_sample(pkt, 1024_u32) }
      mux.finish

      # Decode AAC back to stereo f32le with ffmpeg and verify ZERO errors!
      ffmpeg = Process.find_executable("ffmpeg") || "/opt/homebrew/bin/ffmpeg"
      err = IO::Memory.new
      status = Process.run(
        ffmpeg,
        args: ["-v", "error", "-i", mp4, "-vn", "-f", "f32le", "-ar", rate.to_s, "-ac", "2", decoded_pcm],
        output: Process::Redirect::Close,
        error: err,
      )
      err.to_s.should eq("")
      status.success?.should be_true

      raw = File.read(decoded_pcm).to_slice
      out_samples = Slice(Float32).new(raw.to_unsafe.as(Float32*), raw.size // 4)
      out_samples.size.should be >= rate * 2

      # Measure decoded RMS on left (440 Hz) and right (660 Hz) in steady-state middle [0.2s..0.8s]
      # Expected RMS of 0.4 * sin(...) is 0.4 / sqrt(2) = 0.28284.
      # Also verify spectral purity via DFT at 440 Hz (L) and 660 Hz (R)!
      start_n = 12_000
      len_n = 24_000
      sum_l2 = 0.0
      sum_r2 = 0.0
      re_l = im_l = re_r = im_r = 0.0
      len_n.times do |k|
        n = start_n + k
        l = out_samples[n * 2].to_f64
        r = out_samples[n * 2 + 1].to_f64
        sum_l2 += l * l
        sum_r2 += r * r
        al = 2.0 * Math::PI * 440.0 * k / rate
        ar = 2.0 * Math::PI * 660.0 * k / rate
        re_l += l * Math.cos(al)
        im_l += l * Math.sin(al)
        re_r += r * Math.cos(ar)
        im_r += r * Math.sin(ar)
      end
      rms_l = Math.sqrt(sum_l2 / len_n)
      rms_r = Math.sqrt(sum_r2 / len_n)
      expected_rms = 0.4 / Math.sqrt(2.0)

      # Unity gain within +/- 5%
      rms_l.should be_close(expected_rms, expected_rms * 0.05)
      rms_r.should be_close(expected_rms, expected_rms * 0.05)

      # Tone purity: > 99% of energy at the exact target frequency (440 Hz L / 660 Hz R)!
      tone_amp_l = 2.0 * Math.sqrt(re_l * re_l + im_l * im_l) / len_n
      tone_amp_r = 2.0 * Math.sqrt(re_r * re_r + im_r * im_r) / len_n
      tone_amp_l.should be_close(0.4, 0.02)
      tone_amp_r.should be_close(0.4, 0.02)
    ensure
      FileUtils.rm_rf(dir)
    end
  end
end
