module Kino::AAC
  # Pure-Crystal MPEG-4 AAC-LC audio stream encoder (ISO/IEC 14496-3).
  #
  # Produces raw AAC frames (`raw_data_block`, 1024 samples/frame) suitable for
  # MP4 `mp4a` tracks alongside `#audio_specific_config` (`esds`). Supports
  # streaming arbitrarily sized interleaved `Float32` PCM buffers via
  # `#encode_interleaved` + `#flush`.
  class Encoder
    FRAME_SAMPLES = 1024
    MAX_QUANT     = 8191

    getter sample_rate : Int32
    getter channels : Int32
    getter bitrate : Int32
    getter audio_specific_config : Bytes
    getter frames_encoded = 0

    @swb : Array(Int32)
    @num_sfb : Int32
    @mdct : MDCT1024
    @bw : BitWriter

    # Overlap-add 2048-sample history per channel: [0..1023] previous, [1024..2047] current
    @pcm_buf : Array(Slice(Float32))
    # MDCT spectral bins and quantized integers per channel
    @spec : Array(Slice(Float64))
    @quant : Array(Slice(Int32))
    @band_sf : Array(Slice(Int32))
    @band_cb : Array(Slice(Int32))

    # Interleaved PCM accumulation buffer for arbitrary chunk sizes
    @pending : Array(Float32)

    def initialize(@sample_rate : Int32 = 48_000, @channels : Int32 = 2, @bitrate : Int32 = 192_000)
      raise ArgumentError.new("AAC supports 1 or 2 channels, got #{@channels}") unless @channels == 1 || @channels == 2
      raise ArgumentError.new("AAC bitrate must be positive") unless @bitrate > 0
      @audio_specific_config = Tables.audio_specific_config(@sample_rate, @channels)
      @swb = Tables.swb_offsets(@sample_rate)
      @num_sfb = @swb.size - 1
      @mdct = MDCT1024.new
      @bw = BitWriter.new(1024)

      @pcm_buf = Array(Slice(Float32)).new(@channels) { Slice(Float32).new(FRAME_SAMPLES * 2, 0_f32) }
      @spec = Array(Slice(Float64)).new(@channels) { Slice(Float64).new(FRAME_SAMPLES, 0.0) }
      @quant = Array(Slice(Int32)).new(@channels) { Slice(Int32).new(FRAME_SAMPLES, 0) }
      @band_sf = Array(Slice(Int32)).new(@channels) { Slice(Int32).new(@num_sfb, 0) }
      @band_cb = Array(Slice(Int32)).new(@channels) { Slice(Int32).new(@num_sfb, 0) }
      @pending = Array(Float32).new(FRAME_SAMPLES * @channels * 2)
    end

    # Feeds interleaved `Float32` PCM samples (in `[-1.0, 1.0]`) and yields each
    # encoded 1024-sample raw AAC frame as soon as enough samples accumulate.
    def encode_interleaved(samples : Slice(Float32), & : Bytes ->) : Nil
      raise ArgumentError.new("Interleaved PCM size must be a multiple of channels (#{@channels})") unless samples.size % @channels == 0
      return if samples.empty?
      @pending.concat(samples)
      stride = FRAME_SAMPLES * @channels
      consumed = 0
      while consumed + stride <= @pending.size
        frame = encode_interleaved_block(@pending.to_unsafe + consumed)
        yield frame
        consumed += stride
      end
      @pending.delete_at(0, consumed) if consumed > 0
    end

    # Convenience overload returning an array of encoded AAC frames.
    def encode_interleaved(samples : Slice(Float32)) : Array(Bytes)
      out = [] of Bytes
      encode_interleaved(samples) { |frame| out << frame }
      out
    end

    # Flushes any remaining buffered PCM (zero-padded to 1024 samples) plus one
    # trailing overlap-add frame so the final audio tail decodes cleanly.
    def flush(& : Bytes ->) : Nil
      stride = FRAME_SAMPLES * @channels
      if !@pending.empty?
        while @pending.size < stride
          @pending << 0_f32
        end
        yield encode_interleaved_block(@pending.to_unsafe)
        @pending.clear
      end
      if @frames_encoded > 0
        # Emit one trailing silent input block to flush MDCT overlap-add tail.
        zeros = Slice(Float32).new(stride, 0_f32)
        yield encode_interleaved_block(zeros.to_unsafe)
      end
    end

    # Convenience overload returning flushed AAC frames.
    def flush : Array(Bytes)
      out = [] of Bytes
      flush { |frame| out << frame }
      out
    end

    private def encode_interleaved_block(ptr : Pointer(Float32)) : Bytes
      # Shift overlap-add window and run forward MDCT for each channel.
      @channels.times do |ch|
        buf = @pcm_buf[ch]
        buf.to_unsafe.copy_from(buf.to_unsafe + FRAME_SAMPLES, FRAME_SAMPLES)
        dst = buf.to_unsafe + FRAME_SAMPLES
        FRAME_SAMPLES.times do |i|
          dst[i] = ptr[i * @channels + ch].clamp(-1_f32, 1_f32)
        end
        @mdct.forward(buf, @spec[ch], scale: 65536.0)
      end

      max_bits = {((@bitrate.to_f64 * FRAME_SAMPLES / @sample_rate) * 1.45).to_i, 6000 * @channels}.min
      max_bits = {max_bits, 1024 * @channels}.max

      # Quantize and pack; if frame exceeds max_bits, increase scalefactor offset and retry.
      sf_bias = 0
      bytes = Bytes.empty
      6.times do
        max_sfb = 0
        @channels.times do |ch|
          ch_max = quantize_channel(ch, sf_bias)
          max_sfb = ch_max if ch_max > max_sfb
        end
        bytes = write_raw_data_block(max_sfb)
        break if @bw.bit_size <= max_bits
        sf_bias += 4
      end

      @frames_encoded += 1
      bytes
    end

    # Quantizes all scale factor bands for channel *ch*. Returns `max_sfb`
    # (1 + index of highest non-zero band, or 0 if completely silent).
    private def quantize_channel(ch : Int32, sf_bias : Int32) : Int32
      spec = @spec[ch]
      quant = @quant[ch]
      band_sf = @band_sf[ch]
      band_cb = @band_cb[ch]
      quant.fill(0)
      band_sf.fill(0)
      band_cb.fill(0)

      # Find overall peak to pick a clean baseline scalefactor.
      overall_peak = 0.0
      FRAME_SAMPLES.times do |i|
        a = spec[i].abs
        overall_peak = a if a > overall_peak
      end
      return 0 if overall_peak < 1.0

      # Target peak quantized value around ~800..1500 (68+ dB dynamic range, well below 8191).
      # q = (X * 2^(-(sf - 100)/4))^0.75 => sf = 100 + 4 * log2(X / q^(4/3))
      target_mag = (1000.0 ** (4.0 / 3.0)) # ~10_000
      base_sf = (100.0 + 4.0 * Math.log2(overall_peak / target_mag)).ceil.to_i + sf_bias
      base_sf = base_sf.clamp(40, 230)

      max_sfb = 0
      prev_sf : Int32? = nil

      @num_sfb.times do |b|
        s0 = @swb[b]
        s1 = @swb[b + 1]
        band_peak = 0.0
        i = s0
        while i < s1
          a = spec[i].abs
          band_peak = a if a > band_peak
          i += 1
        end
        next if band_peak < 1.0

        # Allow quieter bands up to 24 steps (~18 dB) finer quantization while keeping
        # sf delta within ISO [-60..+60] and peak q <= MAX_QUANT.
        min_safe_sf = (100.0 + 4.0 * Math.log2(band_peak / (MAX_QUANT.to_f64 ** (4.0 / 3.0)))).ceil.to_i
        ideal_sf = (100.0 + 4.0 * Math.log2(band_peak / (256.0 ** (4.0 / 3.0)))).ceil.to_i + sf_bias
        sf = {ideal_sf, base_sf}.min
        sf = {sf, base_sf - 24}.max
        sf = {sf, min_safe_sf}.max
        if psf = prev_sf
          sf = sf.clamp(psf - 55, psf + 55)
        end
        sf = sf.clamp(0, 255)

        step = 2.0 ** (-(sf - 100).to_f64 / 4.0)
        max_q = 0
        i = s0
        while i < s1
          x = spec[i]
          mag = ((x.abs * step) ** 0.75 + 0.4054).floor.to_i
          mag = MAX_QUANT if mag > MAX_QUANT
          if mag > 0
            quant[i] = x < 0.0 ? -mag : mag
            max_q = mag if mag > max_q
          else
            quant[i] = 0
          end
          i += 1
        end

        if max_q > 0
          band_sf[b] = sf
          band_cb[b] = choose_codebook(max_q)
          prev_sf = sf
          max_sfb = b + 1
        end
      end

      max_sfb
    end

    @[AlwaysInline]
    private def choose_codebook(max_q : Int32) : Int32
      if max_q == 0
        0
      elsif max_q <= 1
        1
      elsif max_q <= 4
        5
      elsif max_q <= 7
        7
      else
        11
      end
    end

    private def write_raw_data_block(max_sfb : Int32) : Bytes
      @bw.clear
      if @channels == 2
        @bw.write_bits(1_u32, 3) # ID_CPE
        @bw.write_bits(0_u32, 4) # element_instance_tag
        @bw.write_bit(1)         # common_window = 1
        write_ics_info(max_sfb)
        @bw.write_bits(0_u32, 2) # ms_mask_present = 0
        write_ics(0, max_sfb, common_window: true)
        write_ics(1, max_sfb, common_window: true)
      else
        @bw.write_bits(0_u32, 3) # ID_SCE
        @bw.write_bits(0_u32, 4) # element_instance_tag
        write_ics(0, max_sfb, common_window: false)
      end
      @bw.write_bits(7_u32, 3) # ID_END
      @bw.to_bytes
    end

    private def write_ics_info(max_sfb : Int32) : Nil
      @bw.write_bit(0)               # ics_reserved_bit
      @bw.write_bits(0_u32, 2)       # window_sequence = ONLY_LONG_SEQUENCE
      @bw.write_bit(0)               # window_shape = sine
      @bw.write_bits(max_sfb.to_u32, 6)
      @bw.write_bit(0)               # predictor_data_present = 0
    end

    private def write_ics(ch : Int32, max_sfb : Int32, *, common_window : Bool) : Nil
      band_sf = @band_sf[ch]
      band_cb = @band_cb[ch]

      # global_gain = sf of first active band (or 0 if silent)
      global_gain = 0
      max_sfb.times do |b|
        if band_cb[b] != 0
          global_gain = band_sf[b]
          break
        end
      end

      @bw.write_bits(global_gain.to_u32, 8)
      write_ics_info(max_sfb) unless common_window

      # 1. section_data: RLE sections of consecutive bands with same codebook
      b = 0
      while b < max_sfb
        cb = band_cb[b]
        len = 1
        while b + len < max_sfb && band_cb[b + len] == cb
          len += 1
        end
        @bw.write_bits(cb.to_u32, 4)
        rem = len
        while rem >= 31
          @bw.write_bits(31_u32, 5)
          rem -= 31
        end
        @bw.write_bits(rem.to_u32, 5)
        b += len
      end

      # 2. scale_factor_data: differential Huffman for every non-zero band
      cur_sf = global_gain
      max_sfb.times do |sfb|
        next if band_cb[sfb] == 0
        delta = (band_sf[sfb] - cur_sf).clamp(-60, 60)
        vlc = Tables::SF_HCB[delta + 60]
        @bw.write_bits(vlc[0], vlc[1].to_i)
        cur_sf += delta
      end

      @bw.write_bit(0) # pulse_data_present
      @bw.write_bit(0) # tns_data_present
      @bw.write_bit(0) # gain_control_data_present

      # 3. spectral_data
      quant = @quant[ch]
      max_sfb.times do |sfb|
        cb = band_cb[sfb]
        next if cb == 0
        s0 = @swb[sfb]
        s1 = @swb[sfb + 1]
        case cb
        when 1
          # 4-tuple signed (-1..1)
          i = s0
          while i < s1
            idx = (quant[i] + 1) * 27 + (quant[i + 1] + 1) * 9 + (quant[i + 2] + 1) * 3 + (quant[i + 3] + 1)
            vlc = Tables::HCB_1[idx]
            @bw.write_bits(vlc[0], vlc[1].to_i)
            i += 4
          end
        when 5
          # 2-tuple signed (-4..4)
          i = s0
          while i < s1
            idx = (quant[i] + 4) * 9 + (quant[i + 1] + 4)
            vlc = Tables::HCB_5[idx]
            @bw.write_bits(vlc[0], vlc[1].to_i)
            i += 2
          end
        when 7
          # 2-tuple unsigned (0..7) + trailing sign bits
          i = s0
          while i < s1
            q0 = quant[i]
            q1 = quant[i + 1]
            vlc = Tables::HCB_7[q0.abs * 8 + q1.abs]
            @bw.write_bits(vlc[0], vlc[1].to_i)
            @bw.write_bit(q0 < 0 ? 1 : 0) if q0 != 0
            @bw.write_bit(q1 < 0 ? 1 : 0) if q1 != 0
            i += 2
          end
        else
          # HCB 11: 2-tuple unsigned (0..16, 16 = escape) + sign bits + escapes
          i = s0
          while i < s1
            q0 = quant[i]
            q1 = quant[i + 1]
            a0 = q0.abs
            a1 = q1.abs
            c0 = a0 > 16 ? 16 : a0
            c1 = a1 > 16 ? 16 : a1
            vlc = Tables::HCB_11[c0 * 17 + c1]
            @bw.write_bits(vlc[0], vlc[1].to_i)
            @bw.write_bit(q0 < 0 ? 1 : 0) if q0 != 0
            @bw.write_bit(q1 < 0 ? 1 : 0) if q1 != 0
            write_escape(a0) if a0 >= 16
            write_escape(a1) if a1 >= 16
            i += 2
          end
        end
      end
    end

    # ISO 14496-3 Table 4.50 HCB 11 escape sequence for magnitude >= 16.
    @[AlwaysInline]
    private def write_escape(mag : Int32) : Nil
      # Find n >= 4 such that (1 << n) <= mag < (1 << (n + 1)).
      n = 31 - mag.leading_zeros_count
      ones = n - 4
      if ones > 0
        @bw.write_bits((1_u32 << ones) - 1_u32, ones)
      end
      @bw.write_bit(0)
      @bw.write_bits((mag - (1 << n)).to_u32, n)
    end
  end
end
