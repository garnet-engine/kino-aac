module Kino::AAC
  # Pure-Crystal MPEG-4 AAC-LC raw frame (`raw_data_block`) decoder (ISO/IEC 14496-3).
  #
  # Decodes individual raw AAC-LC access units (such as MP4 `mp4a` samples or ADTS
  # payloads) into 1024 interleaved `Float32` PCM frames in `[-1.0, 1.0]`.
  #
  # Supports all standard AAC-LC tools:
  # - Syntactic elements: `ID_SCE`, `ID_CPE`, `ID_LFE`, `ID_DSE`, `ID_PCE`, `ID_FIL`, `ID_END`
  # - Long, start, stop, and 8-short window sequences with Sine and KBD windows
  # - All 11 spectral Huffman codebooks (including HCB 11 escapes) and scalefactor codebook 0
  # - M/S stereo, Intensity Stereo (IS), Perceptual Noise Substitution (PNS)
  # - Pulse data, Temporal Noise Shaping (TNS) all-pole synthesis, and gain control skip
  class FrameDecoder
    FRAME_SAMPLES = 1024

    # Window sequences (ISO/IEC 14496-3 Table 4.109)
    ONLY_LONG_SEQUENCE   = 0
    LONG_START_SEQUENCE  = 1
    EIGHT_SHORT_SEQUENCE = 2
    LONG_STOP_SEQUENCE   = 3

    # Syntactic element IDs (ISO/IEC 14496-3 Table 4.85)
    ID_SCE = 0
    ID_CPE = 1
    ID_CCE = 2
    ID_LFE = 3
    ID_DSE = 4
    ID_PCE = 5
    ID_FIL = 6
    ID_END = 7

    # Special Huffman codebook indices
    ZERO_HCB       =  0
    NOISE_HCB      = 13
    INTENSITY_HCB2 = 14
    INTENSITY_HCB  = 15

    # Per-channel persistent and per-frame decoding state.
    private class ChannelState
      property spec : Slice(Float64)
      property quant : Slice(Int32)
      property overlap : Slice(Float64)
      property pcm : Slice(Float64)
      property prev_window_shape : Int32 = 0
      property? first_frame : Bool = true

      property global_gain : Int32 = 0
      property window_sequence : Int32 = 0
      property window_shape : Int32 = 0
      property max_sfb : Int32 = 0
      property num_windows : Int32 = 1
      property num_window_groups : Int32 = 1
      property window_group_length : Slice(Int32)

      property sfb_cb : Array(Slice(Int32))
      property sf : Array(Slice(Int32))

      property? pulse_present : Bool = false
      property pulse_count : Int32 = 0
      property pulse_start_sfb : Int32 = 0
      property pulse_offset : Slice(Int32)
      property pulse_amp : Slice(Int32)

      property? tns_present : Bool = false
      property tns_n_filt : Slice(Int32)
      property tns_length : Array(Slice(Int32))
      property tns_order : Array(Slice(Int32))
      property tns_direction : Array(Slice(Int32))
      property tns_coef : Array(Array(Slice(Float64)))

      def initialize
        @spec = Slice(Float64).new(FRAME_SAMPLES, 0.0)
        @quant = Slice(Int32).new(FRAME_SAMPLES, 0)
        @overlap = Slice(Float64).new(FRAME_SAMPLES, 0.0)
        @pcm = Slice(Float64).new(FRAME_SAMPLES, 0.0)
        @window_group_length = Slice(Int32).new(8, 1)
        @sfb_cb = Array(Slice(Int32)).new(8) { Slice(Int32).new(64, 0) }
        @sf = Array(Slice(Int32)).new(8) { Slice(Int32).new(64, 0) }
        @pulse_offset = Slice(Int32).new(4, 0)
        @pulse_amp = Slice(Int32).new(4, 0)
        @tns_n_filt = Slice(Int32).new(8, 0)
        @tns_length = Array(Slice(Int32)).new(8) { Slice(Int32).new(4, 0) }
        @tns_order = Array(Slice(Int32)).new(8) { Slice(Int32).new(4, 0) }
        @tns_direction = Array(Slice(Int32)).new(8) { Slice(Int32).new(4, 0) }
        @tns_coef = Array(Array(Slice(Float64))).new(8) do
          Array(Slice(Float64)).new(4) { Slice(Float64).new(32, 0.0) }
        end
      end

      def reset_history : Nil
        @overlap.fill(0.0)
        @pcm.fill(0.0)
        @prev_window_shape = 0
        @first_frame = true
      end

      def copy_ics_info_from(other : ChannelState) : Nil
        @window_sequence = other.window_sequence
        @window_shape = other.window_shape
        @max_sfb = other.max_sfb
        @num_windows = other.num_windows
        @num_window_groups = other.num_window_groups
        @window_group_length.copy_from(other.window_group_length)
      end
    end

    getter sample_rate : Int32
    getter channels : Int32
    getter sample_rate_index : Int32

    @swb_long : Array(Int32)
    @swb_short : Array(Int32)
    @tns_max_long : Int32
    @tns_max_short : Int32

    @mdct_long : MDCT1024
    @imdct_short : IMDCT128
    @chan_states : Array(ChannelState)
    @discard_state : ChannelState

    @ms_used : Array(Slice(Bool))
    @imdct_long_buf : Slice(Float64)
    @imdct_short_buf : Slice(Float64)
    @short_temp : Slice(Float64)
    @lpc_buf : Slice(Float64)
    @lpc_tmp : Slice(Float64)
    @pns_noise_buf : Slice(Float64)
    @pns_state : UInt32 = 0x1F2E3D4C_u32

    def initialize(@sample_rate : Int32, @channels : Int32)
      raise ArgumentError.new("AAC sample rate must be positive, got #{@sample_rate}") unless @sample_rate > 0
      raise ArgumentError.new("AAC channel count must be in 1..8, got #{@channels}") unless (1..8).includes?(@channels)

      @sample_rate_index = DecoderTables.sample_rate_index(@sample_rate)
      @swb_long = DecoderTables.swb_offsets_long(@sample_rate_index)
      @swb_short = DecoderTables.swb_offsets_short(@sample_rate_index)
      @tns_max_long = DecoderTables::TNS_MAX_BANDS_1024[@sample_rate_index]
      @tns_max_short = DecoderTables::TNS_MAX_BANDS_128[@sample_rate_index]

      @mdct_long = MDCT1024.new
      @imdct_short = IMDCT128.new
      @chan_states = Array(ChannelState).new(@channels) { ChannelState.new }
      @discard_state = ChannelState.new

      @ms_used = Array(Slice(Bool)).new(8) { Slice(Bool).new(64, false) }
      @imdct_long_buf = Slice(Float64).new(2048, 0.0)
      @imdct_short_buf = Slice(Float64).new(256, 0.0)
      @short_temp = Slice(Float64).new(2048, 0.0)
      @lpc_buf = Slice(Float64).new(33, 0.0)
      @lpc_tmp = Slice(Float64).new(33, 0.0)
      @pns_noise_buf = Slice(Float64).new(FRAME_SAMPLES, 0.0)
    end

    def self.new(config : AudioSpecificConfig) : FrameDecoder
      raise Error.new("Unsupported AAC object type: #{config.object_type} (expected AAC-LC = 2)") unless config.object_type == 2
      raise Error.new("AAC 960-sample frame length is not supported") if config.frame_length_flag?
      channels = config.channels > 0 ? config.channels : 2
      new(config.sample_rate, channels)
    end

    def self.new(audio_specific_config : Bytes) : FrameDecoder
      new(AudioSpecificConfig.parse(audio_specific_config))
    end

    # Resets filterbank overlap-add history across all channels.
    def reset : Nil
      @chan_states.each(&.reset_history)
      @pns_state = 0x1F2E3D4C_u32
    end

    # Decodes one raw AAC-LC `raw_data_block` into 1024 interleaved `Float32`
    # PCM frames (`1024 * channels` samples in `[-1.0, 1.0]`).
    def decode_frame(raw_aac_frame : Bytes, output : Slice(Float32)? = nil) : Slice(Float32)
      decode_block(BitReader.new(raw_aac_frame), output)
    end

    # Decodes one `raw_data_block` from an existing `BitReader` into 1024
    # interleaved `Float32` PCM frames.
    def decode_block(reader : BitReader, output : Slice(Float32)? = nil) : Slice(Float32)
      needed = FRAME_SAMPLES * @channels
      dest = output || Slice(Float32).new(needed, 0_f32)
      if dest.size < needed
        raise ArgumentError.new("Output buffer too small: need #{needed} Float32 samples, got #{dest.size}")
      end

      @chan_states.each(&.pcm.fill(0.0))
      decode_raw_data_block(reader)
      interleave_output(dest)
      dest[0, needed]
    end

    private def interleave_output(dest : Slice(Float32)) : Nil
      dst = dest.to_unsafe
      if @channels == 1
        src = @chan_states[0].pcm.to_unsafe
        FRAME_SAMPLES.times do |idx|
          dst[idx] = src[idx].to_f32.clamp(-1.0_f32, 1.0_f32)
        end
      elsif @channels == 2
        src_l = @chan_states[0].pcm.to_unsafe
        src_r = @chan_states[1].pcm.to_unsafe
        FRAME_SAMPLES.times do |idx|
          dst[idx * 2] = src_l[idx].to_f32.clamp(-1.0_f32, 1.0_f32)
          dst[idx * 2 + 1] = src_r[idx].to_f32.clamp(-1.0_f32, 1.0_f32)
        end
      else
        @channels.times do |chan_idx|
          src = @chan_states[chan_idx].pcm.to_unsafe
          FRAME_SAMPLES.times do |idx|
            dst[idx * @channels + chan_idx] = src[idx].to_f32.clamp(-1.0_f32, 1.0_f32)
          end
        end
      end
    end

    private def decode_raw_data_block(reader : BitReader) : Nil
      chan_cursor = 0
      while reader.bits_remaining >= 3
        elem_id = reader.read_bits(3).to_i
        break if elem_id == ID_END
        chan_cursor = dispatch_element(reader, elem_id, chan_cursor)
      end
      reader.byte_align
    end

    private def dispatch_element(reader : BitReader, elem_id : Int32, chan_cursor : Int32) : Int32
      case elem_id
      when ID_SCE, ID_LFE
        decode_single_channel_element(reader, chan_cursor)
        chan_cursor + 1
      when ID_CPE
        decode_channel_pair_element(reader, chan_cursor)
        chan_cursor + 2
      when ID_DSE
        skip_dse(reader)
        chan_cursor
      when ID_PCE
        skip_pce(reader)
        chan_cursor
      when ID_FIL
        skip_fil(reader)
        chan_cursor
      when ID_CCE
        raise Error.new("AAC Coupling Channel Element (ID_CCE) is not supported")
      else
        raise Error.new("Unknown AAC syntactic element ID: #{elem_id}")
      end
    end

    private def channel_state_for(index : Int32) : ChannelState
      index < @channels ? @chan_states[index] : @discard_state
    end

    private def decode_single_channel_element(reader : BitReader, chan_idx : Int32) : Nil
      reader.skip_bits(4) # element_instance_tag
      state = channel_state_for(chan_idx)
      decode_ics(reader, state, common_window: false)
      apply_pns_single(state)
      apply_tns(state) if state.tns_present?
      run_filterbank(state) if chan_idx < @channels
    end

    private def decode_channel_pair_element(reader : BitReader, chan_idx : Int32) : Nil
      reader.skip_bits(4) # element_instance_tag
      left = channel_state_for(chan_idx)
      right = channel_state_for(chan_idx + 1)

      common_window = reader.read_bit == 1
      ms_mask_present = 0
      if common_window
        read_ics_info(reader, left)
        right.copy_ics_info_from(left)
        ms_mask_present = read_ms_mask(reader, left)
      end

      decode_ics(reader, left, common_window: common_window)
      decode_ics(reader, right, common_window: common_window)

      apply_pns_pair(left, right, common_window, ms_mask_present)
      if common_window
        apply_ms_stereo(left, right, ms_mask_present)
        apply_intensity_stereo(left, right, ms_mask_present)
      end

      apply_tns(left) if left.tns_present?
      apply_tns(right) if right.tns_present?

      run_filterbank(left) if chan_idx < @channels
      run_filterbank(right) if chan_idx + 1 < @channels
    end

    private def read_ms_mask(reader : BitReader, state : ChannelState) : Int32
      ms_mask_present = reader.read_bits(2).to_i
      if ms_mask_present == 1
        state.num_window_groups.times do |grp|
          mask_row = @ms_used[grp]
          state.max_sfb.times do |sfb|
            mask_row[sfb] = reader.read_bit == 1
          end
        end
      elsif ms_mask_present == 2
        state.num_window_groups.times do |grp|
          mask_row = @ms_used[grp]
          state.max_sfb.times { |sfb| mask_row[sfb] = true }
        end
      else
        state.num_window_groups.times do |grp|
          @ms_used[grp].fill(false)
        end
      end
      ms_mask_present
    end

    private def decode_ics(reader : BitReader, state : ChannelState, *, common_window : Bool) : Nil
      state.global_gain = reader.read_bits(8).to_i
      read_ics_info(reader, state) unless common_window

      read_section_data(reader, state)
      read_scale_factor_data(reader, state)
      read_pulse_data(reader, state)
      read_tns_data(reader, state)
      skip_gain_control_data(reader, state)
      read_spectral_data(reader, state)

      apply_pulse_data(state) if state.pulse_present?
      dequantize_and_rescale(state)
    end

    private def read_ics_info(reader : BitReader, state : ChannelState) : Nil
      reader.skip_bits(1) # ics_reserved_bit
      state.window_sequence = reader.read_bits(2).to_i
      state.window_shape = reader.read_bit

      if state.window_sequence == EIGHT_SHORT_SEQUENCE
        state.max_sfb = reader.read_bits(4).to_i
        if state.max_sfb > @swb_short.size - 1
          raise Error.new("Invalid short max_sfb: #{state.max_sfb}")
        end
        grouping = reader.read_bits(7).to_i
        parse_short_grouping(state, grouping)
      else
        state.max_sfb = reader.read_bits(6).to_i
        if state.max_sfb > @swb_long.size - 1
          raise Error.new("Invalid long max_sfb: #{state.max_sfb}")
        end
        predictor_present = reader.read_bit == 1
        raise Error.new("AAC-Main prediction is not supported in AAC-LC") if predictor_present
        state.num_windows = 1
        state.num_window_groups = 1
        state.window_group_length[0] = 1
      end
    end

    private def parse_short_grouping(state : ChannelState, grouping : Int32) : Nil
      state.num_windows = 8
      groups = 1
      state.window_group_length[0] = 1
      7.times do |idx|
        if (grouping & (1 << (6 - idx))) == 0
          groups += 1
          state.window_group_length[groups - 1] = 1
        else
          state.window_group_length[groups - 1] += 1
        end
      end
      state.num_window_groups = groups
    end

    private def read_section_data(reader : BitReader, state : ChannelState) : Nil
      sect_bits = state.window_sequence == EIGHT_SHORT_SEQUENCE ? 3 : 5
      sect_esc = (1 << sect_bits) - 1

      state.num_window_groups.times do |grp|
        cb_row = state.sfb_cb[grp]
        sfb_idx = 0
        while sfb_idx < state.max_sfb
          sect_cb = reader.read_bits(4).to_i
          raise Error.new("Reserved AAC Huffman codebook 12") if sect_cb == 12
          sect_len = read_section_length(reader, sect_bits, sect_esc)
          if sfb_idx + sect_len > state.max_sfb
            raise Error.new("AAC section length exceeds max_sfb (#{sfb_idx + sect_len} > #{state.max_sfb})")
          end
          sect_len.times do |offset|
            cb_row[sfb_idx + offset] = sect_cb
          end
          sfb_idx += sect_len
        end
      end
    end

    private def read_section_length(reader : BitReader, sect_bits : Int32, sect_esc : Int32) : Int32
      total = 0
      loop do
        incr = reader.read_bits(sect_bits).to_i
        total += incr
        break unless incr == sect_esc
      end
      total
    end

    private def read_scale_factor_data(reader : BitReader, state : ChannelState) : Nil
      sf_val = state.global_gain
      noise_energy = state.global_gain - 90
      noise_pcm_flag = true
      is_position = 0
      sf_huff = DecoderTables::SF_HUFF

      state.num_window_groups.times do |grp|
        cb_row = state.sfb_cb[grp]
        sf_row = state.sf[grp]
        state.max_sfb.times do |sfb|
          cb = cb_row[sfb]
          next if cb == ZERO_HCB
          if cb == INTENSITY_HCB || cb == INTENSITY_HCB2
            is_position += sf_huff.decode(reader) - 60
            sf_row[sfb] = is_position
          elsif cb == NOISE_HCB
            if noise_pcm_flag
              noise_pcm_flag = false
              noise_energy += reader.read_bits(9).to_i - 256
            else
              noise_energy += sf_huff.decode(reader) - 60
            end
            sf_row[sfb] = noise_energy
          else
            sf_val += sf_huff.decode(reader) - 60
            sf_row[sfb] = sf_val
          end
        end
      end
    end

    private def read_pulse_data(reader : BitReader, state : ChannelState) : Nil
      state.pulse_present = reader.read_bit == 1
      return unless state.pulse_present?
      if state.window_sequence == EIGHT_SHORT_SEQUENCE
        raise Error.new("AAC pulse_data is invalid for EIGHT_SHORT_SEQUENCE")
      end

      state.pulse_count = reader.read_bits(2).to_i + 1
      state.pulse_start_sfb = reader.read_bits(6).to_i
      state.pulse_count.times do |idx|
        state.pulse_offset[idx] = reader.read_bits(5).to_i
        state.pulse_amp[idx] = reader.read_bits(4).to_i
      end
    end

    private def apply_pulse_data(state : ChannelState) : Nil
      return if state.pulse_start_sfb >= @swb_long.size - 1
      bin = @swb_long[state.pulse_start_sfb]
      quant = state.quant
      state.pulse_count.times do |idx|
        bin += state.pulse_offset[idx]
        break if bin >= FRAME_SAMPLES
        amp = state.pulse_amp[idx]
        quant[bin] = quant[bin] > 0 ? (quant[bin] + amp) : (quant[bin] - amp)
      end
    end

    private def read_tns_data(reader : BitReader, state : ChannelState) : Nil
      state.tns_present = reader.read_bit == 1
      return unless state.tns_present?

      is_short = state.window_sequence == EIGHT_SHORT_SEQUENCE
      n_filt_bits = is_short ? 1 : 2
      len_bits = is_short ? 4 : 6
      order_bits = is_short ? 3 : 5

      state.num_windows.times do |win|
        n_filt = reader.read_bits(n_filt_bits).to_i
        state.tns_n_filt[win] = n_filt
        next if n_filt == 0

        coef_res = reader.read_bit
        read_tns_window_filters(reader, state, win, n_filt, coef_res, len_bits, order_bits)
      end
    end

    private def read_tns_window_filters(
      reader : BitReader,
      state : ChannelState,
      win : Int32,
      n_filt : Int32,
      coef_res : Int32,
      len_bits : Int32,
      order_bits : Int32,
    ) : Nil
      n_filt.times do |flt|
        state.tns_length[win][flt] = reader.read_bits(len_bits).to_i
        order = reader.read_bits(order_bits).to_i
        state.tns_order[win][flt] = order
        next if order == 0

        state.tns_direction[win][flt] = reader.read_bit
        coef_compress = reader.read_bit
        coef_len = coef_res + 3 - coef_compress
        coef_table = DecoderTables::TNS_COEF_TABLES[coef_compress * 2 + coef_res]
        coefs = state.tns_coef[win][flt]
        order.times do |idx|
          coefs[idx] = coef_table[reader.read_bits(coef_len).to_i]
        end
      end
    end

    private def skip_gain_control_data(reader : BitReader, state : ChannelState) : Nil
      return unless reader.read_bit == 1
      max_band = reader.read_bits(2).to_i
      win_seq = state.window_sequence
      max_band.times do
        case win_seq
        when ONLY_LONG_SEQUENCE
          skip_gc_band(reader, 5)
        when LONG_START_SEQUENCE
          skip_gc_band(reader, 4)
          skip_gc_band(reader, 2)
        when EIGHT_SHORT_SEQUENCE
          8.times { skip_gc_band(reader, 2) }
        else
          skip_gc_band(reader, 4)
          skip_gc_band(reader, 5)
        end
      end
    end

    private def skip_gc_band(reader : BitReader, loc_bits : Int32) : Nil
      adjust_num = reader.read_bits(3).to_i
      reader.skip_bits(adjust_num * (4 + loc_bits))
    end

    private def read_spectral_data(reader : BitReader, state : ChannelState) : Nil
      quant = state.quant
      quant.fill(0)
      is_short = state.window_sequence == EIGHT_SHORT_SEQUENCE
      swb = is_short ? @swb_short : @swb_long

      win_start = 0
      state.num_window_groups.times do |grp|
        grp_len = state.window_group_length[grp]
        cb_row = state.sfb_cb[grp]
        state.max_sfb.times do |sfb|
          cb = cb_row[sfb]
          next unless cb >= 1 && cb <= 11
          s0 = swb[sfb]
          s1 = swb[sfb + 1]
          grp_len.times do |win_off|
            base = (win_start + win_off) * 128
            decode_spectral_band(reader, cb, quant, base + s0, base + s1)
          end
        end
        win_start += grp_len
      end
    end

    private def decode_spectral_band(reader : BitReader, cb : Int32, quant : Slice(Int32), start_bin : Int32, end_bin : Int32) : Nil
      huff = DecoderTables::SPECTRAL_HUFF[cb - 1]
      case cb
      when 1, 2
        decode_quad_signed(reader, huff, quant, start_bin, end_bin)
      when 3, 4
        decode_quad_unsigned(reader, huff, quant, start_bin, end_bin)
      when 5, 6
        decode_pair_signed(reader, huff, quant, start_bin, end_bin)
      when 7, 8
        decode_pair_unsigned(reader, huff, quant, start_bin, end_bin, 8)
      when 9, 10
        decode_pair_unsigned(reader, huff, quant, start_bin, end_bin, 13)
      else
        decode_pair_escape(reader, huff, quant, start_bin, end_bin)
      end
    end

    private def decode_quad_signed(reader : BitReader, huff : HuffmanTable, quant : Slice(Int32), start_bin : Int32, end_bin : Int32) : Nil
      ptr = quant.to_unsafe
      pos = start_bin
      while pos < end_bin
        sym = huff.decode(reader)
        ptr[pos] = (sym // 27) - 1
        ptr[pos + 1] = ((sym // 9) % 3) - 1
        ptr[pos + 2] = ((sym // 3) % 3) - 1
        ptr[pos + 3] = (sym % 3) - 1
        pos += 4
      end
    end

    private def decode_quad_unsigned(reader : BitReader, huff : HuffmanTable, quant : Slice(Int32), start_bin : Int32, end_bin : Int32) : Nil
      ptr = quant.to_unsafe
      pos = start_bin
      while pos < end_bin
        sym = huff.decode(reader)
        q0 = sym // 27
        q1 = (sym // 9) % 3
        q2 = (sym // 3) % 3
        q3 = sym % 3
        q0 = -q0 if q0 != 0 && reader.read_bit == 1
        q1 = -q1 if q1 != 0 && reader.read_bit == 1
        q2 = -q2 if q2 != 0 && reader.read_bit == 1
        q3 = -q3 if q3 != 0 && reader.read_bit == 1
        ptr[pos] = q0
        ptr[pos + 1] = q1
        ptr[pos + 2] = q2
        ptr[pos + 3] = q3
        pos += 4
      end
    end

    private def decode_pair_signed(reader : BitReader, huff : HuffmanTable, quant : Slice(Int32), start_bin : Int32, end_bin : Int32) : Nil
      ptr = quant.to_unsafe
      pos = start_bin
      while pos < end_bin
        sym = huff.decode(reader)
        ptr[pos] = (sym // 9) - 4
        ptr[pos + 1] = (sym % 9) - 4
        pos += 2
      end
    end

    private def decode_pair_unsigned(reader : BitReader, huff : HuffmanTable, quant : Slice(Int32), start_bin : Int32, end_bin : Int32, mod : Int32) : Nil
      ptr = quant.to_unsafe
      pos = start_bin
      while pos < end_bin
        sym = huff.decode(reader)
        q0 = sym // mod
        q1 = sym % mod
        q0 = -q0 if q0 != 0 && reader.read_bit == 1
        q1 = -q1 if q1 != 0 && reader.read_bit == 1
        ptr[pos] = q0
        ptr[pos + 1] = q1
        pos += 2
      end
    end

    private def decode_pair_escape(reader : BitReader, huff : HuffmanTable, quant : Slice(Int32), start_bin : Int32, end_bin : Int32) : Nil
      ptr = quant.to_unsafe
      pos = start_bin
      while pos < end_bin
        sym = huff.decode(reader)
        q0 = sym // 17
        q1 = sym % 17
        sign0 = q0 != 0 ? reader.read_bit : 0
        sign1 = q1 != 0 ? reader.read_bit : 0
        q0 = read_escape_value(reader) if q0 == 16
        q1 = read_escape_value(reader) if q1 == 16
        ptr[pos] = sign0 == 1 ? -q0 : q0
        ptr[pos + 1] = sign1 == 1 ? -q1 : q1
        pos += 2
      end
    end

    private def read_escape_value(reader : BitReader) : Int32
      ones = 0
      while reader.read_bit == 1
        ones += 1
        raise Error.new("Invalid AAC HCB 11 escape prefix") if ones > 16
      end
      bits = ones + 4
      (1 << bits) + reader.read_bits(bits).to_i
    end

    private def dequantize_and_rescale(state : ChannelState) : Nil
      spec = state.spec
      quant = state.quant
      spec.fill(0.0)
      swb = state.window_sequence == EIGHT_SHORT_SEQUENCE ? @swb_short : @swb_long

      win_start = 0
      state.num_window_groups.times do |grp|
        grp_len = state.window_group_length[grp]
        cb_row = state.sfb_cb[grp]
        sf_row = state.sf[grp]
        state.max_sfb.times do |sfb|
          cb = cb_row[sfb]
          next unless cb >= 1 && cb <= 11
          gain = 2.0 ** (0.25 * (sf_row[sfb] - 100))
          s0 = swb[sfb]
          s1 = swb[sfb + 1]
          grp_len.times do |win_off|
            base = (win_start + win_off) * 128
            bin = s0
            while bin < s1
              q = quant.to_unsafe[base + bin]
              spec.to_unsafe[base + bin] = DecoderTables.inv_quant(q) * gain if q != 0
              bin += 1
            end
          end
        end
        win_start += grp_len
      end
    end

    private def next_pns_sample : Float64
      @pns_state = @pns_state &* 1_664_525_u32 &+ 1_013_904_223_u32
      (@pns_state.to_i32!).to_f64 / 2_147_483_648.0
    end

    private def generate_noise_band(width : Int32) : Float64
      energy = 0.0
      buf = @pns_noise_buf.to_unsafe
      width.times do |idx|
        val = next_pns_sample
        buf[idx] = val
        energy += val * val
      end
      energy
    end

    private def fill_noise_into(spec : Slice(Float64), start_idx : Int32, width : Int32, noise_energy : Int32, energy : Float64) : Nil
      return if energy <= 0.0
      scale = (2.0 ** (0.25 * noise_energy)) / Math.sqrt(energy)
      dst = spec.to_unsafe + start_idx
      src = @pns_noise_buf.to_unsafe
      width.times do |idx|
        dst[idx] = src[idx] * scale
      end
    end

    private def apply_pns_single(state : ChannelState) : Nil
      swb = state.window_sequence == EIGHT_SHORT_SEQUENCE ? @swb_short : @swb_long
      win_start = 0
      state.num_window_groups.times do |grp|
        grp_len = state.window_group_length[grp]
        cb_row = state.sfb_cb[grp]
        sf_row = state.sf[grp]
        state.max_sfb.times do |sfb|
          next unless cb_row[sfb] == NOISE_HCB
          s0 = swb[sfb]
          width = swb[sfb + 1] - s0
          grp_len.times do |win_off|
            energy = generate_noise_band(width)
            fill_noise_into(state.spec, (win_start + win_off) * 128 + s0, width, sf_row[sfb], energy)
          end
        end
        win_start += grp_len
      end
    end

    private def apply_pns_pair(left : ChannelState, right : ChannelState, common_window : Bool, ms_mask_present : Int32) : Nil
      unless common_window && ms_mask_present != 0
        apply_pns_single(left)
        apply_pns_single(right)
        return
      end

      swb = left.window_sequence == EIGHT_SHORT_SEQUENCE ? @swb_short : @swb_long
      win_start = 0
      left.num_window_groups.times do |grp|
        grp_len = left.window_group_length[grp]
        left.max_sfb.times do |sfb|
          apply_pns_pair_band(left, right, grp, sfb, win_start, grp_len, swb[sfb], swb[sfb + 1] - swb[sfb])
        end
        win_start += grp_len
      end
    end

    private def apply_pns_pair_band(
      left : ChannelState,
      right : ChannelState,
      grp : Int32,
      sfb : Int32,
      win_start : Int32,
      grp_len : Int32,
      s0 : Int32,
      width : Int32,
    ) : Nil
      left_pns = left.sfb_cb[grp][sfb] == NOISE_HCB
      right_pns = right.sfb_cb[grp][sfb] == NOISE_HCB
      return unless left_pns || right_pns

      correlated = left_pns && right_pns && @ms_used[grp][sfb]
      grp_len.times do |win_off|
        pos = (win_start + win_off) * 128 + s0
        if correlated
          energy = generate_noise_band(width)
          fill_noise_into(left.spec, pos, width, left.sf[grp][sfb], energy)
          fill_noise_into(right.spec, pos, width, right.sf[grp][sfb], energy)
        else
          if left_pns
            energy = generate_noise_band(width)
            fill_noise_into(left.spec, pos, width, left.sf[grp][sfb], energy)
          end
          if right_pns
            energy = generate_noise_band(width)
            fill_noise_into(right.spec, pos, width, right.sf[grp][sfb], energy)
          end
        end
      end
    end

    private def apply_ms_stereo(left : ChannelState, right : ChannelState, ms_mask_present : Int32) : Nil
      return unless ms_mask_present == 1 || ms_mask_present == 2

      swb = left.window_sequence == EIGHT_SHORT_SEQUENCE ? @swb_short : @swb_long
      spec_l = left.spec.to_unsafe
      spec_r = right.spec.to_unsafe
      win_start = 0

      left.num_window_groups.times do |grp|
        grp_len = left.window_group_length[grp]
        mask_row = @ms_used[grp]
        cb_l = left.sfb_cb[grp]
        cb_r = right.sfb_cb[grp]

        left.max_sfb.times do |sfb|
          next unless mask_row[sfb]
          next if cb_l[sfb] >= NOISE_HCB || cb_r[sfb] >= NOISE_HCB
          s0 = swb[sfb]
          s1 = swb[sfb + 1]
          grp_len.times do |win_off|
            base = (win_start + win_off) * 128
            bin = s0
            while bin < s1
              mid = spec_l[base + bin]
              side = spec_r[base + bin]
              spec_l[base + bin] = mid + side
              spec_r[base + bin] = mid - side
              bin += 1
            end
          end
        end
        win_start += grp_len
      end
    end

    private def apply_intensity_stereo(left : ChannelState, right : ChannelState, ms_mask_present : Int32) : Nil
      swb = left.window_sequence == EIGHT_SHORT_SEQUENCE ? @swb_short : @swb_long
      spec_l = left.spec.to_unsafe
      spec_r = right.spec.to_unsafe
      win_start = 0

      left.num_window_groups.times do |grp|
        grp_len = left.window_group_length[grp]
        cb_r = right.sfb_cb[grp]
        sf_r = right.sf[grp]
        mask_row = @ms_used[grp]

        left.max_sfb.times do |sfb|
          cb = cb_r[sfb]
          next unless cb == INTENSITY_HCB || cb == INTENSITY_HCB2
          sign = cb == INTENSITY_HCB ? 1.0 : -1.0
          sign = -sign if ms_mask_present == 1 && mask_row[sfb]
          scale = sign * (2.0 ** (-0.25 * sf_r[sfb]))
          s0 = swb[sfb]
          s1 = swb[sfb + 1]
          grp_len.times do |win_off|
            base = (win_start + win_off) * 128
            bin = s0
            while bin < s1
              spec_r[base + bin] = spec_l[base + bin] * scale
              bin += 1
            end
          end
        end
        win_start += grp_len
      end
    end

    private def apply_tns(state : ChannelState) : Nil
      is_short = state.window_sequence == EIGHT_SHORT_SEQUENCE
      swb = is_short ? @swb_short : @swb_long
      num_swb = swb.size - 1
      tns_max = is_short ? @tns_max_short : @tns_max_long
      band_limit = tns_max < state.max_sfb ? tns_max : state.max_sfb

      state.num_windows.times do |win|
        n_filt = state.tns_n_filt[win]
        next if n_filt == 0
        bottom = num_swb
        win_base = win * 128

        n_filt.times do |flt|
          top = bottom
          bottom = top - state.tns_length[win][flt]
          bottom = 0 if bottom < 0
          order = state.tns_order[win][flt]
          next if order <= 0

          start_sfb = bottom < band_limit ? bottom : band_limit
          end_sfb = top < band_limit ? top : band_limit
          start_bin = swb[start_sfb]
          end_bin = swb[end_sfb]
          next if end_bin <= start_bin

          compute_lpc(state.tns_coef[win][flt], order)
          run_tns_filter(state.spec, win_base, start_bin, end_bin, order, state.tns_direction[win][flt])
        end
      end
    end

    private def compute_lpc(reflection : Slice(Float64), order : Int32) : Nil
      lpc = @lpc_buf.to_unsafe
      tmp = @lpc_tmp.to_unsafe
      lpc[0] = 1.0
      step = 1
      while step <= order
        k_val = reflection[step - 1]
        idx = 1
        while idx < step
          tmp[idx] = lpc[idx] + k_val * lpc[step - idx]
          idx += 1
        end
        idx = 1
        while idx < step
          lpc[idx] = tmp[idx]
          idx += 1
        end
        lpc[step] = k_val
        step += 1
      end
    end

    private def run_tns_filter(spec : Slice(Float64), win_base : Int32, start_bin : Int32, end_bin : Int32, order : Int32, direction : Int32) : Nil
      size = end_bin - start_bin
      inc = direction == 1 ? -1 : 1
      pos = direction == 1 ? (win_base + end_bin - 1) : (win_base + start_bin)
      ptr = spec.to_unsafe
      lpc = @lpc_buf.to_unsafe

      size.times do |sample_idx|
        acc = ptr[pos]
        lim = sample_idx < order ? sample_idx : order
        tap = 1
        while tap <= lim
          acc -= lpc[tap] * ptr[pos - tap * inc]
          tap += 1
        end
        ptr[pos] = acc
        pos += inc
      end
    end

    private def run_filterbank(state : ChannelState) : Nil
      if state.first_frame?
        state.prev_window_shape = state.window_shape
        state.first_frame = false
      end

      case state.window_sequence
      when ONLY_LONG_SEQUENCE
        filterbank_only_long(state)
      when LONG_START_SEQUENCE
        filterbank_long_start(state)
      when EIGHT_SHORT_SEQUENCE
        filterbank_eight_short(state)
      else
        filterbank_long_stop(state)
      end

      state.prev_window_shape = state.window_shape
    end

    private def filterbank_only_long(state : ChannelState) : Nil
      @mdct_long.inverse(state.spec, @imdct_long_buf)
      buf = @imdct_long_buf.to_unsafe
      ovl = state.overlap.to_unsafe
      pcm = state.pcm.to_unsafe
      wl_prev = FilterbankWindows.long_window(state.prev_window_shape).to_unsafe
      wl_curr = FilterbankWindows.long_window(state.window_shape).to_unsafe

      FRAME_SAMPLES.times do |idx|
        pcm[idx] = ovl[idx] + buf[idx] * wl_prev[idx]
        ovl[idx] = buf[FRAME_SAMPLES + idx] * wl_curr[1023 - idx]
      end
    end

    private def filterbank_long_start(state : ChannelState) : Nil
      @mdct_long.inverse(state.spec, @imdct_long_buf)
      buf = @imdct_long_buf.to_unsafe
      ovl = state.overlap.to_unsafe
      pcm = state.pcm.to_unsafe
      wl_prev = FilterbankWindows.long_window(state.prev_window_shape).to_unsafe
      ws_curr = FilterbankWindows.short_window(state.window_shape).to_unsafe

      FRAME_SAMPLES.times do |idx|
        pcm[idx] = ovl[idx] + buf[idx] * wl_prev[idx]
      end
      448.times do |idx|
        ovl[idx] = buf[FRAME_SAMPLES + idx]
      end
      128.times do |idx|
        ovl[448 + idx] = buf[FRAME_SAMPLES + 448 + idx] * ws_curr[127 - idx]
      end
      448.times do |idx|
        ovl[576 + idx] = 0.0
      end
    end

    private def filterbank_long_stop(state : ChannelState) : Nil
      @mdct_long.inverse(state.spec, @imdct_long_buf)
      buf = @imdct_long_buf.to_unsafe
      ovl = state.overlap.to_unsafe
      pcm = state.pcm.to_unsafe
      ws_prev = FilterbankWindows.short_window(state.prev_window_shape).to_unsafe
      wl_curr = FilterbankWindows.long_window(state.window_shape).to_unsafe

      448.times do |idx|
        pcm[idx] = ovl[idx]
      end
      128.times do |idx|
        pcm[448 + idx] = ovl[448 + idx] + buf[448 + idx] * ws_prev[idx]
      end
      448.times do |idx|
        pcm[576 + idx] = ovl[576 + idx] + buf[576 + idx]
      end
      FRAME_SAMPLES.times do |idx|
        ovl[idx] = buf[FRAME_SAMPLES + idx] * wl_curr[1023 - idx]
      end
    end

    private def filterbank_eight_short(state : ChannelState) : Nil
      @short_temp.fill(0.0)
      temp = @short_temp.to_unsafe
      sbuf = @imdct_short_buf.to_unsafe
      ws_prev = FilterbankWindows.short_window(state.prev_window_shape).to_unsafe
      ws_curr = FilterbankWindows.short_window(state.window_shape).to_unsafe

      8.times do |win|
        @imdct_short.inverse(state.spec.to_unsafe + win * 128, @imdct_short_buf)
        w_left = win == 0 ? ws_prev : ws_curr
        base = 448 + win * 128
        128.times do |idx|
          temp[base + idx] += sbuf[idx] * w_left[idx]
          temp[base + 128 + idx] += sbuf[128 + idx] * ws_curr[127 - idx]
        end
      end

      ovl = state.overlap.to_unsafe
      pcm = state.pcm.to_unsafe
      FRAME_SAMPLES.times do |idx|
        pcm[idx] = ovl[idx] + temp[idx]
        ovl[idx] = temp[FRAME_SAMPLES + idx]
      end
    end

    private def skip_dse(reader : BitReader) : Nil
      reader.skip_bits(4) # element_instance_tag
      align = reader.read_bit == 1
      count = reader.read_bits(8).to_i
      count += reader.read_bits(8).to_i if count == 255
      reader.byte_align if align
      reader.skip_bits(count * 8)
    end

    private def skip_pce(reader : BitReader) : Nil
      reader.skip_bits(4 + 2 + 4) # tag, object_type, sr_idx
      num_front = reader.read_bits(4).to_i
      num_side = reader.read_bits(4).to_i
      num_back = reader.read_bits(4).to_i
      num_lfe = reader.read_bits(2).to_i
      num_assoc = reader.read_bits(3).to_i
      num_cc = reader.read_bits(4).to_i

      reader.skip_bits(4) if reader.read_bit == 1 # mono_mixdown
      reader.skip_bits(4) if reader.read_bit == 1 # stereo_mixdown
      reader.skip_bits(3) if reader.read_bit == 1 # matrix_mixdown

      reader.skip_bits((num_front + num_side + num_back) * 5)
      reader.skip_bits(num_lfe * 4)
      reader.skip_bits(num_assoc * 4)
      reader.skip_bits(num_cc * 5)
      reader.byte_align

      comment_len = reader.read_bits(8).to_i
      reader.skip_bits(comment_len * 8)
    end

    private def skip_fil(reader : BitReader) : Nil
      count = reader.read_bits(4).to_i
      count += reader.read_bits(8).to_i - 1 if count == 15
      reader.skip_bits(count * 8) if count > 0
    end
  end
end
