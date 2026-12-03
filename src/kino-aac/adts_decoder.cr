module Kino::AAC
  # Decoded interleaved `Float32` PCM buffer returned by `Kino::AAC.decode_adts`.
  record Decoded, samples : Slice(Float32), sample_rate : Int32, channels : Int32 do
    def frames : Int32
      @channels > 0 ? @samples.size // @channels : 0
    end
  end

  # Pure-Crystal streaming ADTS (Audio Data Transport Stream) AAC-LC decoder
  # operating on any Crystal `IO` (seekable or non-seekable).
  #
  # Automatically skips leading ID3v2 tags, synchronizes on ADTS `0xFFF` headers,
  # and streams interleaved `Float32` PCM samples in `[-1.0, 1.0]` via `#read`.
  class ADTSDecoder
    private struct ADTSHeader
      getter sample_rate : Int32
      getter channels : Int32
      getter frame_length : Int32
      getter header_size : Int32
      getter num_blocks : Int32
      getter? protection_absent : Bool

      def initialize(
        @sample_rate : Int32,
        @channels : Int32,
        @frame_length : Int32,
        @header_size : Int32,
        @num_blocks : Int32,
        @protection_absent : Bool,
      )
      end

      def payload_size : Int32
        @frame_length - @header_size
      end
    end

    getter sample_rate : Int32 = 0
    getter channels : Int32 = 0
    getter current_frame : Int64 = 0_i64

    @io : IO
    @start_offset : Int64? = nil
    @frame_decoder : FrameDecoder
    @pending_header : ADTSHeader? = nil
    @pending_reader : BitReader? = nil
    @pending_blocks : Int32 = 0

    @pcm_buf : Slice(Float32)
    @pcm_frames : Int32 = 0
    @pcm_cursor : Int32 = 0
    @eof : Bool = false

    @pushback = Bytes.new(16, 0_u8)
    @pushback_pos : Int32 = 0
    @pushback_len : Int32 = 0
    @discard_buf = Bytes.new(4096, 0_u8)
    @payload_buf = Bytes.new(8192, 0_u8)

    def initialize(@io : IO)
      @start_offset = begin
        @io.pos.to_i64
      rescue IO::Error
        nil
      end

      skip_id3v2!
      hdr = find_next_header!
      raise Error.new("Not a valid ADTS AAC stream") unless hdr

      @sample_rate = hdr.sample_rate
      @channels = hdr.channels > 0 ? hdr.channels : 2
      @frame_decoder = FrameDecoder.new(@sample_rate, @channels)
      @pcm_buf = Slice(Float32).new(FrameDecoder::FRAME_SAMPLES * @channels, 0_f32)
      @pending_header = hdr
    end

    # Seeks to zero-based PCM frame *frame* (requires a seekable `IO`).
    def seek(frame : Int64) : Nil
      raise ArgumentError.new("AAC seek frame must be non-negative") if frame < 0
      start = @start_offset || raise Error.new("Cannot seek non-seekable ADTS stream")
      @io.pos = start
      reset_stream_state!
      skip_id3v2!
      @pending_header = find_next_header!

      while @current_frame < frame
        break unless decode_next_block!
        avail = @pcm_frames - @pcm_cursor
        skip = (frame - @current_frame) < avail ? (frame - @current_frame).to_i32 : avail
        @pcm_cursor += skip
        @current_frame += skip
      end
    end

    # Decodes up to `buffer.size // channels` interleaved `Float32` PCM frames
    # into *buffer* (values in `[-1.0, 1.0]`). Returns frames written (`0` at EOF).
    def read(buffer : Slice(Float32)) : Int32
      unless buffer.size % @channels == 0
        raise ArgumentError.new("Output buffer size must be a multiple of channels (#{@channels})")
      end
      requested = buffer.size // @channels
      return 0 if requested == 0

      written = 0
      while written < requested
        if @pcm_cursor >= @pcm_frames
          break unless decode_next_block!
        end
        avail = @pcm_frames - @pcm_cursor
        take = avail < (requested - written) ? avail : (requested - written)
        count = take * @channels
        buffer[written * @channels, count].copy_from(@pcm_buf[@pcm_cursor * @channels, count])
        @pcm_cursor += take
        written += take
      end
      @current_frame += written
      written
    end

    private def reset_stream_state! : Nil
      @frame_decoder.reset
      @pending_header = nil
      @pending_reader = nil
      @pending_blocks = 0
      @pcm_frames = 0
      @pcm_cursor = 0
      @current_frame = 0_i64
      @eof = false
      @pushback_pos = 0
      @pushback_len = 0
    end

    private def decode_next_block! : Bool
      return false if @eof

      if reader = @pending_reader
        if @pending_blocks > 0
          @frame_decoder.decode_block(reader, @pcm_buf)
          @pending_blocks -= 1
          @pending_reader = nil if @pending_blocks == 0
          @pcm_frames = FrameDecoder::FRAME_SAMPLES
          @pcm_cursor = 0
          return true
        end
        @pending_reader = nil
      end

      hdr = @pending_header || find_next_header!
      @pending_header = nil
      unless hdr
        @eof = true
        return false
      end

      payload = read_adts_payload!(hdr)
      unless payload
        @eof = true
        return false
      end

      reader = BitReader.new(payload)
      @frame_decoder.decode_block(reader, @pcm_buf)
      if hdr.num_blocks > 1
        @pending_reader = reader
        @pending_blocks = hdr.num_blocks - 1
      end
      @pcm_frames = FrameDecoder::FRAME_SAMPLES
      @pcm_cursor = 0
      true
    end

    private def read_adts_payload!(hdr : ADTSHeader) : Bytes?
      unless hdr.protection_absent?
        crc_bytes = hdr.num_blocks > 1 ? (hdr.num_blocks * 2) : 2
        return unless discard_exact(crc_bytes)
      end

      size = hdr.payload_size
      size -= (hdr.num_blocks - 1) * 2 if !hdr.protection_absent? && hdr.num_blocks > 1
      return if size < 0
      @payload_buf = Bytes.new(size, 0_u8) if size > @payload_buf.size
      slice = @payload_buf[0, size]
      return unless read_exact(slice)
      slice
    end

    private def skip_id3v2! : Nil
      loop do
        hdr = Bytes.new(10, 0_u8)
        got = read_up_to(hdr[0, 3])
        return if got == 0
        unless got == 3 && hdr[0] == 0x49_u8 && hdr[1] == 0x44_u8 && hdr[2] == 0x33_u8
          push_back(hdr[0, got])
          return
        end

        rest = read_up_to(hdr[3, 7])
        unless rest == 7
          push_back(hdr[0, 3 + rest])
          return
        end

        tag_size = parse_id3v2_size(hdr)
        unless tag_size
          push_back(hdr)
          return
        end

        return unless discard_exact(tag_size)
      end
    end

    private def parse_id3v2_size(hdr : Bytes) : Int32?
      return if hdr[3] == 0xFF_u8 || hdr[4] == 0xFF_u8
      return if (hdr[6] & 0x80_u8) != 0 || (hdr[7] & 0x80_u8) != 0 || (hdr[8] & 0x80_u8) != 0 || (hdr[9] & 0x80_u8) != 0

      size = ((hdr[6].to_i & 0x7F) << 21) |
             ((hdr[7].to_i & 0x7F) << 14) |
             ((hdr[8].to_i & 0x7F) << 7) |
             (hdr[9].to_i & 0x7F)
      size += 10 if (hdr[5] & 0x10_u8) != 0
      size
    end

    private def find_next_header! : ADTSHeader?
      win = Bytes.new(7, 0_u8)
      return unless read_exact(win)

      loop do
        if hdr = parse_adts_header(win)
          return hdr
        end
        # Shift window by 1 byte and read next byte
        win[0, 6].copy_from(win[1, 6])
        nxt = next_byte
        return unless nxt
        win[6] = nxt
      end
    end

    private def parse_adts_header(hdr : Bytes) : ADTSHeader?
      return unless hdr[0] == 0xFF_u8 && (hdr[1] & 0xF6_u8) == 0xF0_u8

      protection_absent = (hdr[1] & 0x01_u8) == 1_u8
      profile = ((hdr[2] >> 6) & 0x03_u8).to_i
      return unless profile == 1 # AAC-LC (object_type = profile + 1 = 2)

      sr_idx = ((hdr[2] >> 2) & 0x0F_u8).to_i
      return if sr_idx >= DecoderTables::ALL_SAMPLE_RATES.size

      chan_cfg = (((hdr[2] & 0x01_u8).to_i) << 2) | ((hdr[3] >> 6) & 0x03_u8).to_i
      channels = AudioSpecificConfig.channel_count_from_config(chan_cfg)
      frame_len = (((hdr[3] & 0x03_u8).to_i) << 11) | (hdr[4].to_i << 3) | ((hdr[5] >> 5) & 0x07_u8).to_i
      header_size = protection_absent ? 7 : 9
      return if frame_len < header_size

      num_blocks = (hdr[6] & 0x03_u8).to_i + 1
      ADTSHeader.new(
        sample_rate: DecoderTables::ALL_SAMPLE_RATES[sr_idx],
        channels: channels,
        frame_length: frame_len,
        header_size: header_size,
        num_blocks: num_blocks,
        protection_absent: protection_absent,
      )
    end

    private def push_back(bytes : Bytes) : Nil
      return if bytes.empty?
      @pushback[0, bytes.size].copy_from(bytes)
      @pushback_pos = 0
      @pushback_len = bytes.size
    end

    private def next_byte : UInt8?
      if @pushback_pos < @pushback_len
        val = @pushback[@pushback_pos]
        @pushback_pos += 1
        return val
      end
      byte = uninitialized UInt8[1]
      n = @io.read(byte.to_slice)
      n == 1 ? byte[0] : nil
    end

    private def read_up_to(dst : Bytes) : Int32
      total = 0
      if @pushback_pos < @pushback_len
        avail = @pushback_len - @pushback_pos
        take = avail < dst.size ? avail : dst.size
        dst[0, take].copy_from(@pushback[@pushback_pos, take])
        @pushback_pos += take
        total += take
      end
      while total < dst.size
        n = @io.read(dst[total..])
        break if n == 0
        total += n
      end
      total
    end

    private def read_exact(dst : Bytes) : Bool
      read_up_to(dst) == dst.size
    end

    private def discard_exact(count : Int32) : Bool
      remaining = count
      while remaining > 0
        chunk = remaining < @discard_buf.size ? remaining : @discard_buf.size
        return false unless read_exact(@discard_buf[0, chunk])
        remaining -= chunk
      end
      true
    end
  end

  alias Decoder = ADTSDecoder

  # Decodes an entire ADTS AAC-LC stream from *io* into interleaved `Float32` PCM.
  def self.decode_adts(io : IO) : Decoded
    decoder = ADTSDecoder.new(io)
    channels = decoder.channels
    chunk = Slice(Float32).new(FrameDecoder::FRAME_SAMPLES * channels, 0_f32)
    collected = Array(Float32).new(FrameDecoder::FRAME_SAMPLES * channels * 16)

    loop do
      frames = decoder.read(chunk)
      break if frames == 0
      collected.concat(chunk[0, frames * channels])
    end

    samples = Slice(Float32).new(collected.size) { |idx| collected.to_unsafe[idx] }
    Decoded.new(samples: samples, sample_rate: decoder.sample_rate, channels: channels)
  end
end
