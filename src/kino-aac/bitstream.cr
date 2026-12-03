module Kino::AAC
  # Raised when AAC encoding fails or receives invalid input.
  class Error < Exception
  end

  # Bit-level writer for MPEG-4 AAC raw_data_block streams.
  class BitWriter
    @buffer : Array(UInt8)
    @cur_byte = 0_u32
    @bit_count = 0

    def initialize(initial_capacity : Int32 = 1024)
      @buffer = Array(UInt8).new(initial_capacity)
    end

    def clear : Nil
      @buffer.clear
      @cur_byte = 0_u32
      @bit_count = 0
    end

    def bit_size : Int32
      @buffer.size * 8 + @bit_count
    end

    @[AlwaysInline]
    def write_bit(bit : Int32) : Nil
      @cur_byte = (@cur_byte << 1) | (bit.to_u32 & 1_u32)
      @bit_count += 1
      if @bit_count == 8
        @buffer << @cur_byte.to_u8
        @cur_byte = 0_u32
        @bit_count = 0
      end
    end

    @[AlwaysInline]
    def write_bits(value : UInt32, count : Int32) : Nil
      return if count <= 0
      remaining = count
      while remaining > 0
        space = 8 - @bit_count
        if remaining >= space
          shift = remaining - space
          mask = (1_u32 << space) - 1_u32
          @cur_byte = (@cur_byte << space) | ((value >> shift) & mask)
          @buffer << @cur_byte.to_u8
          @cur_byte = 0_u32
          @bit_count = 0
          remaining -= space
        else
          mask = (1_u32 << remaining) - 1_u32
          @cur_byte = (@cur_byte << remaining) | (value & mask)
          @bit_count += remaining
          remaining = 0
        end
      end
    end

    def byte_align : Nil
      if @bit_count > 0
        write_bits(0_u32, 8 - @bit_count)
      end
    end

    def to_bytes : Bytes
      byte_align
      Bytes.new(@buffer.to_unsafe, @buffer.size).dup
    end
  end

  # Bit-level MSB-first reader for MPEG-4 AAC bitstreams (`AudioSpecificConfig`,
  # ADTS headers, and `raw_data_block` payloads).
  class BitReader
    @data : Bytes
    @bit_pos = 0
    @total_bits : Int32

    getter bit_pos : Int32

    def initialize(@data : Bytes)
      @total_bits = @data.size * 8
    end

    @[AlwaysInline]
    def bits_remaining : Int32
      @total_bits - @bit_pos
    end

    @[AlwaysInline]
    def bytes_consumed : Int32
      (@bit_pos + 7) >> 3
    end

    @[AlwaysInline]
    def read_bit : Int32
      raise Error.new("Unexpected end of AAC bitstream") if @bit_pos >= @total_bits
      byte = @data.to_unsafe[@bit_pos >> 3]
      bit = (byte >> (7 - (@bit_pos & 7))) & 1_u8
      @bit_pos += 1
      bit.to_i
    end

    def read_bits(count : Int32) : UInt32
      return 0_u32 if count <= 0
      raise Error.new("Unexpected end of AAC bitstream") if @bit_pos + count > @total_bits

      result = 0_u32
      remaining = count
      ptr = @data.to_unsafe
      while remaining > 0
        byte_idx = @bit_pos >> 3
        bit_off = @bit_pos & 7
        avail = 8 - bit_off
        take = remaining < avail ? remaining : avail
        shift = avail - take
        mask = (1_u32 << take) - 1_u32
        chunk = (ptr[byte_idx].to_u32 >> shift) & mask
        result = (result << take) | chunk
        @bit_pos += take
        remaining -= take
      end
      result
    end

    # Peeks up to *count* bits (1..24) without advancing the read cursor.
    # Right-pads with zero bits when fewer than *count* bits remain.
    def peek_bits(count : Int32) : UInt32
      return 0_u32 if count <= 0
      avail_total = @total_bits - @bit_pos
      return 0_u32 if avail_total <= 0

      to_read = count < avail_total ? count : avail_total
      saved_pos = @bit_pos
      val = read_bits(to_read)
      @bit_pos = saved_pos
      to_read < count ? (val << (count - to_read)) : val
    end

    @[AlwaysInline]
    def skip_bits(count : Int32) : Nil
      return if count <= 0
      raise Error.new("Unexpected end of AAC bitstream") if @bit_pos + count > @total_bits
      @bit_pos += count
    end

    @[AlwaysInline]
    def byte_align : Nil
      rem = @bit_pos & 7
      @bit_pos += (8 - rem) if rem != 0
    end
  end
end
