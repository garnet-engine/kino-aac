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
end
