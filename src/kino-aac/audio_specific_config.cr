module Kino::AAC
  # Parsed ISO/IEC 14496-3 `AudioSpecificConfig` (2+ bytes, e.g. from MP4 `esds`).
  struct AudioSpecificConfig
    getter object_type : Int32
    getter sample_rate_index : Int32
    getter sample_rate : Int32
    getter channels : Int32
    getter? frame_length_flag : Bool
    getter? depends_on_core_coder : Bool
    getter? extension_flag : Bool

    def initialize(
      @object_type : Int32,
      @sample_rate_index : Int32,
      @sample_rate : Int32,
      @channels : Int32,
      @frame_length_flag : Bool = false,
      @depends_on_core_coder : Bool = false,
      @extension_flag : Bool = false,
    )
    end

    # Parses an ISO/IEC 14496-3 `AudioSpecificConfig` byte sequence.
    def self.parse(bytes : Bytes) : AudioSpecificConfig
      raise Error.new("AudioSpecificConfig must be at least 2 bytes, got #{bytes.size}") if bytes.size < 2

      reader = BitReader.new(bytes)
      object_type = read_object_type(reader)
      sr_idx, sample_rate = read_sample_rate(reader)
      channels = channel_count_from_config(reader.read_bits(4).to_i)

      frame_length_flag = false
      depends_on_core_coder = false
      extension_flag = false

      if reader.bits_remaining >= 3
        frame_length_flag = reader.read_bit == 1
        depends_on_core_coder = reader.read_bit == 1
        reader.skip_bits(14) if depends_on_core_coder && reader.bits_remaining >= 14
        extension_flag = reader.read_bit == 1 if reader.bits_remaining >= 1
      end

      new(
        object_type: object_type,
        sample_rate_index: sr_idx,
        sample_rate: sample_rate,
        channels: channels,
        frame_length_flag: frame_length_flag,
        depends_on_core_coder: depends_on_core_coder,
        extension_flag: extension_flag,
      )
    end

    private def self.read_object_type(reader : BitReader) : Int32
      obj = reader.read_bits(5).to_i
      obj == 31 ? (32 + reader.read_bits(6).to_i) : obj
    end

    private def self.read_sample_rate(reader : BitReader) : Tuple(Int32, Int32)
      sr_idx = reader.read_bits(4).to_i
      if sr_idx == 15
        rate = reader.read_bits(24).to_i
        raise Error.new("Invalid explicit AAC sample rate: #{rate}") if rate <= 0
        {DecoderTables.sample_rate_index(rate), rate}
      elsif sr_idx < DecoderTables::ALL_SAMPLE_RATES.size
        {sr_idx, DecoderTables::ALL_SAMPLE_RATES[sr_idx]}
      else
        raise Error.new("Invalid AAC sample rate index: #{sr_idx}")
      end
    end

    def self.channel_count_from_config(channel_config : Int32) : Int32
      case channel_config
      when 0..6 then channel_config
      when 7    then 8
      else
        raise Error.new("Unsupported AAC channel configuration: #{channel_config}")
      end
    end
  end
end
