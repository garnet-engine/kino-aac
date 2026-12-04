module Kino::AAC
  def self.encode_adts(io : IO, samples : Slice(Float32), sample_rate : Int32 = 48000, channels : Int32 = 2, bitrate : Int32 = 192000) : Nil
    enc = Encoder.new(sample_rate: sample_rate, channels: channels, bitrate: bitrate)
    sr_idx = DecoderTables.sample_rate_index(sample_rate)
    enc.encode_interleaved(samples) do |raw|
      write_adts_header(io, raw.size, sr_idx, channels)
      io.write(raw)
    end
    enc.flush do |raw|
      write_adts_header(io, raw.size, sr_idx, channels)
      io.write(raw)
    end
  end

  private def self.write_adts_header(io : IO, payload_size : Int32, sr_idx : Int32, channels : Int32) : Nil
    frame_len = payload_size + 7
    hdr = Bytes.new(7)
    hdr[0] = 0xFF_u8
    hdr[1] = 0xF1_u8 # MPEG-4, Layer 0, no CRC
    hdr[2] = ((1 << 6) | ((sr_idx & 0x0F) << 2) | ((channels >> 2) & 0x01)).to_u8
    hdr[3] = (((channels & 0x03) << 6) | ((frame_len >> 11) & 0x03)).to_u8
    hdr[4] = ((frame_len >> 3) & 0xFF).to_u8
    hdr[5] = (((frame_len & 0x07) << 5) | 0x1F).to_u8
    hdr[6] = 0xFC_u8
    io.write(hdr)
  end
end
