require "spec"
require "../src/kino-aac"

describe Kino::AAC do
  it "writes independently decodable ADTS without the Kino umbrella" do
    pcm = Slice(Float32).new(2048, 0.0_f32)
    io = IO::Memory.new
    Kino::AAC.encode_adts(io, pcm, sample_rate: 44100, channels: 1)
    io.rewind
    decoded = Kino::AAC.decode_adts(io)
    decoded.sample_rate.should eq(44100)
    decoded.channels.should eq(1)
    decoded.samples.size.should be >= 2048
  end
end
