module Kino::AAC
  # Fast 2048->1024 Modified Discrete Cosine Transform (MDCT) for AAC-LC long
  # windows, implemented via folding to a 1024-point Type-IV DCT and a 512-point
  # radix-2 complex FFT (zero per-frame heap allocation).
  class MDCT1024
    N      = 2048
    M      = 1024 # N / 2
    M2     =  512 # N / 4
    LOG2M2 =    9

    # Sine window w[n] = sin(PI / 2048 * (n + 0.5))
    @window : Slice(Float64)
    @pre_cos : Slice(Float64)
    @pre_sin : Slice(Float64)
    @post_cos : Slice(Float64)
    @post_sin : Slice(Float64)
    @fft_cos : Slice(Float64)
    @fft_sin : Slice(Float64)
    @bit_rev : Slice(Int32)

    @xw : Slice(Float64)
    @u : Slice(Float64)
    @re : Slice(Float64)
    @im : Slice(Float64)

    def initialize
      @window = Slice(Float64).new(N) { |n| Math.sin(Math::PI / N * (n + 0.5)) }
      @pre_cos = Slice(Float64).new(M2) { |r| Math.cos(Math::PI * r / M) }
      @pre_sin = Slice(Float64).new(M2) { |r| Math.sin(Math::PI * r / M) }
      @post_cos = Slice(Float64).new(M2) { |q| Math.cos(Math::PI * (q + 0.25) / M) }
      @post_sin = Slice(Float64).new(M2) { |q| Math.sin(Math::PI * (q + 0.25) / M) }
      @fft_cos = Slice(Float64).new(M2 // 2) { |k| Math.cos(-2.0 * Math::PI * k / M2) }
      @fft_sin = Slice(Float64).new(M2 // 2) { |k| Math.sin(-2.0 * Math::PI * k / M2) }
      @bit_rev = Slice(Int32).new(M2) do |i|
        rev = 0
        v = i
        LOG2M2.times do
          rev = (rev << 1) | (v & 1)
          v >>= 1
        end
        rev
      end
      @xw = Slice(Float64).new(N, 0.0)
      @u = Slice(Float64).new(M, 0.0)
      @re = Slice(Float64).new(M2, 0.0)
      @im = Slice(Float64).new(M2, 0.0)
    end

    # Computes the 1024 AAC-LC MDCT spectral coefficients from 2048 PCM samples
    # (`input` in `[-1.0, 1.0]`) into `output` (size 1024).
    #
    # *scale* defaults to `65536.0` (exact ISO 14496-3 IMDCT unity-gain scaling
    # for float PCM in `[-1.0, 1.0]`).
    def forward(input : Slice(Float32), output : Slice(Float64), scale : Float64 = 65536.0) : Nil
      w = @window.to_unsafe
      inp = input.to_unsafe
      xw = @xw.to_unsafe
      N.times { |n| xw[n] = inp[n].to_f64 * w[n] * scale }

      # Step 1: Fold 2048 windowed samples into 1024-point DCT-IV input u[0..1023]
      u = @u.to_unsafe
      M2.times do |n|
        u[n] = -xw[M2 * 3 - 1 - n] - xw[M2 * 3 + n]
        u[M2 + n] = xw[n] - xw[M - 1 - n]
      end

      # Step 2: Pre-twiddle + bit-reversal into 512-point complex FFT buffer
      pc = @pre_cos.to_unsafe
      ps = @pre_sin.to_unsafe
      re = @re.to_unsafe
      im = @im.to_unsafe
      brev = @bit_rev.to_unsafe
      M2.times do |r|
        a = u[2 * r]
        b = u[M - 1 - 2 * r]
        c = pc[r]
        s = ps[r]
        idx = brev[r]
        # (a + i*b) * (c - i*s) = (a*c + b*s) + i*(b*c - a*s)
        re[idx] = a * c + b * s
        im[idx] = b * c - a * s
      end

      # Step 3: In-place 512-point radix-2 FFT
      fc = @fft_cos.to_unsafe
      fs = @fft_sin.to_unsafe
      len = 2
      while len <= M2
        half = len >> 1
        step = M2 // len
        i = 0
        while i < M2
          j = 0
          tw = 0
          while j < half
            u_r = re[i + j]
            u_i = im[i + j]
            v_r = re[i + j + half]
            v_i = im[i + j + half]
            wr = fc[tw]
            wi = fs[tw]
            t_r = v_r * wr - v_i * wi
            t_i = v_r * wi + v_i * wr
            re[i + j] = u_r + t_r
            im[i + j] = u_i + t_i
            re[i + j + half] = u_r - t_r
            im[i + j + half] = u_i - t_i
            j += 1
            tw += step
          end
          i += len
        end
        len <<= 1
      end

      # Step 4: Post-twiddle into 1024 real MDCT bins
      qc = @post_cos.to_unsafe
      qs = @post_sin.to_unsafe
      out_p = output.to_unsafe
      M2.times do |q|
        r = re[q]
        m = im[q]
        c = qc[q]
        s = qs[q]
        # (r + i*m) * (c - i*s) = (r*c + m*s) + i*(m*c - r*s)
        out_p[2 * q] = r * c + m * s
        out_p[M - 1 - 2 * q] = -(m * c - r * s)
      end
    end
  end
end
