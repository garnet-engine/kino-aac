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

      dct4(u, output.to_unsafe)
    end

    # Computes the 2048-point AAC-LC inverse MDCT from 1024 spectral coefficients
    # into *output* (size 2048), prior to synthesis windowing and overlap-add.
    #
    # *scale* defaults to `1.0 / (1024.0 * 32768.0)` (exact ISO 14496-3 unity-gain
    # inverse for normalized float PCM in `[-1.0, 1.0]`).
    def inverse(input : Slice(Float64), output : Slice(Float64), scale : Float64 = 1.0 / (M.to_f64 * 32768.0)) : Nil
      u = @u.to_unsafe
      dct4(input.to_unsafe, u)

      out_p = output.to_unsafe
      M2.times do |n|
        v_hi = u[M2 + n] * scale
        v_lo = u[n] * scale
        out_p[n] = v_hi
        out_p[M - 1 - n] = -v_hi
        out_p[M2 * 3 - 1 - n] = -v_lo
        out_p[M2 * 3 + n] = -v_lo
      end
    end

    private def dct4(inp : Pointer(Float64), out_p : Pointer(Float64)) : Nil
      # Pre-twiddle + bit-reversal into 512-point complex FFT buffer
      pc = @pre_cos.to_unsafe
      ps = @pre_sin.to_unsafe
      re = @re.to_unsafe
      im = @im.to_unsafe
      brev = @bit_rev.to_unsafe
      M2.times do |r|
        a = inp[2 * r]
        b = inp[M - 1 - 2 * r]
        c = pc[r]
        s = ps[r]
        idx = brev[r]
        # (a + i*b) * (c - i*s) = (a*c + b*s) + i*(b*c - a*s)
        re[idx] = a * c + b * s
        im[idx] = b * c - a * s
      end

      fft512(re, im)

      # Post-twiddle into 1024 real DCT-IV bins
      qc = @post_cos.to_unsafe
      qs = @post_sin.to_unsafe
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

    private def fft512(re : Pointer(Float64), im : Pointer(Float64)) : Nil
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
    end
  end

  # Fast 128->256 Inverse Modified Discrete Cosine Transform (IMDCT) for AAC-LC
  # short windows (`EIGHT_SHORT_SEQUENCE`), via 128-point DCT-IV and 64-point FFT.
  class IMDCT128
    N      = 256
    M      = 128 # N / 2
    M2     =  64 # N / 4
    LOG2M2 =   6

    @pre_cos : Slice(Float64)
    @pre_sin : Slice(Float64)
    @post_cos : Slice(Float64)
    @post_sin : Slice(Float64)
    @fft_cos : Slice(Float64)
    @fft_sin : Slice(Float64)
    @bit_rev : Slice(Int32)

    @u : Slice(Float64)
    @re : Slice(Float64)
    @im : Slice(Float64)

    def initialize
      @pre_cos = Slice(Float64).new(M2) { |idx| Math.cos(Math::PI * idx / M) }
      @pre_sin = Slice(Float64).new(M2) { |idx| Math.sin(Math::PI * idx / M) }
      @post_cos = Slice(Float64).new(M2) { |idx| Math.cos(Math::PI * (idx + 0.25) / M) }
      @post_sin = Slice(Float64).new(M2) { |idx| Math.sin(Math::PI * (idx + 0.25) / M) }
      @fft_cos = Slice(Float64).new(M2 // 2) { |idx| Math.cos(-2.0 * Math::PI * idx / M2) }
      @fft_sin = Slice(Float64).new(M2 // 2) { |idx| Math.sin(-2.0 * Math::PI * idx / M2) }
      @bit_rev = Slice(Int32).new(M2) do |idx|
        rev = 0
        val = idx
        LOG2M2.times do
          rev = (rev << 1) | (val & 1)
          val >>= 1
        end
        rev
      end
      @u = Slice(Float64).new(M, 0.0)
      @re = Slice(Float64).new(M2, 0.0)
      @im = Slice(Float64).new(M2, 0.0)
    end

    # Computes the 256-point AAC-LC short-window IMDCT from 128 spectral coefficients
    # starting at *input* pointer into *output* (size 256).
    def inverse(input : Pointer(Float64), output : Slice(Float64), scale : Float64 = 1.0 / (M.to_f64 * 32768.0)) : Nil
      u = @u.to_unsafe
      dct4(input, u)

      out_p = output.to_unsafe
      M2.times do |idx|
        v_hi = u[M2 + idx] * scale
        v_lo = u[idx] * scale
        out_p[idx] = v_hi
        out_p[M - 1 - idx] = -v_hi
        out_p[M2 * 3 - 1 - idx] = -v_lo
        out_p[M2 * 3 + idx] = -v_lo
      end
    end

    private def dct4(inp : Pointer(Float64), out_p : Pointer(Float64)) : Nil
      pc = @pre_cos.to_unsafe
      ps = @pre_sin.to_unsafe
      re = @re.to_unsafe
      im = @im.to_unsafe
      brev = @bit_rev.to_unsafe
      M2.times do |idx|
        a = inp[2 * idx]
        b = inp[M - 1 - 2 * idx]
        c = pc[idx]
        s = ps[idx]
        rev_idx = brev[idx]
        re[rev_idx] = a * c + b * s
        im[rev_idx] = b * c - a * s
      end

      fft64(re, im)

      qc = @post_cos.to_unsafe
      qs = @post_sin.to_unsafe
      M2.times do |idx|
        r = re[idx]
        m = im[idx]
        c = qc[idx]
        s = qs[idx]
        out_p[2 * idx] = r * c + m * s
        out_p[M - 1 - 2 * idx] = -(m * c - r * s)
      end
    end

    private def fft64(re : Pointer(Float64), im : Pointer(Float64)) : Nil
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
    end
  end

  # ISO/IEC 14496-3 AAC-LC synthesis half-windows: Sine and Kaiser-Bessel Derived (KBD)
  # for both long (1024-sample half) and short (128-sample half) transforms.
  module FilterbankWindows
    LONG_SINE  = Slice(Float64).new(1024) { |idx| Math.sin(Math::PI / 2048.0 * (idx + 0.5)) }
    SHORT_SINE = Slice(Float64).new(128) { |idx| Math.sin(Math::PI / 256.0 * (idx + 0.5)) }
    LONG_KBD   = build_kbd_half(1024, 4.0)
    SHORT_KBD  = build_kbd_half(128, 6.0)

    def self.long_window(shape : Int32) : Slice(Float64)
      shape == 1 ? LONG_KBD : LONG_SINE
    end

    def self.short_window(shape : Int32) : Slice(Float64)
      shape == 1 ? SHORT_KBD : SHORT_SINE
    end

    # Builds the rising half-window w[0...half_len] of an ISO 14496-3 KBD window
    # of total length `2 * half_len` with parameter *alpha*.
    def self.build_kbd_half(half_len : Int32, alpha : Float64) : Slice(Float64)
      pi_alpha = Math::PI * alpha
      kernel = Slice(Float64).new(half_len + 1, 0.0)
      (half_len + 1).times do |idx|
        t = 2.0 * idx.to_f64 / half_len.to_f64 - 1.0
        arg = 1.0 - t * t
        kernel[idx] = arg > 0.0 ? bessel_i0(pi_alpha * Math.sqrt(arg)) : 1.0
      end

      cumsum = Slice(Float64).new(half_len + 1, 0.0)
      running = 0.0
      (half_len + 1).times do |idx|
        running += kernel[idx]
        cumsum[idx] = running
      end
      denom = cumsum[half_len]

      Slice(Float64).new(half_len) { |idx| Math.sqrt(cumsum[idx] / denom) }
    end

    # Modified Bessel function of the first kind of order 0: I_0(x).
    private def self.bessel_i0(val : Float64) : Float64
      sum = 1.0
      term = 1.0
      half_x = val * 0.5
      k = 1
      while k < 64
        ratio = half_x / k.to_f64
        term *= ratio * ratio
        sum += term
        break if term <= sum * 1.0e-16
        k += 1
      end
      sum
    end
  end
end
