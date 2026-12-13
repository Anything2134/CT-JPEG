
CT-JPEG: Comprehensive Technical Architecture Specification and Engineering Masterplan (v1.1-SPEC)

Document Classification: Authoritative Systems Engineering & Still-Image Codec
Architecture Blueprint
Target System: CT-JPEG — A Native f32-Precision, Psychovisually Driven 8-Bit
JPEG Encoder in Pure Rust Unifying Daala Psychovisual Theory, Hybrid
Daala-Trellis RDOQ, Sharp YUV, DCT Overshoot Deringing, and Automated Scan/DQT
Optimization
Primary Mandates: Strict ITU-T T.81 Bitstream Compliance (SOF0 / SOF2),
Clean-Room Patent Hygiene, End-to-End f32 Intermediate Precision, Deterministic
Multi-Core Execution, and Perceptual Fidelity over MSE/PSNR

1. Charter, Engineering Tenets, and Release Criteria

1.1 Internal Engineering Policy ("The CT-JPEG Tenets")

Every design proposal, Pull Request, and API decision across the CT-JPEG
workspace shall enforce five binding engineering tenets:

1.  Tenet I — Zero-Config Intelligence ("Liberate the User's Burden"): The
    minimal invocation (ct-jpeg input.png -q 85 -o output.jpg or ct-jpeg
    input.png -d 1.0 -o output.jpg) must deliver state-of-the-art perceptual
    fidelity and universal decoder compatibility (YCbCr by default) without
    requiring users to configure quantization tables, scan scripts, or chroma
    subsampling manually. CT-JPEG shall automatically negotiate input bit depth
    (8/16/f32), ICC/CICP colorimetry, subsampling safety (4:2:0 Sharp YUV vs.
    automatic 4:4:4 promotion on crisp UI/text), prior JPEG re-compression
    artifacts, and thread topology.
2.  Tenet II — Progressive Disclosure ("Simplicity at the Surface, Rigor Under
    the Hood"): All internal psychovisual subsystems (Activity Masking,
    PSNR-HVS-M, Hybrid Daala-Trellis, Overshoot Deringing, Scan Script Search)
    must expose clean high-level semantic controls (--distance / --quality,
    --speed, --tune, --subsampling, --target-metric). Low-level algebraic
    controls (--colorspace, --ac-bias, --aq-strength, --deringing, --dqt-opt)
    remain cleanly isolated inside an explicit expert namespace.
3.  Tenet III — Anti-Destructive Conservation ("No Plastic Smoothing, No
    Banding"): Conventional encoders inflate PSNR by zeroing low-amplitude AC
    texture (turning skin, foliage, and natural film grain into waxy regions)
    while leaving coarse 8-bit contour steps in dark gradients. CT-JPEG enforces
    4\times 4 edge protection, continuous Structure Tensor line conservation,
    PVQ-inspired ac-bias energy preservation in real micro-texture, and subtle
    sub-LSB gradient dithering to preserve organic detail.
4.  Tenet IV — Universal Decoder Realism ("Optimize for Real-World Rendering"):
    CT-JPEG explicitly models standard JPEG decoder behavior: Sharp YUV
    optimizes luma/chroma against standard bilinear chroma upsampling,,
    Overshoot Deringing exploits standard [0, 255] IDCT output clamping, and
    YCbCr remains default because un-managed viewers ignore embedded ICC
    profiles required by XYB.
5.  Tenet V — Content-Blind Respect, Signal-Aware Precision: Whether encoding
    clean studio photography, grainy film scans, dense UI typography, or
    ISO 21496-1 HDR Gain Map masters, CT-JPEG adapts objectively to physical
    signal statistics—never destroying intentional grain or edge sharpness to
    game naive pixel metrics.

1.2 Formal Quantitative Criteria for v1.0.0-release

CT-JPEG v1.0.0-release is gated across the 5-Domain Still-Image Corpus
(Section 6.2) against libjpeg-turbo (3.x), MozJPEG (4.x), and Jpegli / ZenJPEG:

1.  Perceptual Supremacy over MozJPEG: Achieve decisive rate-matched BD-rate
    improvements across Butteraugli (3-norm & max-norm), SSIMULACRA2, CIEDE2000,
    and CAMBI, with blind visual A/B superiority in saturated color transitions
    (Sharp YUV), dark gradient smoothness, and natural micro-texture retention
    (ac-bias).
2.  Competitive Standing vs. Jpegli (Standard YCbCr Regime): Match or outperform
    Jpegli (YCbCr mode) across 0.4–2.5 bpp (typical web and photographic quality
    65–92) in SSIMULACRA2 and Butteraugli, while offering an optional XYB + ICC
    mode achieving parity with Jpegli --xyb.
3.  Multi-Core Throughput:
      - Fast Path (--speed 7..9, Adaptive Zero-Bias, no Trellis): Match or
        exceed single-thread Jpegli throughput via AVX2/NEON SIMD while scaling
        near-linearly across CPU cores via rayon.
      - High-Quality Path (--speed 4..6, Hybrid Daala-Trellis + Scan
        Optimization): Deliver \ge 2.5\times–5\times faster wall-clock encoding
        than single-threaded MozJPEG on 8–16 core workstations at superior
        perceptual fidelity.
4.  Zero-Defect Conformance & Determinism: 0 warnings or errors under
    libjpeg-turbo (djpeg), zune-jpeg, and jpeg-decoder; 100% bit-exact SHA-256
    reproducibility across --threads 1 and --threads N.

2. Workspace Architecture, Module Map, and IP/Licensing Governance

2.1 Three-Crate Rust Cargo Workspace

ct-jpeg/
├── Cargo.toml                      # Workspace manifest, release LTO/PGO profiles, SIMD feature flags
├── crates/
│   ├── ct-jpeg-core/               # [Apache-2.0] Pure-Rust core psychovisual JPEG encoder library
│   │   └── src/
│   │       ├── lib.rs              # Public EncoderConfig, EncodeError, zero-copy planar/interleaved APIs
│   │       ├── prof.rs             # Cycle-level stage-median profiler (rdtsc / monotonic hardware counters)
│   │       ├── color/              # f32 sRGB/Linear, YCbCr, Sharp YUV, XYB + compact ICC, auto-subsampling
│   │       ├── analyze/            # Daala 4x4 min-var Activity Map, 2x2 Structure Tensor, Wang/Muijs JPEG detector
│   │       ├── transform/          # Orthonormal 8x8 f32 FDCT/IDCT + AVX2/NEON SIMD kernels
│   │       ├── psycho/             # PSNR-HVS-M (CSF + intra-block masking), contrast_var_dist, sub-LSB dithering
│   │       ├── quantize/           # DQT base/refinement, Adaptive Zero-Bias, Hybrid Daala-Trellis (AC+DC), Overshoot Deringing
│   │       ├── entropy/            # Package-Merge Huffman (<=16b, no all-1s), Scan Script Optimizer, BitWriter, (opt) Arithmetic
│   │       └── container/          # JFIF/APP markers, EXIF/XMP/ICC passthrough, ISO 21496-1 Gain Map writer
│   ├── ct-jpeg-cli/                # [Apache-2.0] Ergonomic 2-layer CLI, PNG/TIFF/WebP/JXL/EXR/JPEG ingest, target-metric solver
│   └── ct-jpeg-bench/              # [Apache-2.0] Automated metrology CI: Butteraugli, SSIMULACRA2, CIEDE2000, CAMBI, decoder fuzzing
└── ci/
    └── corpus_manifest.toml        # Versioned 5-domain validation corpus & reference baseline snapshots

2.2 Clean-Room IP & Patent Hygiene Mandate

1.  Permissive License (Apache-2.0): Zero GPL/LGPL dependencies;
    ffmpeg is never linked.
2.  Explicit Exclusion of Directional Loop-Filter Patents (No CDEF):
      - Active patents cover directional deringing via predetermined pixel-line
        projection templates combined with non-linear conditional replacement
        filtering (e.g., Mozilla's US10432932B2, and third-party AV1-era CDEF
        patents such as US10645383B2, US11483557B2, and US11272175B2). Moreover,
        the AOMedia Patent License 1.0 grants royalty-free rights exclusively
        for AV1 implementations, not JPEG encoders,.
      - Mandatory Rule: CT-JPEG strictly prohibits implementing CDEF-style
        directional pixel-line projection detectors or conditional replacement
        deringing filters. Instead, edge orientation and linearity detection
        inside analyze/ relies exclusively on 1980s classical 2×2 Gradient
        Structure Tensor analysis (Bigün–Granlund / Förstner) and direct 8×8 DCT
        directional subband energy anisotropy (decades-old public-domain prior
        art with superior continuous rotational invariance).
3.  SIMD Verification Hygiene: Scalar Rust reference implementations are
    mandatory oracles for FDCT, Sharp YUV, Activity Masking, PSNR-HVS-M, and
    Trellis Viterbi. All AVX2/NEON intrinsic paths (whether safe-token SIMD via
    archmage or isolated unsafe submodules) must pass check_simd
    scalar-equivalence tests in CI.

3. Formal Mathematical Invariants and System Contracts

Every module in ct-jpeg-core must satisfy six non-negotiable invariants.
Violating any invariant triggers an automatic CI failure.

Invariant I: End-to-End f32 Internal Precision ("No Early 8-Bit Truncation")

Let I_{\text{in}} be an 8-bit ([0..255]), 16-bit ([0..65535]), or linear f32
source image.

  - Mandate: All color space transformations (sRGB -> Linear, RGB -> YCbCr or
    XYB), Sharp YUV downsampling, 8x8 FDCT, psychovisual analysis, and Overshoot
    Deringing must operate natively in f32 without intermediate u8 rounding or
    clamping prior to final DCT coefficient quantization.
  - Rationale: Preserving fractional sub-LSB precision in 16-bit/f32 gradients
    allows JPEG's 11-bit internal DCT domain ([-1024, 1023]) to encode >8-bit
    tonal continuity and eliminates cumulative quantization drift.

Invariant II: Exact 8\times 8 DCT Parseval Scaling & Unified \lambda Calibration

Let C = \mathcal{T}(B - 128) denote the orthonormalized 2D 8\times 8 Type-II DCT
of block B, where basis norms satisfy \sum_{x,y} |\phi_{u,v}(x,y)|^2 = 1.

  - Mandate: Spatial and transform-domain metrics (PSNR-HVS-M CSF matrix
    W_{\text{CSF}}[u,v], contrast_var_dist_8x8 variance terms \sigma^2, DQT step
    Q_{u,v}, and Trellis \lambda) must enforce exact Parseval alignment:
    \sum_{x=0}^7 \sum_{y=0}^7 \big(B(x,y) - \hat{B}(x,y)\big)^2 = \sum_{u=0}^7 \sum_{v=0}^7 \big(C_{u,v} - \hat{C}_{u,v}\big)^2
    In Hybrid Daala-Trellis, distortion D(C_k, \hat{q}_k Q_k) and rate penalty
    \lambda \cdot R(\hat{\mathbf{q}}) must operate in matched normalized 8-bit
    energy units so DQT frequency weighting never distorts EOB placement or
    coefficient survival across quality targets.

Invariant III: 4\times 4 Edge Protection, Structure Tensor Guard, & ac-bias Flat-Region Gate

  - Mandate:
    1.  Edge & Line Protection: If an 8\times 8 block exhibits high sub-block
        variance asymmetry across its 4\times 4 quadrants (hard edge abutting a
        smooth area) or high directional coherency C_{\text{dir}}(b) in the 2x2
        Structure Tensor, its local Activity Masking tolerance M(b) is clamped
        \le 1.0 (preventing mosquito noise and stroke erosion).
    2.  Gradient Protection: Blocks identified as low-slope continuous gradients
        (0 < \sigma_{\text{block}}^2 < \tau_{\text{grad}}) suppress dead-zone
        widening and engage subtle sub-LSB dithering to suppress CAMBI banding.
    3.  ac-bias Flat/Noise Gate: The Daala PVQ AC band-energy preservation
        weight w_{\text{psy}}(b) inside Trellis must attenuate smoothly to 0.0
        in flat or pure-noise regions so low-bitrate quantization never
        hallucinates synthetic high-frequency ringing.

Invariant IV: Strict ITU-T T.81 Bitstream Compliance & Bounds

1.  Coefficient & Differential Bounds (8-Bit Baseline SOF0 & Progressive SOF2):
      - Unquantized level-shifted pixel range is [-128, 127], yielding
        signed 11-bit unnormalized DCT bounds [-1024, 1023].
      - Quantized AC coefficients must strictly obey
        \hat{q}_{k} \in [-1023, 1023] (Category SSSS \in [1, 10]).
      - Quantized DC coefficients must obey \hat{q}_0 \in [-1024, 1023] and DC
        DPCM differences \Delta \text{DC}_i = \text{DC}_i - \text{DC}_{i-1} must
        strictly obey \Delta \text{DC}_i \in [-2047, 2047] (Category SSSS
        \in [0, 11]).
      - Overshoot Deringing must clamp spatial modifications so transformed &
        quantized outputs never breach these bounds or cause 16-bit integer IDCT
        wrap-around in standard decoders (libjpeg-turbo).
2.  Huffman Table Validity (DHT):
      - All Huffman code lengths L_i must obey 1 \le L_i \le 16 via
        Kraft-bounded Package-Merge length limiting.
      - All-ones prohibition: Per ITU-T T.81 Annex C and Annex K.2, no valid
        transmitted Huffman codeword may consist entirely of 1 bits (including
        length-16 codes),. A phantom pseudo-symbol must reserve the deepest
        all-1s slot and be omitted from DHT.
3.  Marker & Byte-Stuffing Integrity: Every 0xFF byte emitted inside
    entropy-coded segments (ECS) must immediately be followed by 0x00; marker
    ordering (SOI \rightarrow APP0/APPn \rightarrow DQT \rightarrow SOF
    \rightarrow DHT \rightarrow SOS \rightarrow \dots \rightarrow EOI) must
    conform strictly to T.81 / JFIF.

Invariant V: Deterministic Bit-Exact Reproducibility

  - Mandate: Repeated invocations with identical inputs, arguments, and any
    --threads N (N \ge 1) must yield identical SHA-256 output files.
      - Sub-LSB dithering derives SplitMix64 PRNG state solely from
        (global_seed, component_id, block_y, block_x).
      - Parallel rayon block/MCU processing collects quantized coefficients into
        deterministic (block_y, block_x) slices; all histogram reductions (DQT
        refinement, Scan Script search, DHT symbol counts) execute in
        deterministic row-major order.

Invariant VI: Colorimetry, Linear-Light Subsampling, & XYB Safety

  - Mandate:
    1.  Chromatic subsampling (4:2:0, 4:2:2) must run through linear-light /
        Sharp YUV modeling so saturated borders do not suffer gamma-space
        luminance darkening.
    2.  Source ICC profiles (e.g., Display P3, Adobe RGB) are respected via
        moxcms or preserved in APP2; when --colorspace xyb is selected, CT-JPEG
        must embed a verified compact XYB ICC profile in APP2 and warn
        explicitly if --metadata strip would discard color management.

4. Core Psychovisual & Compression Algorithms

4.1 High-Precision Color Engine, Sharp YUV, and Dual YCbCr/XYB Modes

1.  Unified f32 Ingestion & Color Management: Ingests 8-bit u8, 16-bit u16, or
    f32 images (normalized to [0.0, 255.0] nominal float range while preserving
    sub-LSB fractional precision). Integrates moxcms for wide-gamut ICC
    interpretation or source ICC passthrough in YCbCr.
2.  Sharp YUV Linear-Light Subsampling (4:2:0 & 4:2:2): Naive downsampling in
    gamma-encoded Y'CbCr induces dark halos and chroma bleeding on saturated
    transitions (e.g., red text on cyan/blue backgrounds). CT-JPEG implements
    Sharp YUV in f32 (vectorized via AVX2/NEON):
      - Converts input RGB \rightarrow Linear RGB using exact transfer
        characteristics.
      - Executes 3–4 fast Gauss-Newton / fixed-point iterations solving for
        optimal downsampled (Cb, Cr) and compensated per-pixel Y assuming the
        decoder applies bilinear chroma upsampling followed by Y'CbCr -> RGB ->
        Linear RGB, minimizing linear-light luminance and chroma reconstruction
        distortion,.
3.  Intelligent --subsampling auto Policy: Evaluates block-level saturated
    chromatic gradient energy relative to luma edge contrast. When high-contrast
    colorful UI text, syntax-highlighted code, or crisp vector edges exceed
    threshold \tau_{\text{chroma\_edge}}, CT-JPEG promotes the image
    automatically to 4:4:4.
4.  Triple Independent Quantization Tables (Y, Cb, Cr): Unlike legacy encoders
    sharing a single chroma DQT, CT-JPEG leverages JPEG's 4 DQT slots to
    transmit independent DQT matrices for Y, Cb, and Cr, reflecting asymmetric
    human CSF sensitivity across red-green (Cr) and blue-yellow (Cb) opponent
    channels.
5.  Optional XYB Opponent Color Space (--colorspace xyb): Transforms linear RGB
    to the LMS-derived XYB perceptual opponent space paired with specialized X,
    Y, B DQT matrices and an embedded compact ICC profile in APP2. Delivers
    ~8–12% extra perceptual BD-rate compression in ICC-compliant
    browsers/viewers while remaining strictly opt-in to protect unmanaged legacy
    pipelines.

4.2 Daala Spatial Psychovisual Model Adapted to 8\times 8 Blocks

Because JPEG lacks per-block delta_q, CT-JPEG maps Daala spatial masking theory
onto a per-block sensitivity multiplier M(b) \in [0.25, 2.50] controlling both
Adaptive Zero-Bias and Trellis \lambda_{\text{local}}(b):

1.  Sub-Block 4\times 4 Variance Min-Pooling (Daala Edge Protection): For each
    8\times 8 luma block b, compute variances across the four 4\times 4
    quadrants \{q_0 \dots q_3\} plus the centered 4\times 4 overlap q_c:
    \sigma_{\min}^2(b) = \min\big(\sigma_{q_0}^2, \sigma_{q_1}^2, \sigma_{q_2}^2, \sigma_{q_3}^2, \sigma_{q_c}^2\big)
      - Why: An 8\times 8 block straddling a sharp boundary next to a smooth sky
        has large whole-block variance, yet quantization mosquito noise
        concentrates visibly inside the smooth half. Min-pooling
        \sigma_{\min}^2(b) keeps protection locked on edge blocks (Invariant
        III).
2.  Clean-Room 2×2 Gradient Structure Tensor (Continuous Directional Coherency):
    Over each 8\times 8 block (with 1-pixel context padding), compute 3\times 3
    Sobel/Scharr gradients (g_x, g_y) and form the classical 2×2 structure
    tensor:
    J_{xx} = \sum g_x^2, \quad J_{yy} = \sum g_y^2, \quad J_{xy} = \sum g_x g_y
    C_{\text{dir}}(b) = \frac{(J_{xx} - J_{yy})^2 + 4 J_{xy}^2}{(J_{xx} + J_{yy} + \epsilon)^2} \in [0, 1]
    Combined with DCT subband anisotropy (ratio of axial u=0 \lor v=0 energy to
    isotropic mid-band energy), high C_{\text{dir}}(b) identifies linear
    structures (hair, eyelashes, typography, illustration linework) at any
    continuous angle \theta \in [0, \pi), clamping M(b) \le 1.0 to prevent
    broken strokes. Conversely, high J_{xx} + J_{yy} with low C_{\text{dir}}(b)
    flags isotropic texture/foliage that safely masks aggressive quantization.
3.  Weber Luminance Masking & Perceptual Variance Preservation
    (contrast_var_dist_8x8): Adjusts M(b) by local mean luminance (protecting
    dark shadow detail while exploiting mid-tone contrast masking) and evaluates
    block texture conservation via symmetric contrast-variance distortion:
    D_{\text{var}}(S, \hat{S}) = \text{SSE}(S, \hat{S}) \cdot \frac{\sigma_S^2 + \sigma_{\hat{S}}^2 + C_1}{2\sqrt{\sigma_S^2 \sigma_{\hat{S}}^2 + C_2}}, \qquad C_2 = (C_1/2)^2
    guaranteeing D_{\text{var}} = \text{SSE} in flat blocks
    (\sigma_S^2 = \sigma_{\hat{S}}^2 = 0) while penalizing variance collapse on
    textured surfaces.
4.  Directional Sub-LSB Gradient Dithering (CAMBI Guard): In smooth tonal slope
    blocks (0 < |\nabla| < \tau_{\text{slope}} and low \sigma_{\text{block}}^2),
    adds deterministic zero-mean SplitMix64 blue-noise perturbations
    (\pm 0.30\text{–}0.45 LSB, tapering smoothly to 0.0 below --distance 0.35)
    prior to FDCT to eliminate 8-bit contour banding without wasting bits on
    high-frequency noise.

4.3 Hybrid Daala-Trellis RDOQ (Adaptive Zero-Bias + Viterbi AC/DC)

Tier 1 — Fast Path (--speed 7..10): Perceptual Adaptive Zero-Bias

Bypasses dynamic programming completely. Each DCT coefficient C_{u,v} uses a
spatially modulated dead-zone offset z_{u,v}(b) \in [0.42, 0.78] driven by M(b)
and frequency band (u,v),:
\hat{q}_{u,v} = \text{sign}(C_{u,v}) \cdot \max\left(0,\; \left\lfloor \frac{|C_{u,v}|}{Q_{u,v}} + 1.0 - z_{u,v}(M(b)) \right\rfloor \right)

Tier 2 — High-Efficiency Path (--speed 0..6): Hybrid Daala-Trellis RDOQ

Combines RLE Viterbi optimization with PSNR-HVS-M intra-block masking and
Daala's PVQ AC energy conservation:

1.  PSNR-HVS-M Between-Coefficient Contrast Masking + CSF: For each 8\times 8
    block, computes Ponomarenko's local DCT masking threshold
    \delta_{\text{mask}}(k) from the block's unquantized AC basis energies,:
    d_{\text{HVS-M}}(k, \hat{q}_k) = W_{\text{CSF}}[k]^2 \cdot \max\Big(0,\; |C_k - \hat{q}_k Q_k| - \delta_{\text{mask}}(k)\Big)^2
2.  Daala PVQ-Inspired AC Energy Conservation (ac-bias): Prevents Trellis from
    collapsing subtle micro-texture into zero runs by penalizing AC band energy
    loss on verified texture blocks (w_{\text{psy}}(b) = 0 on flat/noisy blocks
    per Invariant III):
    J_{\text{block}}(\hat{\mathbf{q}}) = \sum_{k=1}^{63} d_{\text{HVS-M}}(k, \hat{q}_k) + w_{\text{psy}}(b) \cdot \left(\sqrt{E_{\text{AC}}(\mathbf{C})} - \sqrt{E_{\text{AC}}(\hat{\mathbf{q}}\mathbf{Q})}\right)^2 + \lambda_{\text{local}}(b) \cdot R_{\text{Huffman}}(\hat{\mathbf{q}})
    where \lambda_{\text{local}}(b) = \lambda_{\text{base}}(d) / M(b). Inside
    the linear k = 1 \dots 63 Viterbi pass, the global energy penalty is cleanly
    linearized per frequency band via a first-order energy-deficit gradient
    offset derived from the initial zero-bias quantization pass, maintaining
    strict O(64) Bellman optimality.
3.  Pruned Viterbi (run, size) Graph & EOB Optimization:
      - Evaluates at most 3–4 candidate integer levels per index k:
        \{\text{round}(C_k/Q_k),\; \text{trunc}(C_k/Q_k),\; \text{best\_shorter\_bitlen}(C_k/Q_k),\; 0\}.
      - Computes exact (zero_run, bit_size) Huffman symbol costs (including ZRL
        = 0xF0 runs) plus magnitude bits, and jointly solves optimal early EOB
        (0x00) truncation.
      - Multi-Pass Huffman Feedback (--speed 0..2): Optionally updates empirical
        Huffman bit-length tables from Pass-1 quantized frequencies and executes
        one fast refinement pass.
4.  1D DPCM-Aware DC Trellis: Across each MCU row, runs a fast 1D Viterbi DP
    over quantized DC levels \hat{q}_{0,i}, jointly optimizing DC error (plus
    vertical/horizontal inter-block gradient smoothness) against the
    differential Huffman cost of
    \Delta \text{DC}_i = \hat{q}_{0,i} - \hat{q}_{0,i-1}.

4.4 DCT-Domain Overshoot Deringing (Bounded Alternating Projection)

On crisp transitions adjacent to saturated regions (<= 0.5 or >= 254.5),
truncated DCT bases produce Gibbs ringing inside the flat saturated region.
Exploiting standard [0, 255] decoder IDCT output clamping, CT-JPEG executes 2–3
bounded alternating spatial/DCT projection steps pushing saturated samples
safely beyond [0, 255] (clamped strictly inside [-32.0, 287.0] and post-FDCT
quantized limits [-1023, 1023] per Invariant IV) to flatten visible ringing
oscillations inside the displayed [0, 255] range.

4.5 Per-Image DQT Refinement & Progressive Scan Script Optimization

1.  Psychovisually Calibrated Base DQT Matrices: Independent Y, Cb, Cr (and XYB)
    base matrices calibrated jointly against Butteraugli, SSIMULACRA2, and
    PSNR-HVS-M with nonlinear frequency scaling across --distance,.
2.  Per-Image Coordinate-Descent DQT Refinement (--speed 0..2): Using a
    stratified 15%–25% sample of cached f32 DCT blocks, optimizes per-band
    multipliers Q_{u,v} via fast coordinate descent incorporating a calibrated
    Trellis shrinkage model before executing final quantization.
3.  Zero-Loss Progressive Scan Script Optimizer (--progressive): Without
    repeating FDCT or Trellis, tests ~20–30 candidate progressive scan
    decompositions (DC merged vs. component-split, spectral selection bands
    Ss..Se, successive approximation bit-planes Ah/Al) directly over quantized
    symbol histograms, selecting the scan layout and per-scan DHT tables
    minimizing exact file byte count (typically 3%–7% lossless size savings).
4.  Length-Limited Huffman Builder (Package-Merge): Guarantees optimal canonical
    Huffman tables strictly bounded to \le 16 bits with phantom symbol exclusion
    preventing all-1 codewords (Invariant IV),.

4.6 Pre-Compressed JPEG Source Analyzer & Modular HDR (ISO 21496-1)

1.  Generational Re-Compression Guard (--source-repair auto): Computes a fast
    8\times 8 Wang/Muijs blockiness metric plus high-frequency DCT histogram
    comb-periodicity detection. If an incoming file was previously
    JPEG-compressed:
      - Applies gentle, strictly boundary-aligned 8\times 8 seam deblocking
        prior to FDCT so bits are not wasted encoding stale grid seams;
      - Estimates prior quantization step sizes to mitigate double-quantization
        beat artifacts.
2.  Standards-Compliant HDR Gain Maps (ISO 21496-1 / UltraHDR): When given HDR
    input (EXR, 16-bit linear, PQ/HLG AVIF/PNG, or base+gainmap pair) and
    --hdr-gainmap, generates a backward-compatible SDR base JPEG via CT-JPEG,
    computes and compresses the logarithmic Gain Map plane via CT-JPEG, and
    emits normative APP2 (urn:iso:std:iso:ts:21496:-1) metadata + MPF
    multi-picture directory,,.

5. Execution Pipeline, Quality Parameterization, and Two-Layer UX

5.1 Single-Pass Parallel Execution Graph (Zero Disk Spill)

CT-JPEG executes entirely in memory with deterministic parallel stages:

1.  Stage 1 — Ingestion & Color Prep (Parallel Strips via rayon): Decode image
    \rightarrow f32 linear/color-managed buffers \rightarrow optional
    source-repair & --subsampling auto evaluation \rightarrow Sharp YUV
    (4:2:0/4:2:2) or full-res 4:4:4 (YCbCr or XYB).
2.  Stage 2 — Embarrassingly Parallel Block Engine (rayon over MCU-Rows): Each
    thread processes independent 8\times 8 blocks in L1/L2 cache:
      - Daala 4\times 4 min-var + 2x2 Structure Tensor coherency + gradient
        slope detection;
      - Sub-LSB gradient dithering + bounded Overshoot Deringing;
      - AVX2/NEON f32 FDCT 8\times 8;
      - (Optional --speed 0..2): 15%-stratified DQT coordinate refinement;
      - Adaptive Zero-Bias (fast path) or pruned AC Hybrid Daala-Trellis.
3.  Stage 3 — Global DC-DPCM & Entropy Optimization (In-Memory i16 Grid):
      - 1D DC DPCM Trellis across MCU rows;
      - (Optional --speed 0..2): Pass-2 AC Trellis using empirical Pass-1
        Huffman costs;
      - Progressive Scan Script histogram search (or Baseline 2-pass DHT
        optimization);
      - Canonical Package-Merge DHT generation.
4.  Stage 4 — Deterministic Bitstream Assembly: Writes SOI \rightarrow
    APP0/APP1/APP2 (metadata / XYB ICC / ISO 21496-1) \rightarrow DQT
    \rightarrow SOF0/SOF2 \rightarrow DHT \rightarrow SOS scans (with 0xFF 0x00
    stuffing) \rightarrow optional MPF Gain Map \rightarrow EOI.

5.2 Perceptual --distance, --quality, and Instant --target-metric

1.  Continuous Quality Scales:
      - --distance <f32> (0.1..10.0+): Primary perceptual JND scale anchored to
        Butteraugli (1.0 = web/visual transparency threshold; 0.5 = archival
        master),.
      - -q, --quality <0.0..100.0>: Smooth continuous float mapping onto
        --distance (-q 85.0 default).
2.  Instant --target-metric <ssimu2:X | butteraugli:Y> Solver: Reuses cached f32
    DCT coefficients and Daala activity maps already residing in RAM—requiring
    zero redundant color conversion, Sharp YUV, or FDCT invocations:
      - Runs 3–4 rapid bisection/secant quantization probes over a
        deterministic 15% stratified block subset (lightweight quantization +
        fast IDCT + subset metric score);
      - Converges within \pm 0.5 SSIMULACRA2 or \pm 0.05 Butteraugli before
        executing Stages 3–4 once.

5.3 Two-Layer CLI & Profile Matrix

| Tier       | Flag & Range                                                                                                                                                                         | Behavior & Internal Coupling                                                                                                                                                                              |
| :--------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Simple** | `-d, --distance <f32>` / `-q, --quality <0..100>`                                                                                                                                    | Continuous perceptual quality control (`--quality 85` default).                                                                                                                                           |
| **Simple** | `--speed <0..10>` *(default: `4`)*                                                                                                                                                   | Monotonic preset gating Trellis, DC DP, `DQT` refinement, Pass-2 Huffman feedback, and scan search depth.                                                                                                 |
| **Simple** | `--tune <auto\|photo\|art\|text\|clean>`                                                                                                                                             | `auto` adapts per image; `text` forces `4:4:4` promotion bias, strong *Overshoot Deringing*, and strict $4\times 4$ + Structure Tensor protection; `art` boosts line conservation & `CAMBI` anti-banding. |
| **Simple** | `--subsampling <auto\|444\|422\|420>`                                                                                                                                                | `auto` uses `4:2:0` *Sharp YUV* for natural photography and switches to `4:4:4` on dense colorful UI/text edges.                                                                                          |
| **Simple** | `--target-metric <ssimu2:X \| butteraugli:Y>`                                                                                                                                        | In-memory fast DCT-domain bisection solver targeting user metric directly.                                                                                                                                |
| **Power**  | `--baseline` / `--progressive` *(default: `progressive`)*                                                                                                                            | Selects universal `SOF0` for legacy embedded decoders or `SOF2` with scan optimization.                                                                                                                   |
| **Power**  | `--metadata <minimal\|icc\|all\|strip>`                                                                                                                                              | Controls `EXIF`/`XMP`/`ICC` retention and optional EXIF orientation baking.                                                                                                                               |
| **Power**  | `--hdr-gainmap`                                                                                                                                                                      | Produces backward-compatible `ISO 21496-1` SDR + Gain Map `MPF` container from HDR sources.                                                                                                               |
| **Expert** | `--colorspace <ycbcr\|xyb>`, `--aq-strength <f32>`, `--ac-bias <f32>`, `--deringing <0..2>`, `--sharp-yuv <on\|off>`, `--source-repair <auto\|off>`, `--arithmetic`, `--threads <N>` | Explicit overrides for researchers, archival tuning, and ablation testing.                                                                                                                                |

6. Exclusive Modern Psychovisual Metrology & Corpus Governance

6.1 Authorized Metric Stack (PSNR / Plain SSIM Excluded)

Plain PSNR and SSIM are excluded from optimization objectives and PR release
gates. CT-JPEG standardizes strictly on:

1.  Butteraugli (3-norm & max-norm): Spatial worst-case artifact, ringing, and
    color bleed detector.
2.  SSIMULACRA2 ([-inf..100]): Multi-scale XYB structural/texture fidelity
    metric.
3.  CIEDE2000 (\Delta E_{00}): Chromatic accuracy across skin tones and
    subsampled edges.
4.  CAMBI: Mandatory gradient-contour banding regression guard.
5.  CVVDP (JOD, Fullscreen-Normalized): Secondary perceptual verification on
    high-resolution photography.

6.2 Five-Domain Still-Image Validation Corpus & Decoder Matrix

1.  Domain 1 — Natural Photography & Portraits: Skin tones, hair, bokeh (tests
    ac-bias, CIEDE2000, SSIMULACRA2).
2.  Domain 2 — Nocturnal & Low-Key Gradients (16-bit source): Twilight skies,
    studio backdrops, haze (stress-tests f32 precision, sub-LSB dithering, and
    CAMBI).
3.  Domain 3 — High-Entropy Textures & Photochemical Film Scans: Foliage,
    gravel, water spray, 35mm grain (tests Structure Tensor isotropy vs. texture
    conservation).
4.  Domain 4 — UI, Typography, Vector Art & Cel Illustration: Crisp black/white
    text, thin dark ink strokes, saturated red/blue UI icons (stress-tests
    Overshoot Deringing, 4\times 4 min-var protection, Sharp YUV, and 4:4:4
    auto-promotion).
5.  Domain 5 — Re-Compressed JPEG Sources & HDR EXR/AVIF: Pre-quantized web
    JPEGs and wide-dynamic-range inputs (tests Wang/Muijs source guard and
    ISO 21496-1 Gain Maps).

Mandatory Decoder Matrix: Every CI artifact must decode cleanly under
libjpeg-turbo (djpeg), zune-jpeg, and jpeg-decoder, plus ICC verification via
moxcms on --colorspace xyb.

7. Exhaustive Phased Engineering Roadmap (Phases 0 – 5)

No phase may begin until the previous phase's Exit Gate passes 100%.

Phase 0: Workspace Infrastructure, Cycle Profiler, and Metrology CI

  - Objective: Establish the 3-crate workspace, cycle profiler (prof.rs), and
    automated perceptual benchmarking suite before implementing encoding
    optimizations.
  - Targets: Root Cargo.toml, crates/ct-jpeg-{core,cli,bench}, ci/.
  - Engineering Tasks:
    1.  Initialize ct-jpeg-core, ct-jpeg-cli, and ct-jpeg-bench (Rust >= 1.89,
        Apache-2.0).
    2.  Integrate prof.rs stage-median cycle counter instrumenting color,
        sharpyuv, fdct, analyze, deringing, trellis, scan_opt, and bitpack.
    3.  Deploy automated BD-rate harness measuring Butteraugli, SSIMULACRA2,
        CIEDE2000, and CAMBI against reference libjpeg-turbo, MozJPEG, and
        Jpegli across all 5 corpus domains.
    4.  Implement decoder conformance harness (zune-jpeg + libjpeg-turbo +
        SHA-256 thread-determinism tests).
  - Exit Gate 0: Workspace compiles cleanly; reference baselines and cycle
    budgets logged across all 5 corpus domains.

Phase 1: f32 Core Pipeline, SIMD FDCT, Sharp YUV, and ITU-T T.81 Bitstream Engine

  - Objective: Deliver a fast, strictly compliant 8-bit Baseline & Progressive
    JPEG encoder in native f32 precision with SIMD acceleration.
  - Targets: color/, transform/, entropy/, container/.
  - Engineering Tasks:
    1.  Implement f32 ingestion (8-bit, 16-bit, f32), linear-light conversions,
        YCbCr matrix, and Sharp YUV iterative/Newton downsampling (4:2:0, 4:2:2)
        with AVX2 and NEON kernels (check_simd verified).
    2.  Implement Parseval-calibrated 8x8 f32 FDCT (with AVX2/NEON vectorization
        verified against scalar reference).
    3.  Implement baseline calibrated DQT matrices (independent Y, Cb, Cr
        tables) and Package-Merge length-limited Huffman generator (\le 16 bits,
        phantom all-1s guard per Invariant IV),.
    4.  Implement SOF0 / SOF2 bitstream writer (0xFF 0x00 stuffing, JFIF,
        EXIF/ICC/XMP passthrough) + rayon parallel MCU-row FDCT/quantization.
  - Exit Gate 1: 100% pass on fuzzed arbitrary image dimensions (1x1 up to
    16384x16384, non-multiple-of-8/16 edges) across libjpeg-turbo and zune-jpeg;
    measurable Butteraugli / CIEDE2000 advantage on Domain 4 edges via Sharp
    YUV; identical SHA-256 across --threads 1..16.

Phase 2: Daala Spatial Psychovisual Engine, Adaptive Zero-Bias, & Overshoot Deringing

  - Objective: Achieve Jpegli-tier fast-path psychovisual quality
    (--speed 7..10) without dynamic programming overhead.
  - Targets: analyze/, psycho/, quantize/{deadzone,deringing}.rs.
  - Engineering Tasks:
    1.  Implement analyze/: Daala 4\times 4 sub-block min-variance edge
        protection, clean-room 2×2 Structure Tensor continuous coherency + DCT
        anisotropy detector, Weber luminance/contrast masking, and
        saturated-edge detector.
    2.  Implement perceptual Adaptive Zero-Bias mapping Daala's activity map
        M(b) onto per-coefficient dead-zones (vectorized in AVX2/NEON).
    3.  Implement bounded DCT-domain Overshoot Deringing (Invariant IV bounds
        verified against libjpeg-turbo integer IDCT).
    4.  Implement deterministic positional SplitMix64 sub-LSB gradient dithering
        for CAMBI anti-banding on smooth gradient blocks.
  - Exit Gate 2: Fast path (--speed 8) beats libjpeg-turbo decisively across
    Butteraugli, SSIMULACRA2, and CAMBI and achieves competitive parity with
    Jpegli (YCbCr) at matched speed; zero IDCT overflow bugs on Domain 4.

Phase 3: Hybrid Daala-Trellis RDOQ & Progressive Scan Script Optimizer

  - Objective: Unlock maximum compression efficiency and micro-texture fidelity
    (--speed 0..6) while scaling cleanly across CPU cores.
  - Targets: psycho/psnr_hvs_m.rs, quantize/trellis.rs, entropy/scan_opt.rs.
  - Engineering Tasks:
    1.  Implement PSNR-HVS-M (CSF + Ponomarenko intra-block contrast masking)
        and contrast_var_dist_8x8 under Invariant II Parseval equivalence.
    2.  Implement pruned AC Viterbi Trellis (<= 3–4 candidates per coefficient)
        incorporating PSNR-HVS-M, linearized Daala PVQ ac-bias energy
        conservation (guarded on flat/noisy blocks per Invariant III), EOB
        optimization, and optional Pass-2 Huffman feedback (--speed 0..2).
    3.  Implement 1D DPCM-aware DC Trellis over MCU rows.
    4.  Implement fast histogram-based Progressive Scan Script Optimizer
        (Ss..Se, Ah/Al, joint vs. split DC scans) and verify rayon parallel
        scaling across all stages.
  - Exit Gate 3: Net BD-rate wins across SSIMULACRA2, Butteraugli, and CIEDE2000
    over MozJPEG across all 5 domains; \ge 4\times–6\times speedup on 8 cores
    vs. 1 thread; zero waxy texture degradation on Domains 1 & 3.

Phase 4: Elite Features (XYB + ICC, Per-Image DQT Tuning, Re-Encode Guard, & ISO 21496-1)

  - Objective: Add opponent-colorimetry, adaptive matrix refinement,
    source-repair, and HDR Gain Map capabilities.
  - Targets: color/{xyb,auto_subsampling}.rs, quantize/dqt_opt.rs,
    analyze/source_jpeg.rs, container/gainmap.rs.
  - Engineering Tasks:
    1.  Implement opt-in --colorspace xyb with embedded compact XYB ICC profile
        in APP2 and specialized X, Y, B DQT matrices (Invariant VI).
    2.  Implement --subsampling auto chromatic edge density detector (4:2:0 vs.
        4:4:4 promotion).
    3.  Implement stratified 15%-block Per-Image DQT Coordinate Refinement
        (--speed 0..2) tuned with Trellis shrinkage awareness.
    4.  Implement Wang/Muijs + DCT comb-periodicity source JPEG detector
        (--source-repair auto) for gentle boundary-aligned deblocking prior to
        FDCT.
    5.  Implement ISO 21496-1 (APP2 + MPF) Gain Map encoding for HDR sources
        (--hdr-gainmap), and optional --arithmetic (SOF9/SOF10).
  - Exit Gate 4: --colorspace xyb achieves ~8–12% additional perceptual BD-rate
    reduction over YCbCr under ICC-aware viewers; Domain 5 re-encoded JPEGs show
    zero block amplification; HDR Gain Map outputs validate cleanly in
    ISO 21496-1 checks.

Phase 5: Preset Calibration, Instant --target-metric, PGO/LTO, and v1.0.0-release Audit

  - Objective: Finalize Zero-Config presets, deliver the in-memory target-metric
    solver, and certify Section 1.2 release gates.
  - Targets: ct-jpeg-core/src/config.rs, ct-jpeg-cli, ci/.
  - Engineering Tasks:
    1.  Calibrate monotonic --speed 0..10, --tune profiles (auto, photo, art,
        text, clean), and continuous --distance \leftrightarrow --quality
        curves.
    2.  Implement the instant --target-metric <ssimu2:X | butteraugli:Y> solver
        reusing cached f32 DCT coefficients + Daala maps over a 15% stratified
        subset.
    3.  Build PGO/LTO release profiles and execute the final blind visual A/B
        and BD-rate audit against libjpeg-turbo, MozJPEG, and Jpegli / ZenJPEG.
  - Exit Gate 5 (v1.0.0-release): All Section 1.2 thresholds, Section 3
    Invariants I–VI, and Section 6 metrology gates certified green.

8. Team Governance and Failure-Mode Playbook

8.1 Three-Track Module Ownership Matrix

| Track                                             | Crate & Module Ownership                                               | Active Phases        | Blocking Dependencies & Invariants                                                      |
| :------------------------------------------------ | :--------------------------------------------------------------------- | :------------------- | :-------------------------------------------------------------------------------------- |
| **Track A: Core Transform, Entropy & SIMD**       | `transform/`, `entropy/`, `container/`, `prof.rs`, `rayon` concurrency | 0, 1, 3.4, 4.5       | Owns **Invariants I, IV, V**; unblocks Track B with `f32` SIMD FDCT and `Package-Merge` |
| **Track B: Color, Daala Psychovisuals & Trellis** | `color/`, `analyze/`, `psycho/`, `quantize/`                           | 1.1, 2, 3.1–3, 4.1–4 | Owns **Invariants II, III, VI**; consumes Track A FDCT & cycle budgets                  |
| **Track C: CLI, Target-Metric & Metrology CI**    | `ct-jpeg-cli`, `ct-jpeg-bench`, `ci/`                                  | 0.3–4, 4.5, 5        | Owns Section 6 automated BD-rate gates, decoder fuzzing, and `--target-metric`          |

8.2 Mandatory Pull Request Merge Protocol

Every PR touching ct-jpeg-core must attach automated CI proof of:

1.  cargo test --all-features green including check_simd scalar-equivalence and
    arbitrary-dimension decoder fuzzing (libjpeg-turbo + zune-jpeg).
2.  Bit-exact SHA-256 determinism across --threads 1 and --threads 8.
3.  prof.rs stage-median cycle report confirming no unexpected regression on hot
    paths.
4.  Automated 5-domain BD-rate delta report (Butteraugli 3-norm/max-norm,
    SSIMULACRA2, CIEDE2000, CAMBI).

8.3 Critical Failure-Mode Diagnostic Playbook

| Symptom Observed                                                               | Root-Cause Subsystem                                                                                                                                              | Mandatory Corrective Protocol                                                                                                                              |
| :----------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Waxy/plastic skin tones or erased film grain at medium quality**             | **Invariant III violation:** Trellis running pure MSE/CSF without `ac-bias`, dropping subtle mid-frequency AC coefficients to zero runs.                          | Calibrate Daala PVQ `ac-bias` energy penalty on verified micro-texture blocks (`M(b)` high, low $C_{\text{dir}}(b)$) and check `PSNR-HVS-M` masking scale. |
| **Halo artifacts or integer wrap-around specks around crisp white/black text** | **Invariant IV violation:** *Overshoot Deringing* pushing spatial values too far, overflowing `[-1023, 1023]` AC bounds or 16-bit decoder IDCT accumulators.      | Tighten *Overshoot* excursion margin and enforce hard post-FDCT coefficient clamping inside `[-1023, 1023]` (`AC`) / `[-1024, 1023]` (`DC`).               |
| **Green/purple color shifts when opening `--colorspace xyb` outputs**          | **Color management mismatch:** Viewer strips or ignores the embedded `APP2` `XYB` ICC profile.                                                                    | Keep `YCbCr` as unconditional default; restrict `XYB` to explicit opt-in (`--colorspace xyb`) and emit CLI warning if `--metadata strip` conflicts.        |
| **Blurry colored UI text or darkened red/blue edges**                          | Chromatic subsampling blur: `4:2:0` selected without *Sharp YUV* or without promoting high-saturation UI edges to `4:4:4`.                                        | Verify *Sharp YUV* is active on all `4:2:0`/`4:2:2` paths and tune `--subsampling auto` chroma-edge promotion threshold.                                   |
| **Severe *mosquito noise* around sharp high-contrast borders**                 | **Invariant III failure:** Block variance calculated over whole $8\times 8$ block instead of $4\times 4$ min-pooling, inflating $M(b)$ on mixed edge/flat blocks. | Verify `analyze/` uses $\min_{4\times 4} \sigma^2$ + `2x2` Structure Tensor coherency penalty so mixed edge blocks clamp $M(b) \le 1.0$.                   |
| **Per-image `DQT` refinement degrades quality after Trellis runs**             | **Objective mismatch:** `DQT` refined using simple round-to-nearest proxy instead of accounting for Trellis rate-distortion shrinkage.                            | Incorporate calibrated Trellis shrinkage offset in `dqt_opt.rs` or run a 2-step coordinate-descent update against a fast Trellis probe on the 15% subset.  |
| **Sky/shadow contour lines (`CAMBI` regression) despite 16-bit input**         | **Invariant I violation:** Early `u8` truncation prior to FDCT, or excessive dead-zone widening in low-slope gradient blocks.                                     | Audit end-to-end `f32` buffers; tighten dead-zone on smooth gradients and verify deterministic `SplitMix64` sub-LSB gradient dithering.                    |
| **Decoder fails on extreme synthetic/monochrome images (`DHT` error)**         | **Invariant IV violation:** Huffman tree depth exceeded 16 bits or emitted an all-`1`s codeword (`ITU-T T.81` Annex K.2 failure),.                                | Audit `Package-Merge` depth clamping ($\le 16$) and verify phantom pseudo-symbol exclusion reserves the deepest all-`1`s code slot.                        |
| **Non-deterministic file sizes or `SHA-256` across `--threads N`**             | **Invariant V violation:** Unordered `rayon` reduction in Huffman histogram counting or non-positional PRNG in dithering.                                         | Seed `SplitMix64` strictly from `(seed, comp, by, bx)` and enforce deterministic row-major reduction order before `DQT`/`DHT` building.                    |

Risks, Caveats & Blind Spots

1.  Legal Clearance Boundary: Although replacing CDEF with the classical 1980s
    2x2 Structure Tensor + DCT Anisotropy removes known CDEF patent surface area
    (US10432932B2,, AV1 pool claims,), this document is an engineering
    specification—not a formal legal Freedom-to-Operate (FTO) clearance opinion.
    Commercial high-volume deployments should perform independent patent counsel
    review if required.
2.  Baseline vs. Progressive Decoder Constraints: While Progressive (SOF2)
    saves 3%–7% over Baseline (SOF0) at zero quality cost, progressive decoding
    buffers the entire coefficient grid in RAM. Embedded printers, legacy
    cameras, and constrained IoT displays occasionally reject SOF2 streams;
    --baseline remains fully supported with Hybrid Daala-Trellis, Overshoot
    Deringing, and 2-pass DHT.
3.  Sub-LSB Dithering vs. Pixel Metrics at Extreme Quality (--distance < 0.4):
    At near-transparent quality (Q >= 96), even 0.35 LSB dithering introduces
    slight variance measurable by Butteraugli max-norm. Smoothly taper dithering
    amplitude to 0.0 as --distance approaches 0.35.

