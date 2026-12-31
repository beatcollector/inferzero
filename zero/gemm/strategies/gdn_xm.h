// Taken over from inferzero-140V (MarkusSecundus, Apache License 2.0; NOTICE), written for the Arc 140V. Changed here:
// the products' rows are our 32-bit floats in both forms, any model with Qwen's DeltaNet may take it, and a kernel that
// spills is refused.
// The DeltaNet of a prompt chunk on the matrix units, in blocks of 16 tokens and 16-bit floats (zero/kernels/gdn_xm.cl;
// ARC_GDN_XM), in place of gdn_conv, gdn_recur (or gdn_ahead.cl's three) and gated_norm_quant. A part of class Engine
// (zero/engine.h), included inside the class body, not a header of its own.
//
// ARC_GDN_XM=1: the convolution, the recurrence and the norm in launches of their own; 2: the convolution inside the
// recurrence, its rows never in memory. The state is read and written as gdn_recur keeps it, 32-bit floats: only inside
// a chunk is it held in halves. So saved chats, checkpoints, slots and a draft's replay read what they always read, and
// one token's gdn_recur goes on from it.
//
// conv_out_ holds (1) the conv's rows as halves in its first half and the blocks' decays and gates after them, o_ the
// outputs as halves; then conv_out_ the rows of ssm_out's input as floats, which its rotation reads (H8Src).

  int gx_mode() const {
    const char* e = getenv("ARC_GDN_XM");  // (read at each layer: runz --batch-cases compares its settings)
    return e && *e ? atoi(e) : gemm_defaults().gdn_xm;
  }
  std::string gx_nv() const { return " -DNV=" + std::to_string(hp.ssm_nv); }
  cl_kernel gx_recur_kernel(bool fused) {
    const std::string big = "-cl-intel-256-GRF-per-thread ";
    return kernel("gdnxm", big + (fused ? "-DGX_FUSE" : "-DGX_RECUR") + gx_nv(),
                  fused ? "gx_fuse" : "gx_recur");
  }
  // A recurrence kernel this driver builds without a spill (its inline assembly changes registers in place: a value
  // brought back from memory would be an old copy) and whose work-group it takes. Asked once a form
  int gx_ok_[2] = {-1, -1};
  bool gx_built(bool fused) {
    int& ok = gx_ok_[fused];
    if (ok < 0) {
      try {
        cl_kernel k = gx_recur_kernel(fused);
        const uint32_t spill = kernel_spill(k);
        ok = !spill && kernel_group_fits(k, fused ? hp.ssm_nv / hp.ssm_nk * 128 : 128);
        if (ok) zlog::eprintf("inferzero: ARC_GDN_XM: prompt chunks' DeltaNet in blocks of 16 tokens%s\n",
                              fused ? ", its convolution in the same launch" : "");
        else zlog::eprintf("inferzero: ARC_GDN_XM: today's DeltaNet kept: %s\n",
                           spill ? "the kernel spills" : "the driver refuses its work-group");
      } catch (const std::exception& e) {
        ok = 0;
        zlog::eprintf("inferzero: ARC_GDN_XM: today's DeltaNet kept: %s\n", e.what());
      }
    }
    return ok == 1;
  }
  bool gx_on(const Layer& L, int T, int Mp) {
    const int m = gx_mode();
    return m > 0 && T > 8 && cl_.xmx && !cl_.sg8 && !fn_precise() && !q2mm_ && gdn_fuse_ && !spec_ && batch_.empty() &&
           !dbg_rows && !dfl_ && !tp_on() && opt.pp_size <= 1 && max_chunk % 16 == 0 && hp.gdn_steps == 1 &&
           !hp.gdn_gate_first && hp.ssm_d_state == 128 && hp.ssm_nk == 16 && (hp.ssm_nv == 32 || hp.ssm_nv == 48) &&
           hp.conv_dim() == (32 + hp.ssm_nv) * 128 && L.ssm_out.K == hp.ssm_nv * 128 && h8_row() &&
           h8_takes(L.ssm_out, Mp) && gx_built(m >= 2);
  }
  void gx_run(Layer& L, int T, int Mp, cl_mem qkv, cl_mem z, cl_mem ab, float eps_l2, int a_out) {
    const int tiles = (T + 15) / 16, C = hp.conv_dim(), nv = hp.ssm_nv;
    const float eps = hp.eps;
    const bool fused = gx_mode() >= 2;
    cl_mem g = from(conv_out_, (size_t)tiles * 16 * C * 2);
    if (fused) {
      {
        cl_kernel k = kernel("gdnxm", "-DGX_GATES" + gx_nv(), "gx_gates");
        set_args(k, 0, ab, L.dt_bias, L.ssm_a, g, T, tiles);
        size_t gws[2] = {16, (size_t)tiles}, lws[2] = {16, 1};
        run("gdn_gates", k, 2, gws, lws);
      }
      cl_kernel k = gx_recur_kernel(true);
      set_args(k, 0, qkv, L.conv_state, L.conv_w, g, L.S, o_, L.S, T, tiles, eps_l2);
      size_t g1 = (size_t)nv * 128, l1 = (size_t)nv / hp.ssm_nk * 128;
      launch_bytes((uint64_t)T * (C * 4 + nv * 128 * 2) + 2ull * nv * 128 * 128 * 4);
      run("gdn_recur", k, 1, &g1, &l1);
    } else {
      cl_kernel k = kernel("gdnxm", "-DGX_CONV" + gx_nv(), "gx_conv");
      set_args(k, 0, qkv, L.conv_state, L.conv_w, ab, L.dt_bias, L.ssm_a, conv_out_, g, T, tiles, eps_l2);
      size_t gws[2] = {(size_t)(C / 128 + 1) * 16, (size_t)tiles}, lws[2] = {16, 1};
      launch_bytes((uint64_t)T * C * 6);
      run("gdn_conv", k, 2, gws, lws);
    }
    {
      cl_kernel k = k_conv_upd_c_;
      set_args(k, 0, qkv, L.conv_state, C, T);
      size_t g1 = ((size_t)C + 255) / 256 * 256, l1 = 256;
      run("conv_state_update", k, 1, &g1, &l1);
    }
    if (!fused) {
      cl_kernel k = gx_recur_kernel(false);
      set_args(k, 0, conv_out_, g, L.S, o_, L.S, tiles);
      size_t g1 = (size_t)nv * 128, l1 = 128;
      launch_bytes((uint64_t)T * (C + nv * 128) * 2 + 2ull * nv * 128 * 128 * 4);
      run("gdn_recur", k, 1, &g1, &l1);
    }
    if (kv_only_) return;  // (a prompt chunk's last layer: its states are written)
    {
      cl_kernel k = kernel("gdnxm", "-DGX_NORM" + gx_nv() + (hp.hc ? " -DGATE_SIGMOID" : ""), "gx_norm");
      set_args(k, 0, o_, z, L.ssm_norm, conv_out_, T, tiles, eps);
      size_t gws[2] = {(size_t)nv * 16, (size_t)Mp / 16}, lws[2] = {16, 1};
      launch_bytes((uint64_t)T * nv * 128 * 10);
      run("gated_norm", k, 2, gws, lws);
    }
    H8Src src(this, conv_out_);
    if (hp.streams()) tp_out_hc("gemm_ssm_out", L.ssm_out, Mp, a_out);
    else tp_out("gemm_ssm_out", L.ssm_out, Mp, a_out);
  }
