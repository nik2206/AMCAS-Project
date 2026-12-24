#include <algorithm>
#include <deque>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "ramulator/base/param.h"
#include "ramulator/controller/controller_base.h"
#include "ramulator/controller/rowpolicy/i_row_policy.h"

namespace Ramulator {

// Predictive CAP row policies (AMCAS project, Part C). ClosedCAP with a per-bank cap on
// the doubling ladder cap_lo, 2*cap_lo, ..., cap_hi (L = log2(cap_hi/cap_lo) steps).
// Closing mechanics (RD -> RDA upgrade, PREpb injection) are those of ClosedCAP and
// AdaptiveCAP. Modes:
//
//   a0  Exact re-implementation of AdaptiveCAP (adaptive_cap.cpp): one counter
//       c in [0, 2L+1] per bank, level = c/2. Up when a cap close is followed by an ACT
//       to the same row; down when a lowest-level cap close is followed by a different
//       row; down when a row is closed early after at least half its cap (level > 0).
//       Exists so A0's decisions can be logged; checked against AdaptiveCAP.
//
//   a2  a0 with two rule changes (run plan v2): a lowest-level cap close followed by a
//       different row holds the counter (no down), and every early close moves it down.
//
//   a2r a2, except that an early close of a fragment does not move the counter down.
//       A fragment is an activation that reopened the row the policy had just closed at
//       its cap (a premature close, which already voted up); when the next row's
//       conflict closes it, that is the end of the split run, not evidence of a short run.
//
//   a1  One 2-bit counter per bank and boundary (P at cap_lo, 2*cap_lo, ...; L counters).
//       The bank's cap is the first boundary whose counter predicts "close" (state < 2),
//       else cap_hi. When a row reaches a boundary that is consulted, the prediction is
//       recorded and judged by the next request to this bank in ARRIVAL order: the oldest
//       unserved request already buffered, or else the next one to arrive. Same row ->
//       "continue" was right (+1); different row -> "close" was right (-1). The label does
//       not depend on the decision, unlike the order FR-FCFS serves requests in.
//       Predictions still open at an all-bank close or at the end are discarded.
//
//   a3..a7  History predictors in A1's framework (run plan v3, Section 5): same boundaries,
//       same cap walk (first boundary predicted "close"), same arrival-order label; only
//       the predictor of each (bank, boundary) decision differs. Outcome o = 1 if the next
//       request in arrival order was to the same row ("continue" was right).
//     a3  Local history: per (bank, boundary) the last 2 outcomes select one of four 2-bit
//         counters.
//     a4  GShare: per channel (this controller), 6 bits of outcome history (all banks and
//         boundaries, in resolve order) XOR bank id index 64 counters per boundary.
//     a5  Tournament: runs a3 and a4 (both always train); a 2-bit selector per bank moves
//         toward whichever was right when they disagree.
//     a6  Loop count: per bank, the length of the last run of same-row arrivals (arrival
//         order). Seen twice in a row (confidence >= 2): the cap is that length exactly
//         (any value up to cap_hi, not only ladder steps). Otherwise the A1 cap (A1 always
//         trains).
//     a7  TAGE-style: A1 counters as the base; three tagged tables per boundary (256 entries,
//         6-bit tags) indexed by bank and 2, 4 or 8 bits of the (bank, boundary) local
//         outcome history; the longest matching table predicts. Mispredictions allocate in a
//         longer table; useful bits protect entries that beat the alternate prediction.
//
//   decide (a1, a3..a7): how a recorded boundary prediction sets the cap of the open row.
//     legacy  recompute from the current predictor state after it trains (the original a1:
//             a resolved prediction retrains the counter, which can flip this row's cap; with
//             a history predictor the index shifts, so the row gets the NEXT run's prediction)
//     peek    the recorded prediction until it is resolved, then the actual outcome (the
//             controller sees its queue: same row buffered -> keep, other row -> close)
//     pure    the recorded prediction, never changed during the activation
//     Default: legacy for a1 (reproduces earlier results), peek for a3..a7.
//
//   oracle  Look-ahead upper bound (run plan v3, Section 3). Needs arrivals_in: the
//       per-bank arrival sequence (bank,row per line) recorded by an earlier run of the
//       same trace with arrivals_out set (any mode; arrival order does not depend on the
//       row policy, and every arrival is checked against the file: oracle_mismatch).
//       After each access the row is closed (RD -> RDA, else PREpb) unless the bank's next
//       request is to the same row: a buffered unserved request to the open row (FR-FCFS
//       serves it next as a hit) means keep; otherwise, if other rows are buffered, close;
//       if nothing is buffered, the next request to arrive decides. No cap: a row stays
//       open for as long as its run lasts. Closes made by the oracle log as "cap".
//
// Regions (C4c / Stage C): weight_rows = "lo:hi,..." row ranges [lo, hi) that hold weights
// (from the trace meta; the rest is KV); region_mode says how a policy uses them:
//   shared     no region logic (default; weight_rows ignored)
//   radaptive  rows in weight ranges close after weight_cap accesses (default 4) and neither
//              train nor judge the predictor: no boundary predictions, their arrivals are
//              skipped when judging KV predictions and in a6's run lengths, and a weight ACT
//              after a cap close says nothing about it (as RAdaptive, B4e)
//   separate   KV rows and weight rows have their own predictor state (counters, history,
//              loop, decisions); the bank, its row buffer and its arrival queue stay shared.
//              The state used is the one of the row concerned (open, closed or arriving).
//
// arrivals_out, if set (any mode), gets one line per arrival: bank row.
// With cap_lo == cap_hi every mode is exactly ClosedCAP(cap_lo).
// log_path, if set, gets one line per row close: clk,bank,row,accesses,cap,reason
// (reason: cap = closed by the policy at its cap, early = closed before the cap,
// ab = all-bank close).
class PredCAPRowPolicy : public IRowPolicy, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IRowPolicy, PredCAPRowPolicy, "PredCAP")

  ControllerBase* m_ctrl = nullptr;
  DRAMDevice* m_device = nullptr;
  const DRAMSpec* m_spec = nullptr;

  std::string m_mode_str = "a1";
  int m_mode = 1;  // 0 = a0, 1 = a1, 2 = a2, 3 = a2r, 4 = oracle, 5..9 = a3..a7
  int m_cap_lo = 4;
  int m_cap_hi = 16;
  int m_ctr_init = 1;
  int m_p_init = 1;
  int m_oracle_ap = 1;  // oracle: 1 = close with RDA/WRA when possible, 0 = PREpb only
  std::string m_decide_str;
  std::string m_wrows_s;
  std::string m_region_str;
  int m_region_mode = 0;  // 0 = shared, 1 = radaptive, 2 = separate
  int m_weight_cap = 4;
  std::vector<std::pair<int, int>> m_wrows;  // [lo, hi) weight row ranges
  int m_nb = 0;                              // physical banks
  int m_decide = 0;     // 0 = legacy, 1 = peek, 2 = pure
  std::string m_stats_path;
  std::string m_log_path;
  std::ofstream m_log;
  std::string m_arr_out_path;
  std::string m_arr_in_path;
  std::ofstream m_arr_out;

  int m_levels = 0;  // L
  int m_ctr_max = 1;
  int m_row_level = -1;
  int m_col_level = -1;
  int m_cmd_prepb = -1;
  int m_cmd_rd = -1;
  int m_cmd_wr = -1;
  int m_cmd_rda = -1;
  int m_cmd_wra = -1;
  bool m_has_ap = false;

  // Shared per flat-bank state
  std::vector<int> m_col_accesses;
  std::vector<bool> m_prepb_injected;
  std::vector<int> m_open_row;
  // a0 / a2
  std::vector<int> m_ctr;
  std::vector<int> m_closed_row;
  std::vector<bool> m_pending;
  std::vector<bool> m_pending_lo;
  std::vector<bool> m_fragment;  // a2r: the open activation reopened the row closed at its cap
  // a1: per (bank, boundary) counter and open prediction; per-bank arrival FIFO
  struct Pred {
    bool valid = false;
    int row = -1;
    bool cont = false;
    // what the history predictors used, saved at prediction time for the update
    int h3 = 0;           // a3 history
    int i4 = 0;           // a4 counter index
    bool c3 = false;      // a5: a3's and a4's predictions
    bool c4 = false;
    int prov = -1;        // a7: providing table (-1 = base), alternate prediction, indices
    bool alt = false;
    int idx[3] = {0, 0, 0};
    int tag[3] = {0, 0, 0};
  };
  std::vector<int> m_p;
  std::vector<Pred> m_pred;
  std::vector<int> m_dec;  // per (bank, boundary) decision for the open row: -1 none, 0 close, 1 continue
  std::vector<std::deque<std::pair<int, int>>> m_fifo;  // (row, col) of unserved requests (a1, oracle)
  // a3: per (bank, boundary) 2-bit history and 4 counters
  std::vector<int> m_hist3;
  std::vector<int> m_ctr3;
  // a4: channel history, 64 counters per boundary
  int m_ghist = 0;
  std::vector<int> m_ctr4;
  // a5: per-bank selector (>= 2 -> a4)
  std::vector<int> m_sel;
  // a6: current arrival run and learned loop per bank
  std::vector<int> m_run_row;
  std::vector<int> m_run_len;
  std::vector<int> m_loop_len;
  std::vector<int> m_loop_conf;
  // a7: local 8-bit history per (bank, boundary); tagged tables [t][boundary][256]
  struct TEntry {
    int tag = -1;
    int ctr = 1;
    int u = 0;
  };
  static constexpr int kTageLen[3] = {2, 4, 8};
  static constexpr int kTageSize = 256;
  std::vector<int> m_lhist;
  std::vector<TEntry> m_tage;
  // oracle: recorded per-bank arrival rows, arrivals seen so far, close made by the oracle
  std::vector<std::vector<int>> m_future;
  std::vector<size_t> m_arrived;
  std::vector<bool> m_oracle_closing;

  // Statistics
  std::vector<size_t> m_s_policy_close;  // per level
  size_t m_s_premature = 0;
  size_t m_s_confirmed = 0;
  size_t m_s_early_close = 0;
  size_t m_s_fragment_close = 0;  // a2r: early closes of fragments (no down-vote)
  std::vector<size_t> m_s_pred_n;        // per boundary
  std::vector<size_t> m_s_pred_correct;  // per boundary
  std::vector<size_t> m_s_pred_cont;     // per boundary: predictions of "continue"
  size_t m_s_pred_discarded = 0;
  size_t m_s_oracle_mismatch = 0;  // arrivals that differ from the recorded sequence
  size_t m_s_loop_cap = 0;         // a6: activations closed at a learned loop length

  int ctr_level(int bank) const { return m_ctr[bank] >> 1; }

  // A1 and the history predictors (a3..a7): boundary predictions judged in arrival order.
  bool is_pred() const { return m_mode == 1 || m_mode >= 5; }
  bool uses_fifo() const { return is_pred() || m_mode == 4; }

  int k(int bank, int b) const { return bank * m_levels + b; }

  bool is_weight(int row) const {
    for (const auto& w : m_wrows) {
      if (row >= w.first && row < w.second) {
        return true;
      }
    }
    return false;
  }
  // Predictor-state index ("pb") of a row in a physical bank: the bank itself, or bank + m_nb
  // for weight rows in separate mode. Every predictor function below takes a pb.
  int pb_of(int bank, int row) const {
    return (m_region_mode == 2 && row != -1 && is_weight(row)) ? bank + m_nb : bank;
  }
  bool rad_weight(int row) const { return m_region_mode == 1 && row != -1 && is_weight(row); }
  int slots() const { return m_region_mode == 2 ? 2 : 1; }
  // Row of the first buffered request that may judge a prediction (radaptive skips weights).
  int judge_row(int bank) const {
    for (const auto& e : m_fifo[bank]) {
      if (!rad_weight(e.first)) {
        return e.first;
      }
    }
    return -1;
  }

  int idx4(int bank, int b) const { return b * 64 + ((bank ^ m_ghist) & 63); }

  // a7: index and tag of (bank, history) in table t
  void tage_hash(int bank, int b, int t, int& idx, int& tag) const {
    unsigned h = static_cast<unsigned>(m_lhist[k(bank, b)]) & ((1u << kTageLen[t]) - 1);
    unsigned x = static_cast<unsigned>(bank) * 2654435761u ^ (h + 97u * (t + 1)) * 40503u;
    x ^= x >> 15;
    x *= 2246822519u;
    x ^= x >> 13;
    idx = (b * 3 + t) * kTageSize + static_cast<int>(x & (kTageSize - 1));
    tag = static_cast<int>((x >> 16) & 63);
  }

  // Prediction for (bank, b): true = continue past boundary b. Fills pr if given.
  bool predict(int bank, int b, Pred* pr) const {
    bool base = m_p[k(bank, b)] >= 2;
    switch (m_mode) {
      case 5: {
        int h = m_hist3[k(bank, b)];
        if (pr) pr->h3 = h;
        return m_ctr3[k(bank, b) * 4 + h] >= 2;
      }
      case 6: {
        int i = idx4(bank, b);
        if (pr) pr->i4 = i;
        return m_ctr4[i] >= 2;
      }
      case 7: {
        int h = m_hist3[k(bank, b)], i = idx4(bank, b);
        bool c3 = m_ctr3[k(bank, b) * 4 + h] >= 2, c4 = m_ctr4[i] >= 2;
        if (pr) {
          pr->h3 = h;
          pr->i4 = i;
          pr->c3 = c3;
          pr->c4 = c4;
        }
        return m_sel[bank] >= 2 ? c4 : c3;
      }
      case 9: {
        bool pred = base, alt = base;
        int prov = -1;
        for (int t = 0; t < 3; t++) {
          int idx, tag;
          tage_hash(bank, b, t, idx, tag);
          if (pr) {
            pr->idx[t] = idx;
            pr->tag[t] = tag;
          }
          if (m_tage[idx].tag == tag) {
            alt = pred;
            pred = m_tage[idx].ctr >= 2;
            prov = t;
          }
        }
        if (pr) {
          pr->prov = prov;
          pr->alt = alt;
        }
        return pred;
      }
      default:  // a1, a6
        return base;
    }
  }

  // Cap from the boundary predictions: the first boundary predicted "close".
  int pred_cap(int bank) const {
    for (int b = 0; b < m_levels; b++) {
      int d = m_decide ? m_dec[k(bank, b)] : -1;
      if (d >= 0 ? d == 0 : !predict(bank, b, nullptr)) {
        return m_cap_lo << b;
      }
    }
    return m_cap_hi;
  }

  bool loop_active(int bank) const { return m_mode == 8 && m_loop_conf[bank] >= 2; }

  int cap_of(int bank) const {
    if (m_mode == 4) {
      return m_cap_hi;  // only used for logging; the oracle has no cap
    }
    int row = m_open_row[bank];
    if (rad_weight(row)) {
      return m_weight_cap;
    }
    int pb = pb_of(bank, row);
    if (!is_pred()) {
      return m_cap_lo << ctr_level(pb);
    }
    if (loop_active(pb)) {
      return std::max(1, std::min(m_loop_len[pb], m_cap_hi));
    }
    return pred_cap(pb);
  }

  int level_of_cap(int cap) const {
    int l = 0;
    while ((m_cap_lo << l) < cap) {
      l++;
    }
    return l;
  }

  void init() override {
    m_ctrl = cast_parent<ControllerBase>();
    m_device = &m_ctrl->m_device;
    m_spec = m_device->m_spec;
    RAMULATOR_PARSE_PARAM(m_mode_str, std::string, "mode").default_val("a1");
    RAMULATOR_PARSE_PARAM(m_cap_lo, int, "cap_lo").default_val(4);
    RAMULATOR_PARSE_PARAM(m_cap_hi, int, "cap_hi").default_val(16);
    RAMULATOR_PARSE_PARAM(m_ctr_init, int, "ctr_init").default_val(1);
    RAMULATOR_PARSE_PARAM(m_p_init, int, "p_init").default_val(1);
    RAMULATOR_PARSE_PARAM(m_stats_path, std::string, "stats_path").default_val("");
    RAMULATOR_PARSE_PARAM(m_log_path, std::string, "log_path").default_val("");
    RAMULATOR_PARSE_PARAM(m_arr_out_path, std::string, "arrivals_out").default_val("");
    RAMULATOR_PARSE_PARAM(m_arr_in_path, std::string, "arrivals_in").default_val("");
    RAMULATOR_PARSE_PARAM(m_oracle_ap, int, "oracle_ap").default_val(1);
    RAMULATOR_PARSE_PARAM(m_decide_str, std::string, "decide").default_val("");
    RAMULATOR_PARSE_PARAM(m_wrows_s, std::string, "weight_rows").default_val("");
    RAMULATOR_PARSE_PARAM(m_region_str, std::string, "region_mode").default_val("shared");
    RAMULATOR_PARSE_PARAM(m_weight_cap, int, "weight_cap").default_val(4);
    if (m_region_str == "shared") {
      m_region_mode = 0;
    } else if (m_region_str == "radaptive") {
      m_region_mode = 1;
    } else if (m_region_str == "separate") {
      m_region_mode = 2;
    } else {
      throw std::runtime_error("PredCAP: region_mode must be shared, radaptive or separate");
    }
    for (size_t pos = 0; pos < m_wrows_s.size();) {
      size_t end = m_wrows_s.find(',', pos);
      if (end == std::string::npos) end = m_wrows_s.size();
      std::string item = m_wrows_s.substr(pos, end - pos);
      size_t colon = item.find(':');
      if (colon == std::string::npos) {
        throw std::runtime_error("PredCAP: weight_rows items must be lo:hi");
      }
      m_wrows.emplace_back(std::stoi(item.substr(0, colon)), std::stoi(item.substr(colon + 1)));
      pos = end + 1;
    }
    if (m_region_mode != 0 && m_wrows.empty()) {
      throw std::runtime_error("PredCAP: region_mode " + m_region_str + " needs weight_rows");
    }
    if (m_region_mode == 0) {
      m_wrows.clear();
    }
    if (m_weight_cap < 1) {
      throw std::runtime_error("PredCAP: weight_cap must be >= 1");
    }
    if (m_mode_str == "a0") {
      m_mode = 0;
    } else if (m_mode_str == "a1") {
      m_mode = 1;
    } else if (m_mode_str == "a2") {
      m_mode = 2;
    } else if (m_mode_str == "a2r") {
      m_mode = 3;
    } else if (m_mode_str.size() == 2 && m_mode_str[0] == 'a' && m_mode_str[1] >= '3' && m_mode_str[1] <= '7') {
      m_mode = 5 + (m_mode_str[1] - '3');
    } else if (m_mode_str == "oracle") {
      m_mode = 4;
      if (m_arr_in_path.empty()) {
        throw std::runtime_error("PredCAP: mode oracle needs arrivals_in");
      }
    } else {
      throw std::runtime_error("PredCAP: mode must be a0, a1, a2, a2r, a3..a7 or oracle");
    }
    if (m_decide_str.empty()) {
      m_decide = (m_mode >= 5) ? 1 : 0;
    } else if (m_decide_str == "legacy") {
      m_decide = 0;
    } else if (m_decide_str == "peek") {
      m_decide = 1;
    } else if (m_decide_str == "pure") {
      m_decide = 2;
    } else {
      throw std::runtime_error("PredCAP: decide must be legacy, peek or pure");
    }
    if (m_cap_lo < 1 || m_cap_hi < m_cap_lo) {
      throw std::runtime_error("PredCAP: need 1 <= cap_lo <= cap_hi");
    }
    while ((m_cap_lo << m_levels) < m_cap_hi) {
      m_levels++;
    }
    if ((m_cap_lo << m_levels) != m_cap_hi) {
      throw std::runtime_error("PredCAP: cap_hi must be cap_lo times a power of two");
    }
    if (m_p_init < 0 || m_p_init > 3) {
      throw std::runtime_error("PredCAP: p_init must be 0..3");
    }
    m_ctr_max = 2 * m_levels + 1;
    m_ctr_init = std::min(m_ctr_init, m_ctr_max);
    if (m_ctr_init < 0) {
      throw std::runtime_error("PredCAP: ctr_init out of range");
    }
    m_s_policy_close.assign(m_levels + 1, 0);
    m_s_pred_n.assign(std::max(m_levels, 1), 0);
    m_s_pred_correct.assign(std::max(m_levels, 1), 0);
    m_s_pred_cont.assign(std::max(m_levels, 1), 0);

    auto find_command = [&](std::initializer_list<const char*> names, bool required) {
      for (const char* name : names) {
        if (m_spec->has_command(name)) {
          return m_spec->get_command_id(name);
        }
      }
      if (required) {
        throw std::runtime_error("PredCAP: DRAM standard does not define required RD/WR commands");
      }
      return -1;
    };

    m_row_level = m_spec->get_level_id("Row");
    m_col_level = m_spec->get_level_id("Column");
    m_cmd_prepb = m_spec->get_command_id("PREpb");
    m_cmd_rd = find_command({"RD", "RD_S"}, true);
    m_cmd_wr = find_command({"WR", "WR_S"}, true);
    m_cmd_rda = find_command({"RDA", "RDA_S"}, false);
    m_cmd_wra = find_command({"WRA", "WRA_S"}, false);
    m_has_ap = (m_cmd_rda != -1 && m_cmd_wra != -1);

    int num_banks = static_cast<int>(m_device->m_bank_nodes.size());
    m_col_accesses.assign(num_banks, 0);
    m_prepb_injected.assign(num_banks, false);
    m_open_row.assign(num_banks, -1);
    m_nb = num_banks;
    size_t nps = static_cast<size_t>(num_banks) * slots();  // predictor-state banks
    m_ctr.assign(nps, m_ctr_init);
    m_closed_row.assign(num_banks, -1);
    m_pending.assign(num_banks, false);
    m_pending_lo.assign(num_banks, false);
    m_fragment.assign(num_banks, false);
    m_p.assign(nps * std::max(m_levels, 1), m_p_init);
    m_pred.assign(nps * std::max(m_levels, 1), Pred{});
    m_fifo.assign(num_banks, {});
    size_t nkb = nps * std::max(m_levels, 1);
    m_dec.assign(nkb, -1);
    m_hist3.assign(nkb, 0);
    m_ctr3.assign(nkb * 4, m_p_init);
    m_ghist = 0;
    m_ctr4.assign(static_cast<size_t>(std::max(m_levels, 1)) * 64, m_p_init);
    m_sel.assign(nps, 1);
    m_run_row.assign(num_banks, -1);
    m_run_len.assign(num_banks, 0);
    m_loop_len.assign(nps, 0);
    m_loop_conf.assign(nps, 0);
    m_lhist.assign(nkb, 0);
    m_tage.assign(static_cast<size_t>(std::max(m_levels, 1)) * 3 * kTageSize, TEntry{});
    m_future.assign(num_banks, {});
    m_arrived.assign(num_banks, 0);
    m_oracle_closing.assign(num_banks, false);
    if (m_mode == 4) {
      std::ifstream in(m_arr_in_path);
      if (!in) {
        throw std::runtime_error("PredCAP: cannot read arrivals_in " + m_arr_in_path);
      }
      int b, row;
      while (in >> b >> row) {
        if (b < 0 || b >= num_banks) {
          throw std::runtime_error("PredCAP: bank out of range in arrivals_in");
        }
        m_future[b].push_back(row);
      }
    }
    if (!m_arr_out_path.empty()) {
      m_arr_out.open(m_arr_out_path);
    }

    if (!m_log_path.empty()) {
      m_log.open(m_log_path);
      m_log << "clk,bank,row,accesses,cap,reason\n";
    }
  }

  int bank_of(const Request& req) const {
    if (req.addr_vec.empty()) {
      return -1;
    }
    int bank = m_device->get_flat_bank_id(req.addr_vec);
    return (bank >= 0 && bank < static_cast<int>(m_col_accesses.size())) ? bank : -1;
  }

  // a1: judge prediction (bank, b) with the row of the next request in arrival order.
  static void bump(int& c, bool up) { c = up ? std::min(c + 1, 3) : std::max(c - 1, 0); }

  void resolve(int bank, int b, int next_row) {
    Pred& pr = m_pred[bank * m_levels + b];
    bool same = (next_row == pr.row);
    if (m_decide == 1 && m_open_row[bank % m_nb] == pr.row) {
      m_dec[k(bank, b)] = same ? 1 : 0;
    }
    m_s_pred_n[b]++;
    if (pr.cont == same) {
      m_s_pred_correct[b]++;
    }
    bump(m_p[k(bank, b)], same);  // A1 counters: the predictor of a1 / a6, the base of a7
    if (m_mode == 5 || m_mode == 7) {
      bump(m_ctr3[k(bank, b) * 4 + pr.h3], same);
      m_hist3[k(bank, b)] = ((m_hist3[k(bank, b)] << 1) | (same ? 1 : 0)) & 3;
    }
    if (m_mode == 6 || m_mode == 7) {
      bump(m_ctr4[pr.i4], same);
      m_ghist = ((m_ghist << 1) | (same ? 1 : 0)) & 63;
    }
    if (m_mode == 7 && pr.c3 != pr.c4) {
      bump(m_sel[bank], pr.c4 == same);
    }
    if (m_mode == 9) {
      if (pr.prov >= 0) {
        TEntry& e = m_tage[pr.idx[pr.prov]];
        if (e.tag == pr.tag[pr.prov]) {  // may have been replaced since the prediction
          bump(e.ctr, same);
          if (pr.cont != pr.alt) {
            bump(e.u, pr.cont == same);
          }
        }
      }
      if (pr.cont != same && pr.prov < 2) {
        bool done = false;
        for (int t = pr.prov + 1; t < 3 && !done; t++) {
          TEntry& e = m_tage[pr.idx[t]];
          if (e.u == 0) {
            e.tag = pr.tag[t];
            e.ctr = same ? 2 : 1;
            done = true;
          }
        }
        if (!done) {
          for (int t = pr.prov + 1; t < 3; t++) {
            bump(m_tage[pr.idx[t]].u, false);
          }
        }
      }
      m_lhist[k(bank, b)] = ((m_lhist[k(bank, b)] << 1) | (same ? 1 : 0)) & 255;
    }
    pr.valid = false;
  }

  void log_close(int bank, int row, int acc, int cap, const char* reason) {
    if (m_log.is_open()) {
      m_log << m_ctrl->m_clk << ',' << bank << ',' << row << ',' << acc << ',' << cap << ',' << reason << '\n';
    }
  }

  // oracle: should the open row `row` of `bank` close? skip = the request being served now
  // (still in the FIFO), excluded once.
  bool oracle_close(int bank, int row, const std::pair<int, int>* skip) const {
    bool others = false;
    bool skipped = (skip == nullptr);
    for (const auto& e : m_fifo[bank]) {
      if (!skipped && e == *skip) {
        skipped = true;
        continue;
      }
      if (e.first == row) {
        return false;
      }
      others = true;
    }
    if (others) {
      return true;
    }
    size_t i = m_arrived[bank];
    return i >= m_future[bank].size() || m_future[bank][i] != row;
  }

  void on_arrive(const Request& req) override {
    int bank = bank_of(req);
    if (bank < 0) {
      return;
    }
    int row = req.addr_vec[m_row_level];
    if (m_arr_out.is_open()) {
      m_arr_out << bank << ' ' << row << '\n';
    }
    if (m_mode == 4) {
      size_t i = m_arrived[bank]++;
      if (i >= m_future[bank].size() || m_future[bank][i] != row) {
        m_s_oracle_mismatch++;
      }
      m_fifo[bank].emplace_back(row, req.addr_vec[m_col_level]);
      return;
    }
    if (!is_pred()) {
      return;
    }
    if (rad_weight(row)) {  // radaptive: weight arrivals neither judge nor count in runs
      m_fifo[bank].emplace_back(row, req.addr_vec[m_col_level]);
      return;
    }
    if (m_mode == 8) {  // a6: runs of same-row arrivals
      if (row == m_run_row[bank]) {
        m_run_len[bank]++;
      } else {
        if (m_run_row[bank] != -1) {
          int n = m_run_len[bank];
          int s = pb_of(bank, m_run_row[bank]);
          if (n == m_loop_len[s]) {
            m_loop_conf[s] = std::min(m_loop_conf[s] + 1, 3);
          } else {
            m_loop_len[s] = n;
            m_loop_conf[s] = 0;
          }
        }
        m_run_row[bank] = row;
        m_run_len[bank] = 1;
      }
    }
    if (judge_row(bank) == -1) {  // open predictions wait only when nothing (that judges) was buffered
      for (int sl = 0; sl < slots(); sl++) {
        int pb = bank + sl * m_nb;
        for (int b = 0; b < m_levels; b++) {
          if (m_pred[pb * m_levels + b].valid) {
            resolve(pb, b, row);
          }
        }
      }
    }
    m_fifo[bank].emplace_back(row, req.addr_vec[m_col_level]);
  }

  void try_upgrade_command(Request& req) override {
    if (!m_has_ap) {
      return;
    }
    int bank = bank_of(req);
    if (bank < 0) {
      return;
    }
    if (m_mode == 4) {
      if (!m_oracle_ap || (req.command != m_cmd_rd && req.command != m_cmd_wr)) {
        return;
      }
      std::pair<int, int> cur(req.addr_vec[m_row_level], req.addr_vec[m_col_level]);
      if (!oracle_close(bank, cur.first, &cur)) {
        return;
      }
      int ap = (req.command == m_cmd_rd) ? m_cmd_rda : m_cmd_wra;
      if (m_ctrl->check_timing(ap, req.addr_vec)) {
        req.command = ap;
        req.final_command = ap;
        m_oracle_closing[bank] = true;
      }
      return;
    }
    if (m_col_accesses[bank] < cap_of(bank)) {
      return;
    }
    if (req.command == m_cmd_rd && m_ctrl->check_timing(m_cmd_rda, req.addr_vec)) {
      req.command = m_cmd_rda;
      req.final_command = m_cmd_rda;
    } else if (req.command == m_cmd_wr && m_ctrl->check_timing(m_cmd_wra, req.addr_vec)) {
      req.command = m_cmd_wra;
      req.final_command = m_cmd_wra;
    }
  }

  void on_issue(const Request& req) override {
    const auto& meta = m_spec->command_meta[req.command];

    if (meta.is_opening) {
      int bank = bank_of(req);
      if (bank >= 0) {
        int row = req.addr_vec[m_row_level];
        m_fragment[bank] = (m_mode == 3 && m_pending[bank] && row == m_closed_row[bank]);
        if (!is_pred() && m_pending[bank] && !rad_weight(row)) {  // a weight ACT judges nothing
          int pc = pb_of(bank, m_closed_row[bank]);
          if (row == m_closed_row[bank]) {
            m_ctr[pc] = std::min(m_ctr[pc] + 1, m_ctr_max);
            m_s_premature++;
          } else if (m_pending_lo[bank]) {
            if (m_mode == 0) {
              m_ctr[pc] = std::max(m_ctr[pc] - 1, 0);
            }
            m_s_confirmed++;
          }
          m_pending[bank] = false;
        } else if (rad_weight(row)) {
          m_pending[bank] = false;
        }
        m_open_row[bank] = row;
      }
    }

    // A served request leaves the arrival FIFO (RD/WR/RDA/WRA all serve one).
    if (meta.is_accessing && uses_fifo()) {
      int bank = bank_of(req);
      if (bank >= 0) {
        auto& q = m_fifo[bank];
        int row = req.addr_vec[m_row_level], col = req.addr_vec[m_col_level];
        for (auto it = q.begin(); it != q.end(); ++it) {
          if (it->first == row && it->second == col) {
            q.erase(it);
            break;
          }
        }
      }
    }

    if (meta.is_closing) {
      bool per_bank = (req.command == m_cmd_prepb || req.command == m_cmd_rda || req.command == m_cmd_wra);
      m_device->for_each_target_bank(req.command, req.addr_vec, [&](int id) {
        int po = pb_of(id, m_open_row[id]);
        if (per_bank && rad_weight(m_open_row[id])) {  // radaptive weight row: fixed cap, no training
          log_close(id, m_open_row[id], m_col_accesses[id], m_weight_cap,
                    m_col_accesses[id] >= m_weight_cap ? "cap" : "early");
          m_pending[id] = false;
        } else if (per_bank && m_open_row[id] != -1) {
          int cap = cap_of(id);
          int lvl = level_of_cap(cap);
          if (m_mode == 4 ? m_oracle_closing[id] : m_col_accesses[id] >= cap) {
            if (m_mode == 4) {
              cap = m_col_accesses[id];
              lvl = 0;
            }
            m_s_policy_close[lvl]++;
            log_close(id, m_open_row[id], m_col_accesses[id], cap, "cap");
            if (loop_active(po)) {
              m_s_loop_cap++;
            }
            if (!is_pred()) {
              m_closed_row[id] = m_open_row[id];
              m_pending[id] = true;
              m_pending_lo[id] = lvl == 0;
            }
          } else {
            log_close(id, m_open_row[id], m_col_accesses[id], cap, "early");
            if (m_mode == 0) {
              if (lvl > 0 && m_col_accesses[id] >= (cap >> 1)) {
                m_ctr[po] = std::max(m_ctr[po] - 1, 0);
                m_s_early_close++;
              }
            } else if (m_mode == 2 || (m_mode == 3 && !m_fragment[id])) {
              m_ctr[po] = std::max(m_ctr[po] - 1, 0);
              m_s_early_close++;
            } else if (m_mode == 3) {
              m_s_fragment_close++;
            } else {
              m_s_early_close++;
            }
            m_pending[id] = false;
          }
        } else if (!per_bank) {
          if (m_open_row[id] != -1) {
            log_close(id, m_open_row[id], m_col_accesses[id], cap_of(id), "ab");
          }
          m_pending[id] = false;
          if (is_pred()) {
            for (int sl = 0; sl < slots(); sl++) {
              for (int b = 0; b < m_levels; b++) {
                Pred& pr = m_pred[(id + sl * m_nb) * m_levels + b];
                if (pr.valid) {
                  pr.valid = false;
                  m_s_pred_discarded++;
                }
              }
            }
          }
        }
        m_col_accesses[id] = 0;
        m_prepb_injected[id] = false;
        m_open_row[id] = -1;
        m_fragment[id] = false;
        m_oracle_closing[id] = false;
        for (int sl = 0; sl < slots(); sl++) {
          for (int b = 0; b < m_levels; b++) {
            m_dec[k(id + sl * m_nb, b)] = -1;
          }
        }
      });
    }

    if (meta.is_accessing && !meta.is_closing) {
      int bank = bank_of(req);
      if (bank >= 0) {
        int acc = ++m_col_accesses[bank];
        if (is_pred() && m_open_row[bank] != -1 && !rad_weight(m_open_row[bank])) {
          // Boundary b is reached at access cap_lo << b; it is consulted only if every
          // earlier boundary predicted "continue" (i.e. the predicted cap is at least it).
          // a6 trains its A1 counters here even while a learned loop length sets the cap.
          int pb = pb_of(bank, m_open_row[bank]);
          for (int b = 0; b < m_levels; b++) {
            if (acc == (m_cap_lo << b) && pred_cap(pb) >= acc) {
              Pred& pr = m_pred[pb * m_levels + b];
              if (pr.valid) {  // an older prediction was never resolved: drop it
                m_s_pred_discarded++;
              }
              pr.valid = true;
              pr.row = m_open_row[bank];
              pr.cont = predict(pb, b, &pr);
              m_dec[k(pb, b)] = pr.cont ? 1 : 0;
              if (pr.cont) {
                m_s_pred_cont[b]++;
              }
              int jr = judge_row(bank);
              if (jr != -1) {
                resolve(pb, b, jr);
              }
            }
          }
        }
      }
    }
  }

  void pre_schedule() override {
    for (int i = 0; i < static_cast<int>(m_col_accesses.size()); i++) {
      if (m_mode == 4) {
        // Close ahead of a different row that has not arrived yet (a buffered one is
        // handled by the RDA upgrade or the scheduler's own precharge).
        if (m_prepb_injected[i] || m_open_row[i] == -1 || m_col_accesses[i] == 0 ||
            (m_oracle_ap && !m_fifo[i].empty()) ||
            !oracle_close(i, m_open_row[i], nullptr)) {
          continue;
        }
      } else if (m_col_accesses[i] < cap_of(i) || m_prepb_injected[i]) {
        continue;
      }
      AddrVec_t addr(m_spec->level_count, -1);
      for (auto* n = m_device->m_bank_nodes[i]; n; n = n->m_parent_node) {
        addr[n->m_level] = n->m_node_id;
      }
      if (!m_ctrl->check_timing(m_cmd_prepb, addr)) {
        continue;
      }
      Request req(std::move(addr), Request::Cmd, m_cmd_prepb);
      if (m_ctrl->priority_send(req)) {
        m_prepb_injected[i] = true;
        if (m_mode == 4) {
          m_oracle_closing[i] = true;
        }
      }
    }
  }

  void finalize() override {
    if (m_log.is_open()) {
      m_log.close();
    }
    if (m_arr_out.is_open()) {
      m_arr_out.close();
    }
    if (m_stats_path.empty()) {
      return;
    }
    for (const auto& pr : m_pred) {
      if (pr.valid) {
        m_s_pred_discarded++;
      }
    }
    std::vector<int> banks_at(m_levels + 1, 0);
    size_t fifo_left = 0;
    for (int i = 0; i < static_cast<int>(m_col_accesses.size()); i++) {
      banks_at[level_of_cap(cap_of(i))]++;
      fifo_left += m_fifo[i].size();
    }
    std::ofstream out(m_stats_path);
    out << fmt::format(
        "{{\"policy_close_by_level\": \"{}\", \"premature\": {}, \"confirmed\": {}, \"early_close\": {}, "
        "\"banks_by_level_at_end\": \"{}\", \"pred_n\": \"{}\", \"pred_correct\": \"{}\", "
        "\"pred_cont\": \"{}\", \"pred_discarded\": {}, \"fifo_left\": {}, \"fragment_close\": {}, \"oracle_mismatch\": {}, \"loop_cap\": {}}}\n",
        fmt::join(m_s_policy_close, "|"), m_s_premature, m_s_confirmed, m_s_early_close, fmt::join(banks_at, "|"),
        fmt::join(m_s_pred_n, "|"), fmt::join(m_s_pred_correct, "|"), fmt::join(m_s_pred_cont, "|"),
        m_s_pred_discarded, fifo_left, m_s_fragment_close, m_s_oracle_mismatch, m_s_loop_cap);
  }
};

}  // namespace Ramulator
