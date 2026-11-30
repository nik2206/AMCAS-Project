#include <algorithm>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "ramulator/base/param.h"
#include "ramulator/controller/controller_base.h"
#include "ramulator/controller/rowpolicy/i_row_policy.h"

namespace Ramulator {

// Adaptive CAP row policy (AMCAS project) — ClosedCAP with a per-bank cap on a
// doubling ladder cap_lo, 2*cap_lo, ..., cap_hi.
//
// Each bank has a saturating counter c in [0, 2L+1] (L = log2(cap_hi/cap_lo));
// its level is c / 2, so a level change needs two votes (hysteresis), and its
// cap is cap_lo << level. Training uses only events where a neighbouring cap
// would have behaved differently:
//   * The policy closes a row at its cap. If the bank's next ACT reopens that
//     same row, the close was premature (one stream is still walking the row):
//     c up. If the next ACT is to a different row and the close was at the
//     lowest level, the low cap was right: c down. (After a higher-level close
//     a different row is no evidence against that level.)
//   * The scheduler closes a row early (a conflicting request was ready) after
//     at least the next-lower cap's accesses: the row was held past where a
//     lower level would have closed it and a conflict arrived, c down. Earlier
//     closes would have happened at any level and are ignored.
// With cap_lo == cap_hi this is exactly ClosedCAP(cap_lo).
//
// Region-aware variant (AMCAS B4e): weight_rows = "lo:hi,lo:hi,..." lists row
// ranges [lo, hi) that hold weights (the serving engine knows them; every AMCAS
// mapping keeps the row index = the row-set of the physical address). A row in a
// weight range is closed after weight_cap accesses (fixed) and its closes and the
// ACTs that open it neither train nor judge the bank's counter, so weight
// traffic does not pull the KV cache's learned cap around and vice versa.
// With weight_rows empty (the default) behaviour is unchanged.
// All-bank closes (PREab) only reset state. Closing mechanics (RD -> RDA upgrade,
// PREpb fallback) are the same as ClosedCAP.
class AdaptiveCAPRowPolicy : public IRowPolicy, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IRowPolicy, AdaptiveCAPRowPolicy, "AdaptiveCAP")

  ControllerBase* m_ctrl = nullptr;
  DRAMDevice* m_device = nullptr;
  const DRAMSpec* m_spec = nullptr;

  int m_cap_lo = 4;
  int m_cap_hi = 16;
  int m_ctr_init = 1;
  std::string m_stats_path;
  std::string m_weight_rows_s;
  int m_weight_cap = 4;
  std::vector<std::pair<int, int>> m_weight_rows;  // [lo, hi) row ranges

  int m_levels = 0;  // L
  int m_ctr_max = 1;
  int m_row_level = -1;
  int m_cmd_prepb = -1;
  int m_cmd_rd = -1;
  int m_cmd_wr = -1;
  int m_cmd_rda = -1;
  int m_cmd_wra = -1;
  bool m_has_ap = false;

  std::vector<int> m_col_accesses;     // Per flat-bank access count since the row was opened
  std::vector<bool> m_prepb_injected;  // Per flat-bank PREpb pending flag
  std::vector<int> m_ctr;              // Per flat-bank mode counter
  std::vector<int> m_open_row;         // Per flat-bank open row (-1 = closed)
  std::vector<int> m_closed_row;       // Row closed by the policy, awaiting the next ACT
  std::vector<bool> m_pending;         // A policy close is waiting to be judged
  std::vector<bool> m_pending_lo;      // ... and it was a lowest-level close

  // Statistics (written to stats_path at finalize if set)
  std::vector<size_t> m_s_policy_close;  // per level
  size_t m_s_premature = 0;
  size_t m_s_confirmed = 0;
  size_t m_s_early_close = 0;

  int level_of(int bank) const { return m_ctr[bank] >> 1; }
  bool is_weight(int row) const {
    for (const auto& r : m_weight_rows) {
      if (row >= r.first && row < r.second) return true;
    }
    return false;
  }
  bool open_weight(int bank) const { return m_open_row[bank] != -1 && is_weight(m_open_row[bank]); }
  int cap_of(int bank) const { return open_weight(bank) ? m_weight_cap : (m_cap_lo << level_of(bank)); }

  void init() override {
    m_ctrl = cast_parent<ControllerBase>();
    m_device = &m_ctrl->m_device;
    m_spec = m_device->m_spec;
    RAMULATOR_PARSE_PARAM(m_cap_lo, int, "cap_lo").default_val(4);
    RAMULATOR_PARSE_PARAM(m_cap_hi, int, "cap_hi").default_val(16);
    RAMULATOR_PARSE_PARAM(m_ctr_init, int, "ctr_init").default_val(1);
    RAMULATOR_PARSE_PARAM(m_stats_path, std::string, "stats_path").default_val("");
    RAMULATOR_PARSE_PARAM(m_weight_rows_s, std::string, "weight_rows").default_val("");
    RAMULATOR_PARSE_PARAM(m_weight_cap, int, "weight_cap").default_val(4);
    for (size_t pos = 0; pos < m_weight_rows_s.size();) {
      size_t end = m_weight_rows_s.find(',', pos);
      if (end == std::string::npos) end = m_weight_rows_s.size();
      std::string item = m_weight_rows_s.substr(pos, end - pos);
      size_t colon = item.find(':');
      if (colon == std::string::npos) {
        throw std::runtime_error("AdaptiveCAP: weight_rows items must be lo:hi");
      }
      m_weight_rows.emplace_back(std::stoi(item.substr(0, colon)), std::stoi(item.substr(colon + 1)));
      pos = end + 1;
    }
    if (m_weight_cap < 1) {
      throw std::runtime_error("AdaptiveCAP: weight_cap must be >= 1");
    }
    if (m_cap_lo < 1 || m_cap_hi < m_cap_lo) {
      throw std::runtime_error("AdaptiveCAP: need 1 <= cap_lo <= cap_hi");
    }
    while ((m_cap_lo << m_levels) < m_cap_hi) {
      m_levels++;
    }
    if ((m_cap_lo << m_levels) != m_cap_hi) {
      throw std::runtime_error("AdaptiveCAP: cap_hi must be cap_lo times a power of two");
    }
    m_ctr_max = 2 * m_levels + 1;
    m_s_policy_close.assign(m_levels + 1, 0);
    m_ctr_init = std::min(m_ctr_init, m_ctr_max);
    if (m_ctr_init < 0) {
      throw std::runtime_error("AdaptiveCAP: ctr_init out of range");
    }

    auto find_command = [&](std::initializer_list<const char*> names, bool required) {
      for (const char* name : names) {
        if (m_spec->has_command(name)) {
          return m_spec->get_command_id(name);
        }
      }
      if (required) {
        throw std::runtime_error("AdaptiveCAP: DRAM standard does not define required RD/WR commands");
      }
      return -1;
    };

    m_row_level = m_spec->get_level_id("Row");
    m_cmd_prepb = m_spec->get_command_id("PREpb");
    m_cmd_rd = find_command({"RD", "RD_S"}, true);
    m_cmd_wr = find_command({"WR", "WR_S"}, true);
    m_cmd_rda = find_command({"RDA", "RDA_S"}, false);
    m_cmd_wra = find_command({"WRA", "WRA_S"}, false);
    m_has_ap = (m_cmd_rda != -1 && m_cmd_wra != -1);

    int num_banks = static_cast<int>(m_device->m_bank_nodes.size());
    m_col_accesses.assign(num_banks, 0);
    m_prepb_injected.assign(num_banks, false);
    m_ctr.assign(num_banks, m_ctr_init);
    m_open_row.assign(num_banks, -1);
    m_closed_row.assign(num_banks, -1);
    m_pending.assign(num_banks, false);
    m_pending_lo.assign(num_banks, false);
  }

  void try_upgrade_command(Request& req) override {
    if (!m_has_ap || req.addr_vec.empty()) {
      return;
    }
    int bank = m_device->get_flat_bank_id(req.addr_vec);
    if (bank < 0 || bank >= static_cast<int>(m_col_accesses.size())) {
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

    if (meta.is_opening && !req.addr_vec.empty()) {
      int bank = m_device->get_flat_bank_id(req.addr_vec);
      if (bank >= 0 && bank < static_cast<int>(m_ctr.size())) {
        int row = req.addr_vec[m_row_level];
        if (m_pending[bank] && is_weight(row)) {
          m_pending[bank] = false;  // a weight ACT says nothing about the KV close
        } else if (m_pending[bank]) {
          if (row == m_closed_row[bank]) {
            m_ctr[bank] = std::min(m_ctr[bank] + 1, m_ctr_max);
            m_s_premature++;
          } else if (m_pending_lo[bank]) {
            m_ctr[bank] = std::max(m_ctr[bank] - 1, 0);
            m_s_confirmed++;
          }
          m_pending[bank] = false;
        }
        m_open_row[bank] = row;
      }
    }

    if (meta.is_closing) {
      bool per_bank = (req.command == m_cmd_prepb || req.command == m_cmd_rda || req.command == m_cmd_wra);
      m_device->for_each_target_bank(req.command, req.addr_vec, [&](int id) {
        if (per_bank && m_open_row[id] != -1 && open_weight(id)) {
          m_pending[id] = false;  // weight rows: fixed cap, no training
        } else if (per_bank && m_open_row[id] != -1) {
          if (m_col_accesses[id] >= cap_of(id)) {
            m_s_policy_close[level_of(id)]++;
            m_closed_row[id] = m_open_row[id];
            m_pending[id] = true;
            m_pending_lo[id] = level_of(id) == 0;
          } else {
            if (level_of(id) > 0 && m_col_accesses[id] >= (cap_of(id) >> 1)) {
              m_ctr[id] = std::max(m_ctr[id] - 1, 0);
              m_s_early_close++;
            }
            m_pending[id] = false;
          }
        } else if (!per_bank) {
          m_pending[id] = false;
        }
        m_col_accesses[id] = 0;
        m_prepb_injected[id] = false;
        m_open_row[id] = -1;
      });
    }

    if (meta.is_accessing && !meta.is_closing && !req.addr_vec.empty()) {
      int bank = m_device->get_flat_bank_id(req.addr_vec);
      if (bank >= 0 && bank < static_cast<int>(m_col_accesses.size())) {
        m_col_accesses[bank]++;
      }
    }
  }

  void pre_schedule() override {
    for (int i = 0; i < static_cast<int>(m_col_accesses.size()); i++) {
      if (m_col_accesses[i] < cap_of(i) || m_prepb_injected[i]) {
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
      }
    }
  }

  void finalize() override {
    if (m_stats_path.empty()) {
      return;
    }
    std::vector<int> banks_at(m_levels + 1, 0);
    for (int i = 0; i < static_cast<int>(m_ctr.size()); i++) {
      banks_at[level_of(i)]++;
    }
    std::ofstream out(m_stats_path);
    out << fmt::format(
        "{{\"policy_close_by_level\": \"{}\", \"premature\": {}, \"confirmed\": {}, \"early_close\": {}, "
        "\"banks_by_level_at_end\": \"{}\"}}\n",
        fmt::join(m_s_policy_close, "|"), m_s_premature, m_s_confirmed, m_s_early_close, fmt::join(banks_at, "|"));
  }
};

}  // namespace Ramulator
