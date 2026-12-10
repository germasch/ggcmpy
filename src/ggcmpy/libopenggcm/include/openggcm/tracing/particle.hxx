
#pragma once

#include <openggcm/constants.hxx>
#include <openggcm/util.hxx>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace openggcm
{
namespace tracing
{

// State of a particle or guiding-center row, and of a snapshot row. The layout
// matches ggcmpy.tracing.common:
//   bit 0      GCA: a guiding-center row
//   bits 1..   info: 0 for a valid row. For a particle row, anything else means
//   the
//              trajectory has stopped, and the info is the reason. For a
//              snapshot row, the info is why the row was recorded.
constexpr std::int32_t state_gca = 1;
constexpr std::int32_t state_info_shift = 1;

// The values are already shifted into place, and unique across the terminal
// reasons and the snapshot reasons.
enum class state_type : std::int32_t
{
  VALID = 0,
  // B or E is not finite: left the domain
  FIELD_INVALID = 1 << state_info_shift,
  // |E_perp| >= c B, |dX/dt| >= c, or rho / L >= eps_max
  GCA_VIOLATED = 2 << state_info_shift,
  SOLVER_FAILED = 3 << state_info_shift,     // the ODE solver failed
  OUT_OF_BOUNDS = 4 << state_info_shift,     // box_event
  INSIDE_RADIUS = 5 << state_info_shift,     // radius_event
  SNAPSHOT_INTERVAL = 6 << state_info_shift, // at a fixed interval of steps
  SNAPSHOT_EQUATOR = 7 << state_info_shift,  // at a crossing of z = 0
  SNAPSHOT_HANDOFF =
      8 << state_info_shift, // right after a GCA <-> Boris switch
};

// A valid row has no info, with or without the GCA bit
inline bool is_valid(state_type s)
{
  return (static_cast<std::int32_t>(s) >> state_info_shift) == 0;
}

// The state with the GCA bit set / cleared, and the info kept
inline state_type with_gca(state_type s)
{
  return static_cast<state_type>(static_cast<std::int32_t>(s) | state_gca);
}

inline state_type without_gca(state_type s)
{
  return static_cast<state_type>(static_cast<std::int32_t>(s) & ~state_gca);
}

inline bool is_gca(state_type s)
{
  return (static_cast<std::int32_t>(s) & state_gca) != 0;
}

// State of a snapshot row: a row with info is kept, any other gets the snapshot
// reason as info and keeps its GCA bit.
inline state_type snapshot_state(state_type s, state_type c)
{
  if (!is_valid(s))
  {
    return s;
  }
  return static_cast<state_type>((static_cast<std::int32_t>(s) & state_gca) |
                                 static_cast<std::int32_t>(c));
}

class particles
{
public:
  particles() = default;
  template <typename E_ID, typename E, typename E_STATE>
  particles(const xt::xexpression<E_ID> &id, const xt::xexpression<E> &t,
            const xt::xexpression<E> &r, const xt::xexpression<E> &u,
            const xt::xexpression<E_STATE> &state)
  {
    const std::size_t n = t.derived_cast().shape(0);
    if (id.derived_cast().shape(0) != n || r.derived_cast().shape(0) != n ||
        u.derived_cast().shape(0) != n || state.derived_cast().shape(0) != n)
    {
      throw std::invalid_argument(
          "particles: id, t, r, u, and state must have one entry per particle");
    }
    id_.reserve(n);
    t_.reserve(n);
    r_.reserve(n);
    u_.reserve(n);
    state_.reserve(n);
    for (std::size_t i = 0; i < n; ++i)
    {
      id_.push_back(id.derived_cast()(i));
      t_.push_back(t.derived_cast()(i));
      r_.push_back(double3{r.derived_cast()(i, 0), r.derived_cast()(i, 1),
                           r.derived_cast()(i, 2)});
      u_.push_back(double3{u.derived_cast()(i, 0), u.derived_cast()(i, 1),
                           u.derived_cast()(i, 2)});
      state_.push_back(static_cast<state_type>(state.derived_cast()(i)));
    }
  }

  void push_back(std::size_t id, double t, const double3 &r, const double3 &u,
                 state_type state = state_type::VALID)
  {
    id_.push_back(id);
    t_.push_back(t);
    r_.push_back(r);
    u_.push_back(u);
    state_.push_back(state);
  }

  // add the rows of other at the end
  void append(const particles &other)
  {
    id_.insert(id_.end(), other.id_.begin(), other.id_.end());
    t_.insert(t_.end(), other.t_.begin(), other.t_.end());
    r_.insert(r_.end(), other.r_.begin(), other.r_.end());
    u_.insert(u_.end(), other.u_.begin(), other.u_.end());
    state_.insert(state_.end(), other.state_.begin(), other.state_.end());
  }

  std::size_t size() const { return t_.size(); }

  std::size_t id(std::size_t i) const { return id_[i]; }
  double t(std::size_t i) const { return t_[i]; }
  double3 r(std::size_t i) const { return r_[i]; }
  double3 u(std::size_t i) const { return u_[i]; }
  state_type state(std::size_t i) const { return state_[i]; }
  double &t(std::size_t i) { return t_[i]; }
  double3 &r(std::size_t i) { return r_[i]; }
  double3 &u(std::size_t i) { return u_[i]; }
  state_type &state(std::size_t i) { return state_[i]; }

  std::vector<double> &t() { return t_; }
  std::vector<double3> &r() { return r_; }
  std::vector<double3> &u() { return u_; }

  std::tuple<std::vector<std::size_t>, std::vector<double>,
             std::vector<double3>, std::vector<double3>,
             std::vector<std::int32_t>>
  to_tuple() const
  {
    std::vector<std::int32_t> state;
    state.reserve(state_.size());
    for (auto s : state_)
    {
      state.push_back(static_cast<std::int32_t>(s));
    }
    return std::make_tuple(id_, t_, r_, u_, state);
  }

  std::string repr() const
  {
    return "particles(size=" + std::to_string(size()) + ")";
  }

private:
  std::vector<std::size_t> id_;
  std::vector<double> t_;
  std::vector<double3> r_;
  std::vector<double3> u_;
  std::vector<state_type> state_;
};

} // namespace tracing
} // namespace openggcm
