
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

// State of a particle after integration. Values match the Python state
// (ggcmpy.tracing.common.state).
enum class state_type : std::int32_t
{
  VALID = 0,         // GCA holds, the particle is within the field data
  FIELD_INVALID = 1, // B or E is not finite: left the domain
  GCA_VIOLATED = 2,  // |E_perp| >= c B, |dX/dt| >= c, or rho / L >= eps_max
  SOLVER_FAILED = 3, // the ODE solver failed
  OUT_OF_BOUNDS = 4, // outside the box of a box_event
  INSIDE_RADIUS = 5, // |r| < R, for a radius_event
};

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
