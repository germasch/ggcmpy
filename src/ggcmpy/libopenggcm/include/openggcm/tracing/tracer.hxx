#pragma once

// Particles and guiding centers in one integrator. Each row is followed as
// what its GCA bit says, with boris or gca, to t_final, and switches between
// the two on its own:
//
//  - a guiding center that violates the GCA conditions (gca's GCA_VIOLATED) is
//    converted to a particle at its last valid step and goes on with Boris;
//  - a particle is asked every handoff_every_steps steps whether it can be
//    followed as a guiding center: after at least min_dwell_gyro gyroperiods
//    since it became a particle, and if the guiding center it maps to meets
//    the GCA conditions with eps_enter, which is lower than eps_max, so it does
//    not switch back right away.
//
// The state of a row says what it is, with the GCA bit, so the output rows
// are of either kind, as the particle's mode changes.

#include <openggcm/constants.hxx>
#include <openggcm/emfields.hxx>
#include <openggcm/tracing/boris.hxx>
#include <openggcm/tracing/events.hxx>
#include <openggcm/tracing/gca.hxx>
#include <openggcm/tracing/guiding_center.hxx>
#include <openggcm/tracing/parallel.hxx>
#include <openggcm/tracing/particle.hxx>
#include <openggcm/tracing/segment.hxx>
#include <openggcm/util.hxx>

#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace openggcm
{
namespace tracing
{

struct tracer_params
{
  // Boris
  double dt_max_gyro = 0.1;
  std::optional<double> dt_max;
  // gca
  double rtol = 1e-8;
  double eps_max = 0.1; // GCA is violated at rho / L >= eps_max
  // switching
  double eps_enter = 0.01;      // a particle can become a guiding center
  int handoff_every_steps = 10; // how often a particle is asked
  double min_dwell_gyro = 5.0;  // as a particle, before it is asked
  // snapshots
  std::optional<int> snapshot_interval_steps;
  bool snapshot_on_equator_crossing = false;
  // a row (SNAPSHOT_HANDOFF) in the new mode right after each switch
  bool snapshot_on_handoff = false;
};

class tracer
{
public:
  tracer(const emfields &emfields, double q, double m, double scale_B = 1.0,
         double scale_E = 1.0, double scale_r = 1.0)
      : emfields_(emfields), boris_(emfields, q, m, scale_B, scale_E, scale_r),
        gca_(emfields, q, m, scale_B, scale_E, scale_r),
        conv_(emfields, q, m, scale_B, scale_E, scale_r), q_(q), m_(m),
        scale_B_(scale_B)
  {
  }

  std::string repr() const
  {
    return "tracer(emfields=" + emfields_.get().repr() + ")";
  }

  particles push(particles &prts, double t_final, const tracer_params &p,
                 const std::vector<std::unique_ptr<event>> &events = {}) const
  {
    auto push_one = [&](std::size_t n, particles &snapshots)
    {
      double t = prts.t(n);
      double3 r = prts.r(n), u = prts.u(n);
      state_type s = prts.state(n);
      state_type code = first_event(events, t, r);
      if (!is_valid(code))
      {
        prts.state(n) = code;
        return;
      }
      int step = 0;
      double t_switch = -std::numeric_limits<double>::infinity();
      int stuck = 0; // handoffs in a row that do not advance t
      const double direction = t_final < t ? -1.0 : 1.0;
      while (direction * (t_final - t) > 0.0)
      {
        double t_before = t;
        exit_reason why;
        if (is_gca(s))
        {
          why = gca_.advance(prts.id(n), t, r, u, s, step, t_final, p.dt_max,
                             p.snapshot_interval_steps, p.rtol, p.eps_max,
                             p.snapshot_on_equator_crossing, events, snapshots,
                             true);
          if (why == exit_reason::handoff && !to_particle(t, r, u, s))
          {
            s = with_gca(state_type::GCA_VIOLATED);
            break;
          }
        }
        else
        {
          // dwell: a number of gyroperiods since the switch, at the current B
          handoff_check ask =
              [&](double t_, const double3 &x, const double3 &u_)
          {
            return std::abs(t_ - t_switch) >= dwell(t_, x, u_, p) &&
                   accepts(t_, x, u_, p);
          };
          why = boris_.advance(prts.id(n), t, r, u, s, step, t_final,
                               std::nullopt, p.dt_max, p.dt_max_gyro,
                               p.snapshot_interval_steps,
                               p.snapshot_on_equator_crossing, events,
                               snapshots, &ask, p.handoff_every_steps);
          if (why == exit_reason::handoff)
          {
            to_guiding_center(t, r, u, s);
          }
        }
        if (why != exit_reason::handoff)
        {
          break;
        }
        if (p.snapshot_on_handoff)
        {
          snapshots.push_back(prts.id(n), t, r, u,
                              snapshot_state(s, state_type::SNAPSHOT_HANDOFF));
        }
        t_switch = t;
        stuck = (t == t_before) ? stuck + 1 : 0;
        if (stuck > 2)
        {
          // switching back and forth without getting anywhere
          s = with_gca(state_type::GCA_VIOLATED);
          break;
        }
      }
      prts.t(n) = t;
      prts.r(n) = r;
      prts.u(n) = u;
      prts.state(n) = s;
    };
    return for_each_particle(prts.size(), push_one);
  }

private:
  // the gyroperiods times min_dwell_gyro, in s, of the particle (x, u) at t
  double dwell(double t, const double3 &x, const double3 &u,
               const tracer_params &p) const
  {
    double B = scale_B_ * norm(emfields_.get().B(t, x));
    double gamma = std::sqrt(1.0 + norm2(u));
    return p.min_dwell_gyro * 2.0 * constants::pi * gamma * m_ /
           (std::abs(q_) * B);
  }

  // can the particle be followed as a guiding center? Not if the conversion is
  // not defined (B along x), or the fields are not valid
  bool accepts(double t, const double3 &x, const double3 &u,
               const tracer_params &p) const
  {
    try
    {
      double3 r_gc, u_gc;
      double u_par, mu, phi;
      conv_.to_gc(t, x, u, r_gc, u_par, mu, phi);
      u_gc = {u_par, mu, phi};
      return gca_.accepts(t, r_gc, u_gc, p.eps_enter);
    }
    catch (const std::invalid_argument &)
    {
      return false;
    }
  }

  // particle (r, u) -> guiding center, in place; the GCA bit gets set
  void to_guiding_center(double t, double3 &r, double3 &u, state_type &s) const
  {
    double3 r_gc;
    double u_par, mu, phi;
    conv_.to_gc(t, r, u, r_gc, u_par, mu, phi);
    r = r_gc;
    u = {u_par, mu, phi};
    s = with_gca(s);
  }

  // guiding center (r, u) -> particle, in place; the GCA bit gets cleared.
  // False if the conversion fails or the result is not finite.
  bool to_particle(double t, double3 &r, double3 &u, state_type &s) const
  {
    try
    {
      double3 x, u_p;
      conv_.to_particle(t, r, u[0], u[1], u[2], x, u_p);
      if (!std::isfinite(x[0]) || !std::isfinite(u_p[0]))
      {
        return false;
      }
      r = x;
      u = u_p;
      s = without_gca(s);
      return true;
    }
    catch (const std::invalid_argument &)
    {
      return false;
    }
  }

  std::reference_wrapper<const emfields> emfields_;
  boris boris_;
  gca gca_;
  guiding_center conv_;
  double q_, m_, scale_B_;
};

} // namespace tracing
} // namespace openggcm
